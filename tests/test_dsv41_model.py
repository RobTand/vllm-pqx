"""The DeepSeek V4.1 model class without vLLM: engine checks, stage ownership, the FP32 sum, and the comparison of the ranks.
tests/check_stock_vllm.py runs the same class on the real vLLM."""

import copy
from types import SimpleNamespace as NS

import pytest
import torch

from _checkpoint import configured, dense, write
from vllm_pqx import dsv41_model as dm, tiering
from vllm_pqx.ledger import reconcile

BF16 = torch.bfloat16
GB = 1 << 30


def fp32(*values):
    return torch.tensor([values], dtype=torch.float32)


def ranks(*parts):
    """An all-reduce over two ranks: this rank's message plus the messages of the others."""
    calls = []

    def reduce(message):
        assert message.dtype == torch.float32
        calls.append(message.shape)
        return message + sum(parts)
    return reduce, calls


def test_the_sum_keeps_small_terms_that_bf16_would_drop():
    small = 2.0 ** -9
    # Complete expert terms 1 and 2^-9 with a shared output of -1: an early BF16 cast of the routed sum gives 0.
    assert dm.join_experts(fp32(1.0) + small, torch.tensor([[-1.0]], dtype=BF16), None, partial=False).tolist() == [[small]]
    # Two halves of a split product, 1 + 2^-9 and -1, on two ranks.
    reduce, calls = ranks(fp32(-1.0))
    got = dm.join_experts(fp32(1.0 + small), fp32(0.0), reduce, partial=True)
    assert got.dtype == BF16 and got.tolist() == [[small]] and calls == [(1, 1)]
    assert (fp32(1.0 + small).to(BF16) + fp32(-1.0).to(BF16)).item() == 0  # What a BF16 message would give.


def test_the_reference_rounds_the_complete_shared_output_before_the_addition():
    """The shared expert is split over the ranks, so its two halves arrive in the message of the routed sum."""
    half = 1.0 + 2.0 ** -9  # BF16(half + 0) is 1, and 1 - 1 is 0. Without that cast the result would be 2^-9.
    reduce, calls = ranks(fp32(-0.5, 0.0))
    assert dm.join_experts(fp32(-0.5), fp32(half), reduce, partial=False).tolist() == [[0.0]] and calls == [(1, 2)]
    reduce, _ = ranks(fp32(-0.5))
    assert dm.join_experts(fp32(-0.5), fp32(half), reduce, partial=True).tolist() == [[2.0 ** -9]]


def test_the_sum_refuses_rounded_partial_sums():
    rounded, reduce = torch.ones(1, 1, dtype=BF16), lambda t: t
    for routed, shared, over, partial in ((rounded, fp32(1.0), None, False), (fp32(1.0), rounded, reduce, False), (fp32(1.0), rounded, None, True)):
        with pytest.raises(ValueError, match="must be FP32"):
            dm.join_experts(routed, shared, over, partial=partial)


def test_the_shared_activation_has_one_cast():
    x = (torch.randn(64, 256, generator=torch.Generator().manual_seed(0)) * 8).to(BF16)
    gate, up = x[:, :128].float().clamp(max=10), x[:, 128:].float().clamp(-10, 10)
    got = dm.SwiGlu(10.0, 64)(x)
    assert got.dtype == BF16 and torch.equal(got, (torch.nn.functional.silu(gate) * up).to(BF16))
    twice = (torch.nn.functional.silu(gate).to(BF16).float() * up).to(BF16)
    assert not torch.equal(got, twice)  # vLLM's fused kernel casts silu(gate) first.


def engine(**changes):
    mode = lambda name, full: NS(name=name, has_full_cudagraphs=lambda: full)
    s = NS(eager=True, graphs=None, breakable=False, share=0.8, load="pqx", images=0, archs=["DeepseekV41ForCausalLM"], release=object(), dp=1, peers=0)
    vars(s).update(changes)
    graphs = {"FULL": mode("FULL", True), "FULL_AND_PIECEWISE": mode("FULL_AND_PIECEWISE", True), "PIECEWISE": mode("PIECEWISE", False), None: None}
    return NS(model_config=NS(architectures=s.archs, enforce_eager=s.eager, multimodal_config=NS(get_limit_per_prompt=lambda kind: s.images)),
              compilation_config=NS(cudagraph_mode=graphs[s.graphs], use_breakable_cudagraph=s.breakable),
              quant_config=NS(release=s.release, checkpoint=NS(leaves={})),
              load_config=NS(load_format=s.load), cache_config=NS(gpu_memory_utilization=s.share),
              engram_config=NS(peer_group_size=s.peers, peer_group_store="store" if s.peers else None),
              parallel_config=NS(data_parallel_size=s.dp, prefill_context_parallel_size=1, use_ubatching=False, enable_eplb=False,
                                 tensor_parallel_size=1, enable_expert_parallel=False),
              lora_config=None, speculative_config=None)


UMA, DISCRETE = (tiering.HostTopology(uma, 100 * GB, 100 * GB, device_total_bytes=128 * GB) for uma in (True, False))


def test_an_engine_that_cannot_serve_is_refused_at_the_start(runtime):
    for good in (dict(), dict(eager=False, graphs="PIECEWISE", breakable=True), dict(eager=False)):
        dm.check_engine(engine(**good), UMA)
    dm.check_engine(engine(share=None), DISCRETE)
    for bad, match in ((dict(eager=False, graphs="FULL", breakable=True), "full CUDA graph cannot do"),
                       (dict(eager=False, graphs="FULL_AND_PIECEWISE", breakable=True), "full CUDA graph cannot do"),
                       (dict(eager=False, graphs="PIECEWISE"), "use_breakable_cudagraph"),
                       (dict(share=None), "--gpu-memory-utilization below 1.0"), (dict(share=1.0), "--gpu-memory-utilization below 1.0"),
                       (dict(load="auto"), "--load-format pqx"), (dict(release=None), "PQX_RELEASE_SHA256"), (dict(images=999), "--language-model-only"),
                       (dict(archs=["DeepseekV41ForConditionalGeneration"]), "config.json must have"), (dict(dp=2), "data or prefill"), (dict(peers=2), "peer_group_size")):
        with pytest.raises(ValueError, match=match):
            dm.check_engine(engine(**bad), UMA)


def test_missing_moe_boundary_token(runtime, tmp_path, monkeypatch):
    from _dsv41 import one_layer, release

    monkeypatch.setenv(dm.RELEASE_ENV, release(tmp_path, one_layer(), boundary=None))
    monkeypatch.setattr(dm._PqxDeepseekV41, "_model_module", object())
    config = engine()
    config.quant_config = configured(runtime, tmp_path)
    assert not config.quant_config._tied
    monkeypatch.setattr(config.quant_config.release, "read", lambda name: pytest.fail(f"read {name} without an MoE boundary"))
    with pytest.raises(ValueError, match="declares one of .*moe_reference_boundaries.*moe_tp_fp32_partial"):
        dm._PqxDeepseekV41(vllm_config=config)


@pytest.mark.parametrize("fmt", ["mxfp4", "mxfp8_32x32"])
def test_mx_preflight_before_loading(runtime, monkeypatch, fmt):
    config = engine()
    config.quant_config = runtime.config({})
    config.quant_config.release = NS(read=lambda name: pytest.fail(f"read {name} before MX preflight"))
    config.quant_config.checkpoint = NS(leaves={"mx": NS(quant_format=fmt)})
    monkeypatch.setattr(dm._PqxDeepseekV41, "_model_module", object())
    monkeypatch.setattr(dm, "detect_host_topology", lambda **kwargs: UMA)
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("cpu"))
    with pytest.raises(ValueError, match="requires SM121"):
        dm._PqxDeepseekV41(vllm_config=config)
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("cuda", 2))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    with pytest.raises(ValueError, match="requires SM121"):
        dm._PqxDeepseekV41(vllm_config=config)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1) if device.index == 2 else (12, 0))
    dm.check_engine(config, UMA)
    config.parallel_config.enable_expert_parallel = True
    config.parallel_config.tensor_parallel_size = 2
    if fmt == "mxfp4":
        with pytest.raises(ValueError, match="EP=1"):
            dm._PqxDeepseekV41(vllm_config=config)
    else:
        dm.check_engine(config, UMA)


def test_resident_tables_are_refused_on_unified_memory():
    stock = NS(model_config=NS(hf_config=NS(engram_num_embeddings=[384_006_168, 384_016_682], engram_head_dim=256)), engram_config=NS(peer_group_store=None))
    with pytest.raises(ValueError, match="the Engram tables take 202758032400 B"):
        dm.refuse_resident_tables(stock, UMA)
    dm.refuse_resident_tables(stock, DISCRETE)
    stock.engram_config.peer_group_store = "store"
    dm.refuse_resident_tables(stock, UMA)
    with pytest.raises(ValueError, match="PQX_ENGRAM_MODE must be one of"):
        tiering.parse_engram_mode("resident")
    assert tiering.parse_engram_mode(None) == "nvme"


NAMES = [f"layers.{i}.attn.{p}" for i in range(4) for p in ("wq_b", "wo_b")]


@pytest.fixture
def stages(runtime, tmp_path):
    """stage(rank) -> a config whose layers are split 2 and 2, and the tensors that each stage keeps."""
    data = {k: v for name in NAMES for k, v in dense(name).items()} | {"norm.weight": ("BF16", [128], bytes(256)), "embed.weight": ("BF16", [16, 128], bytes(4096))}
    write(tmp_path, data)

    def stage(rank):
        cfg = configured(runtime, tmp_path)
        cfg.assign_stage([n for n in NAMES if int(n.split(".")[1]) // 2 != rank] + [["norm"], ["embed"]][rank], f"pipeline stage {1 - rank}")
        cfg._claim([n for n in NAMES if int(n.split(".")[1]) // 2 == rank])
        return cfg, [k for k in data if k not in cfg._remote_keys]
    return stage


def test_each_stage_counts_its_own_writes(stages):
    kept = []
    for rank in range(2):
        cfg, local = stages(rank)
        cfg.verify_complete_consumption()
        for key in local:
            cfg.record_write(key, key, held=0 if key.endswith(".urtq1") else None)
        cfg.verify_complete_consumption(require_writes=True)
        kept.append(((rank, 0, 0), cfg.rank_ledger()))
        assert {how for how, *_ in kept[-1][1].values()} == {"held", "remote"}
    assert reconcile(kept) == {(0, 0, 0): 4 * (128 * 128 // 256 * 48 + 256) + 16 * 128, (1, 0, 0): 4 * (128 * 128 // 256 * 48 + 256) + 128}


def test_a_stage_with_a_wrong_tensor_fails(stages):
    cfg, local = stages(0)
    for key in local[1:]:
        cfg.record_write(key, key)
    with pytest.raises(ValueError, match=f"missing or unexpected writes.*{local[0]}"):
        cfg.verify_complete_consumption(require_writes=True)
    with pytest.raises(ValueError, match="duplicate write"):
        cfg.record_write(local[1], local[1])
    with pytest.raises(ValueError, match="which pipeline stage 1 keeps"):
        cfg.record_write("layers.2.attn.wq_b.su", "layers.2.attn.wq_b.su")
    with pytest.raises(ValueError, match="belong to another pipeline stage"):
        cfg._claim(["layers.3.attn.wo_b"])
    with pytest.raises(ValueError, match="this rank must keep it"):
        cfg.record_write(local[0], local[0], discard=True)
    cfg.expect_discards([local[0]])
    with pytest.raises(ValueError, match="missing or unexpected writes"):  # A drop that never happened.
        cfg.verify_complete_consumption(require_writes=True)
    cfg.record_write(local[0], local[0], discard=True)
    cfg.verify_complete_consumption(require_writes=True)


def test_vllm_decides_the_stages(runtime, tmp_path, monkeypatch):
    names = [dm.TEXT + n for n in NAMES] + [dm.TEXT + "norm", dm.TEXT + "embed_tokens", "language_model.lm_head"]
    seen = {}
    cfg = NS(checkpoint=NS(leaves=dict.fromkeys(names)), excluded_leaves={}, assign_stage=lambda n, owner: seen.update({owner: set(n)}))
    for rank, layers in ((0, range(0, 2)), (1, range(2, 4))):
        runtime.module("vllm.distributed", get_pp_group=lambda: NS(rank_in_group=rank, world_size=2))
        runtime.module("vllm.distributed.utils", get_pp_indices=lambda n, r, size: (2 * r, 2 * r + 2))
        seen.clear()
        assert dm.assign_stages(cfg, {"num_hidden_layers": 4}) == layers
        ends = [{dm.TEXT + "embed_tokens"}, {dm.TEXT + "norm", "language_model.lm_head"}]
        assert seen == {f"pipeline stage {1 - rank}": {n for n in names if f"layers.{2 - 2 * rank}." in n or f"layers.{3 - 2 * rank}." in n} | ends[1 - rank]}
    cfg.checkpoint.leaves["mtp.0.norm"] = None
    with pytest.raises(ValueError, match="mtp.0.norm is on no pipeline stage"):
        dm.assign_stages(cfg, {"num_hidden_layers": 4})


@pytest.mark.parametrize("places", [[(0, 0, 0)], [(0, 0, 0), (0, 1, 0)], [(0, 0, 0), (0, 1, 1)], [(0, 0, 0), (1, 0, 0)]])
def test_only_a_scalar_urtq1_marker_can_keep_no_stored_elements(places):
    def ranks(key, size):
        return [(p, {key: ("remote" if p[0] else "held", 0, size)}) for p in places]

    for key, size in (("w.weight", 1000), ("w.weight", 1), ("w.urtq1", 1000)):
        with pytest.raises(ValueError, match="is not one complete tensor"):
            reconcile(ranks(key, size))
    assert reconcile(ranks("w.urtq1", 1)) == reconcile(ranks("empty.weight", 0)) == dict.fromkeys(places, 0)


def test_the_ranks_together_hold_every_tensor_once():
    marker = {"m.urtq1": ("held", 0, 1)}
    tp = [((0, r, 0), {"slice": ("held", 8, 16), "whole": ("held", 4, 4), "g0": (("held", 6, 6), ("discarded", 0, 6))[r], "table": ("external", 0, 9),
                       "gone": ("excluded", 0, 5)} | marker) for r in range(2)]
    ep = [((0, r, r), {"w": (("held", 6, 6), ("remote", 0, 6))[r], "norm": ("held", 3, 3)} | marker) for r in range(2)]
    pp = [((r, 0, 0), {"a": (("held", 6, 6), ("remote", 0, 6))[r], "b": (("remote", 0, 3), ("held", 3, 3))[r]}) for r in range(2)]
    assert reconcile(tp) == {(0, 0, 0): 18, (0, 1, 0): 12} and reconcile(ep) == {(0, 0, 0): 9, (0, 1, 1): 3} and reconcile(pp) == {(0, 0, 0): 6, (1, 0, 0): 3}
    for good, rank, key, cell, match in (
            (tp, 1, "slice", ("held", 7, 16), "is not one complete tensor"), (tp, 1, "slice", ("missing", 0, 16), "slice is missing on"),
            (tp, 0, "g0", ("discarded", 0, 6), "used by 0 pipeline stages"), (ep, 0, "w", ("remote", 0, 6), "used by 0 pipeline stages"),
            (tp, 1, "table", ("held", 0, 9), "is not one complete tensor"), (pp, 1, "a", ("held", 6, 6), "used by 2 pipeline stages"),
            (pp, 0, "a", ("held", 5, 6), "is not one complete tensor")):
        bad = copy.deepcopy(good)
        bad[rank][1][key] = cell
        with pytest.raises(ValueError, match=match):
            reconcile(bad)
    with pytest.raises(ValueError, match="do not describe one checkpoint"):
        reconcile([tp[0], ((0, 1, 0), pp[0][1])])
