"""Check the plugin against the real classes of an unpatched vLLM, on a CPU. pytest does not collect this file.

    python3 -B tests/check_stock_vllm.py CONFIG_JSON OUT_DIR        # config.json of the released DeepSeek V4.1

vLLM builds, loads and runs the registered model class from a small release with the released names and 40 layers. One rank,
two pipeline stages, two tensor ranks and two expert ranks run as processes that talk over gloo. Only what needs a GPU is
replaced: streams, the device generation, the gate and routing kernels, the tokenizer files, and pqx_ext."""

import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

import _dsv41
import _native

BF16 = torch.bfloat16
REFERENCE, PARTIAL = "moe_reference_boundaries", "moe_tp_fp32_partial"
# name of a release -> what it differs in from the released layout. A ring release declares its Engram tables in the config.
RELEASES = {"raw": {}, "ring": {"rings": True}, "ring partial": {"rings": True, "boundary": PARTIAL}, "headless": {"head": False}}
# name -> (release, tensor parallel size, pipeline parallel size, expert parallel, tier of embed_tokens)
TOPOLOGIES = {"tp1": ("raw", 1, 1, False, "resident"), "pp2": ("ring", 1, 2, False, "nvme"), "ep2": ("raw", 2, 1, True, "nvme"),
              "tp2": ("ring partial", 2, 1, False, "nvme")}
results, HERE = {}, Path(__file__)


def check(fn):
    try:
        results[fn.__name__] = {"pass": True, "detail": fn()}
    except BaseException:  # One failed check must not hide the others. The exit status still reports it.
        results[fn.__name__] = {"pass": False, "detail": traceback.format_exc()[-2500:]}
    print(json.dumps({fn.__name__: results[fn.__name__]}, default=str)[:2600], flush=True)


def refused(match, call):
    try:
        call()
    except (ValueError, NotImplementedError, ImportError) as error:
        assert match in str(error), f"expected {match!r}, got {error}"
        return str(error)[:160]
    raise AssertionError(f"accepted, expected {match!r}")


def stand_ins():
    """The parts of the process that need a GPU."""
    import transformers
    from vllm import _custom_ops
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.models.deepseek_v41.common import engram
    from vllm.platforms import current_platform
    from vllm.platforms.interface import DeviceCapability

    import vllm_pqx
    from vllm_pqx import ops, row_tables

    class Stream:
        def __init__(self, *args, **kwargs):
            pass

    def route(weights, ids, _, logits, renormalize, scale, bias, tokens, table, is_padding=None, bias_vl=None, image_sentinel_lo=0):
        """vLLM's routing kernel for sqrtsoftplus: the best biased scores first, and weights from the scores without the bias."""
        assert table is None and is_padding is None and bias_vl is None
        scores = torch.nn.functional.softplus(logits.float()).sqrt()
        best = (scores + bias).topk(ids.shape[1], -1)[1]
        share = scores.gather(1, best)
        ids.copy_(best)
        weights.copy_((share / (share.sum(-1, keepdim=True) + 1e-20) if renormalize else share) * scale)

    def gate(self, x):
        """On CUDA, cuBLAS writes the logits of a BF16 gate in FP32. vLLM's CPU fallback rounds them to BF16 first."""
        assert self.out_dtype == torch.float32 and self.weight.dtype == BF16
        return x.float() @ self.weight.float().T, None

    GateLinear.forward = gate
    _custom_ops.topk_hash_softplus_sqrt = route
    torch.cuda.Stream = Stream
    type(current_platform).get_device_capability = classmethod(lambda cls, device_id=0: DeviceCapability(12, 1))  # GB10
    transformers.AutoTokenizer.from_pretrained = lambda *args, **kwargs: None
    engram.build_compressed_token_map = lambda tokenizer: ([i % 50 for i in range(256)], 50)
    ops.get_urtq_ext = lambda device: _native.extension()
    row_tables.require_tier = lambda fd, tier, label: None  # The container's file system has no tier to prove.
    vllm_pqx.register()


def engine(root, *, tp=1, pp=1, ep=False, eager=True, share=0.8, load_format="pqx", **changes):
    from vllm.config import CacheConfig, DeviceConfig, LoadConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig

    model = ModelConfig(model=str(root), tokenizer=str(root), skip_tokenizer_init=True, dtype="bfloat16", enforce_eager=eager, max_model_len=4096,
                        language_model_only=changes.pop("text_only", True))
    return VllmConfig(model_config=model, device_config=DeviceConfig("cpu"), load_config=LoadConfig(load_format=load_format),
                      parallel_config=ParallelConfig(tensor_parallel_size=tp, pipeline_parallel_size=pp, enable_expert_parallel=ep),
                      scheduler_config=SchedulerConfig(max_num_batched_tokens=64, max_num_seqs=2, max_model_len=4096, is_encoder_decoder=False),
                      cache_config=CacheConfig(gpu_memory_utilization=share), **changes)


def connect(config, rank, world, port, tp, pp):
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import init_distributed_environment, initialize_model_parallel

    with set_current_vllm_config(config):
        init_distributed_environment(world_size=world, rank=rank, distributed_init_method=f"tcp://localhost:{port}", local_rank=rank, backend="gloo")
        initialize_model_parallel(tp, pp)


def load(config, edit=None):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader import get_model_loader
    from vllm_pqx import loader

    real = loader.shard_tensors
    loader.shard_tensors = (lambda *args: edit(real(*args))) if edit else real
    try:
        with set_current_vllm_config(config):
            return get_model_loader(config.load_config).load_model(config, config.model_config)
    finally:
        loader.shard_tensors = real


def tensors(root):
    from vllm_pqx import loader
    from vllm_pqx.release import Release

    return dict(loader.shard_tensors(Release(root, os.environ["PQX_RELEASE_SHA256"]), "model.safetensors"))


def reference_moe(t, layer, x, partial):
    """inference/model.py Gate, Expert and MoE, from the stored planes. partial leaves out the casts of whole outputs."""
    f = f"layers.{layer}.ffn"
    w = lambda name: _native.matrix(*(t[f"{f}.{name}.{s}"] for s in ("ext.trellis", "su", "sv")))
    scores = torch.nn.functional.softplus(x.float() @ t[f"{f}.gate.weight"].float().T).sqrt()
    ids = (scores + t[f"{f}.gate.e_score_correction_bias"]).topk(3, -1)[1]
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * 1.5
    cast = (lambda y: y) if partial else (lambda y: y.to(BF16).float())

    def expert(name, row, weight=1.0):
        gate, up = (row.float() @ w(f"{name}.{r}") for r in ("w1", "w3"))
        gate, up = gate.to(BF16).float().clamp(max=10), up.to(BF16).float().clamp(-10, 10)
        return cast((weight * (torch.nn.functional.silu(gate) * up)).to(BF16).float() @ w(f"{name}.w2"))

    out = []
    for row, routes, share in zip(x, ids.tolist(), weights.tolist()):
        total = torch.zeros(x.shape[1])
        for e, weight in sorted(zip(routes, share)):
            total = total + expert(f"experts.{e}", row, weight)
        out.append((total + expert("shared_experts", row)).to(BF16))
    return torch.stack(out)


def one_rank(root, name, rank, out):
    """Load one rank of a topology, run what a CPU can run, and write what the parent compares."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.models.registry import ModelRegistry

    kind, tp, pp, ep, tier = TOPOLOGIES[name]
    partial, os.environ["PQX_EMBED_MODE"] = RELEASES[kind].get("boundary") == PARTIAL, tier
    stand_ins()
    config = engine(root, tp=tp, pp=pp, ep=ep)
    connect(config, rank, tp * pp, 29540 + list(TOPOLOGIES).index(name), tp, pp)
    model = load(config)
    assert type(model) is ModelRegistry.resolve_model_cls(["DeepseekV41ForCausalLM"], config.model_config)[0]
    text, cfg, t = model.language_model, config.quant_config, tensors(root)
    stage = rank if pp > 1 else 0
    layers = range(text.model.start_layer, text.model.end_layer)
    assert layers == (range(40) if pp == 1 else range(20 * stage, 20 * stage + 20)), layers
    ledger = cfg.rank_ledger()
    place = [stage, rank if tp > 1 else 0, rank if ep else 0]
    found = {"place": place, "layers": [layers.start, layers.stop], "ledger": ledger, "same": {}}
    x = (torch.randn(5, 128, generator=torch.Generator().manual_seed(9)) * 2).to(BF16)
    same = lambda got, want: {"dtype": str(got.dtype), "equal": round(float((got == want).float().mean()), 4),
                              "relative_l2": float((got.double() - want.double()).norm() / want.double().norm())}

    # The expert sums, through vLLM's router, runner and shared expert.
    with set_current_vllm_config(config), set_forward_context(None, config, num_tokens=len(x)):
        got = text.model.layers[layers[3]].ffn(x, torch.zeros(len(x), dtype=torch.long))
    want = reference_moe(t, layers[3], x, partial)
    found["same"]["experts"] = same(got, want)
    assert got.dtype == BF16 and (got == want).float().mean() > (0.999 if tp == 1 else 0.97), found["same"]
    assert (got.float() - want.float()).abs().max() <= want.float().abs().max() / 128  # One BF16 step at the largest value.

    # The quantized head: FP32 logits, gathered over the vocabulary shards.
    if stage == pp - 1:
        logits = model.compute_logits(x)
        want = x.float() @ _native.matrix(*(t[f"lm_head.{s}"] for s in ("ext.trellis", "su", "sv")))
        if logits is not None:  # vLLM gathers on the first tensor rank only.
            found["same"]["logits"] = same(logits, want)
            assert logits.dtype == torch.float32 and logits.shape == want.shape and torch.allclose(logits, want, rtol=1e-4, atol=1e-6)
            assert (logits != logits.to(BF16).float()).float().mean() > 0.9  # Not a rounded result in a wide type.
    else:
        assert type(text.lm_head).__name__ == "PPMissingLayer" and "language_model.lm_head" in cfg._stage_leaves

    # Token embeddings: from the file or resident, over the vocabulary shards.
    if stage == 0:
        ids = torch.tensor([0, 255, 127, 128, 0, 9])
        assert text.model.embed_tokens.weight.numel() == (0 if tier == "nvme" else 256 * 128 // tp)
        assert torch.equal(model.embed_input_ids(ids.clone()), t["embed.weight"][ids])

    # Engram rows of this rank's heads, a step that dies between the two callbacks, and a step of the same length after it.
    engrams = {i: text.model.layers[i].engram for i in layers if text.model.layers[i].engram is not None}
    assert list(engrams) == ([1, 14] if stage == 0 else []) and not any(list(e.embed_tokens.parameters()) for e in engrams.values())
    for i, engram in engrams.items():
        table = engram.embed_tokens
        table.source.table.ext = SimpleNamespace(ngram_dequant=_dsv41.ring_dequant)
        sizes = text.model.engram_layout.primes[engram.layer_hash_index]
        sizes, offsets = [p for order in sizes for p in order], text.model.engram_layout.offsets[engram.layer_hash_index]
        g = torch.Generator().manual_seed(i)
        ids = [torch.stack([torch.randint(0, p, (4,), generator=g) for p in sizes], 1) + offsets for _ in range(2)]
        io = table.source.table._io

        def dies(*args, **kwargs):
            engram.prepare_embeddings(ids[0])
            assert io.op is not None
            raise RuntimeError("a kernel failed")

        text.__dict__["forward"] = dies
        model.engram_steps.begin()
        try:
            model(None, None)
        except RuntimeError as error:
            assert "a kernel failed" in str(error)
        del text.__dict__["forward"]
        assert io.op is None and engram._ticket is None
        engram.prepare_embeddings(ids[0])  # An abandoned step again, which only the hook of the next step ends.
        model.engram_steps.begin()
        assert io.op is None
        refused("has no request for 4 tokens", lambda: engram._ready_rows(4))
        engram.prepare_embeddings(ids[1])
        rows = engram._ready_rows(4)
        row, first = _dsv41.table_row(root, i), table.head_start
        want = [[row(r, h) for h, r in enumerate(line) if first <= h < first + table.part_n_hash_cols] for line in ids[1].tolist()]
        assert rows.tolist() == want, i
    found["engram_heads"] = {i: [e.embed_tokens.head_start, e.embed_tokens.part_n_hash_cols] for i, e in engrams.items()}
    state = model.get_model_state_cls()
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    assert issubclass(state, DeepseekV41ModelState) and state.prepare_inputs is not DeepseekV41ModelState.prepare_inputs
    from vllm_pqx import ops
    found["routes"] = ops.urtq1_route_census(model)["urtq1"]["native"]
    found["resident_bytes"] = sum(ops.resident_bytes_by_device(model).values())
    Path(out).write_text(json.dumps(found))


def refusals(root, headless, out):
    """Every refusal comes from the registered class with vLLM's own config objects, before a weight is read."""
    from vllm.config import CompilationConfig, EngramConfig
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm_pqx import dsv41_model
    from vllm_pqx.tiering import HostTopology

    stand_ins()
    pinned = os.environ["PQX_RELEASE_SHA256"]
    good = engine(root)
    connect(good, 0, 1, 29550, 1, 1)
    cls, found = dsv41_model.PqxDeepseekV41ForCausalLM, {}
    host = lambda uma: setattr(dsv41_model, "detect_host_topology", lambda device: HostTopology(uma, 1 << 36, 1 << 36, device_total_bytes=128 << 30))

    def build(config, kind=None):
        with set_default_torch_dtype(BF16):
            return initialize_model(config, model_class=kind)

    host(True)
    found["no memory limit"] = refused("--gpu-memory-utilization below 1.0", lambda: build(engine(root, share=None)))
    found["memory limit of 1"] = refused("--gpu-memory-utilization below 1.0", lambda: build(engine(root, share=1.0)))
    host(False)
    for mode in ("FULL", "FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"):
        full = engine(root)
        full.model_config.enforce_eager, full.compilation_config = False, CompilationConfig(cudagraph_mode=mode, use_breakable_cudagraph=True)
        found[f"graphs {mode}"] = refused("a full CUDA graph cannot do", lambda: build(full))
    peers = engine(root)
    peers.engram_config = EngramConfig(peer_group_size=2, peer_group_store="meeting-point")
    found["peer pool"] = refused("Remove peer_group_size", lambda: build(peers))
    found["load format"] = refused("--load-format pqx", lambda: build(engine(root, load_format="auto")))
    found["vision tower"] = refused("--language-model-only", lambda: build(engine(root, text_only=False)))
    other = engine(root)
    other.model_config.model_arch_config.architectures = ["DeepseekV41ForConditionalGeneration"]
    found["architecture"] = refused("config.json must have ['DeepseekV41ForCausalLM']", lambda: build(other))
    bias = engine(root)
    bias.model_config.hf_config.vision_n_layers = 2
    assert build(bias).language_model.model.layers[0].ffn.gate.bias_vl is None  # No bias_vl in the artifact, so none in the model.
    copy = root.parent / "copy" / "engram"  # Another copy of the release may serve the rows, but only with the same bytes.
    copy.mkdir(parents=True)
    for layer in (1, 14):
        blob = bytearray((root / f"engram/L{layer}.safetensors").read_bytes())
        blob[-1] ^= layer // 14
        (copy / f"L{layer}.safetensors").write_bytes(blob)
    os.environ["PQX_NVME_ROOT"] = str(copy.parent)
    found["changed table"] = refused("layers.14.engram.embed: file sha256 differs", lambda: build(engine(root)))
    del os.environ["PQX_NVME_ROOT"]
    lost = engine(root)
    files = lost.quant_config.release.digests
    files.pop("engram/L14.safetensors")
    found["table without a digest"] = refused("engram/L14.safetensors is not in SHA256SUMS", lambda: build(lost))
    os.environ["PQX_ENGRAM_MODE"] = "resident"
    found["resident mode"] = refused("PQX_ENGRAM_MODE must be one of", lambda: build(engine(root)))
    del os.environ["PQX_ENGRAM_MODE"]

    rocm = type("Rocm", (dsv41_model._PqxDeepseekV41, torch.nn.Module), {})
    found["ROCm"] = refused("no adapter for DeepSeek V4.1 on ROCm", lambda: build(engine(root), rocm))
    # The released checkpoint has no PQX config, so vLLM's own class would allocate the tables.
    host(True)
    stock = SimpleNamespace(quant_config=None, engram_config=EngramConfig(), model_config=SimpleNamespace(hf_config=SimpleNamespace(
        engram_num_embeddings=[384006168, 384016682], engram_head_dim=256)))
    found["resident tables on unified memory"] = refused("the Engram tables take 202758032400 B", lambda: cls(vllm_config=stock))
    host(None)

    without = lambda key: lambda items: (item for item in items if item[0] != key)
    twice = lambda key: lambda items: (x for item in items for x in ([item] * 2 if item[0] == key else [item]))
    found["missing plane"] = refused("missing", lambda: load(engine(root), without("layers.3.attn.wo_a.g5.sv")))
    found["missing norm"] = refused("layers.7.attn.q_norm.weight", lambda: load(engine(root), without("layers.7.attn.q_norm.weight")))
    found["duplicate plane"] = refused("duplicate", lambda: load(engine(root), twice("lm_head.su")))
    os.environ["PQX_RELEASE_SHA256"] = (headless / "PIN").read_text()
    found["missing head"] = refused("lm_head missing checkpoint leaves", lambda: build(engine(headless)))
    os.environ["PQX_RELEASE_SHA256"] = pinned
    Path(out).write_text(json.dumps(found))


def parent(config_path, out):
    released = json.loads(Path(config_path).read_text())["text_config"]
    text = _dsv41.text_config(released)
    base, env, children = Path(tempfile.mkdtemp()), dict(os.environ), {}
    pins = {}
    for name, options in RELEASES.items():
        (base / name).mkdir()
        pins[name] = _dsv41.release(base / name, text, **options)
        (base / name / "PIN").write_text(pins[name])

    def start(tag, root, *args):
        with open(out / f"{tag}.log", "w") as log:
            children[tag] = subprocess.Popen([sys.executable, "-B", str(HERE), *map(str, args)], stdout=log, stderr=log, env=env | {"PQX_RELEASE_SHA256": pins[root]})

    for name, (kind, tp, pp, *_) in TOPOLOGIES.items():
        for rank in range(tp * pp):
            start(f"{name}-{rank}", kind, "--rank", base / kind, name, rank, out / f"{name}-{rank}.json")
    start("refusals", "raw", "--refusals", base / "raw", base / "headless", out / "refusals.json")

    @check
    def registered_classes():
        import vllm_pqx
        from vllm.model_executor.models.registry import ModelRegistry, _ModelInfo
        from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM

        assert "DeepseekV41ForCausalLM" in ModelRegistry.get_supported_archs() and "DeepseekV41ForConditionalGeneration" not in ModelRegistry.get_supported_archs()
        vllm_pqx.register()
        from vllm_pqx.dsv41_model import PqxDeepseekV41ForCausalLM

        for arch in ("DeepseekV41ForCausalLM", "DeepseekV41ForConditionalGeneration"):
            assert ModelRegistry.models[arch].load_model_cls() is PqxDeepseekV41ForCausalLM
        ours, stock = (_ModelInfo.from_model_cls(c) for c in (PqxDeepseekV41ForCausalLM, DeepseekV41ForCausalLM))
        import dataclasses
        differs = {f.name for f in dataclasses.fields(ours) if getattr(ours, f.name) != getattr(stock, f.name)}
        assert issubclass(PqxDeepseekV41ForCausalLM, DeepseekV41ForCausalLM) and differs <= {"architecture"}, differs
        return {"class": PqxDeepseekV41ForCausalLM.__name__, "same_interfaces_as_stock": True}

    @check
    def pipeline_cuts_without_relay():
        from vllm.distributed.utils import get_pp_indices
        from vllm.models.deepseek_v41.nvidia.pipeline import get_pipeline_boundaries

        config, n = SimpleNamespace(**released), released["num_hidden_layers"]
        free = [cut for cut in range(1, n) if not get_pipeline_boundaries(config, [(0, cut), (cut, n)])[0].needs_relay]
        split = [get_pp_indices(n, r, 2) for r in range(2)]
        assert split == [(0, 20), (20, 40)] and 20 in free
        return {"cuts_without_relay": free, "default_split": split}

    @check
    def engram_hash_matches_the_tables():
        """The declared companions of each released table are the hash that vLLM computes."""
        from vllm.models.deepseek_v41.common.engram import EngramLayout, compute_hash_multipliers
        from vllm_pqx.dsv41_tables import engram_vectors

        layout = EngramLayout.from_config(SimpleNamespace(**released))
        multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, layout.compressed_vocab_size)
        for i, (layer, (sizes, offsets, draws)) in enumerate(engram_vectors(released).items()):
            assert layer == layout.layer_ids[i] and sum(sizes) == layout.num_embeddings[i] == released["engram_num_embeddings"][i]
            assert list(sizes) == [p for order in layout.primes[i] for p in order]
            assert list(offsets) == layout.offsets[i].tolist() and list(draws) == multipliers[i].tolist()
        return {"rows": layout.num_embeddings, "heads": layout.n_hash_cols}

    @check
    def tiered_table_has_what_vllm_reads():
        import inspect
        import re
        from vllm.models.deepseek_v41.common.engram import Engram, EngramBatch
        from vllm.models.deepseek_v41.nvidia import model
        from vllm_pqx.dsv41 import TieredTable

        assert model.Engram is Engram and {"_create_embedding", "prepare_embeddings", "_ready_rows"} <= vars(Engram).keys()
        assert list(inspect.signature(Engram._create_embedding).parameters) == ["self", "layout", "layer_hash_index"]
        own = {"dim", "n_hash_cols", "part_n_hash_cols", "tp_size"}
        reads = set(re.findall(r"self\.embed_tokens\.(\w+)", inspect.getsource(Engram))) - {"lookup"}
        reads |= set(re.findall(r"engram\.embed_tokens\.(\w+)", inspect.getsource(model))) - {"collapse_huge_pages"}
        assert all(hasattr(TieredTable, a) for a in reads - own), reads
        assert "table.dp_size == 1" in inspect.getsource(EngramBatch.create)  # So vLLM never batches a tiered table.
        return sorted(reads)

    @check
    def kv_worker_on_the_vllm_class():
        """The KV worker moves blocks through vLLM's thread pool, and a submit that fails leaves no transfer behind."""
        import inspect
        import threading

        from vllm.v1.kv_offload.fs.worker import FileOp, ThreadPoolFSWorker
        from vllm_pqx.kv_store import PinnedKVWorker

        assert list(inspect.signature(PinnedKVWorker.submit_io).parameters) == list(inspect.signature(ThreadPoolFSWorker.submit_io).parameters)
        pages = torch.randint(0, 256, (4, 8192), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
        store = base / "kv"
        want = pages.clone()
        worker = PinnedKVWorker(SimpleNamespace(), 1, None, SimpleNamespace(tensors=[SimpleNamespace(tensor=pages)]), str(store), {"min_free_bytes": 0})
        ready, block = SimpleNamespace(synchronize=lambda: None), lambda name, row: (str(store / name), [FileOp(pages[row].data_ptr(), 8192, 0)])
        for is_store, rows in ((True, (0, 1)), (False, (2, 3))):
            for transfer in worker.submit_io([block(f"{i}.bin", row) for i, row in enumerate(rows)], is_store, ready):
                transfer.result(30)
        assert torch.equal(pages[2:], want[:2])
        worker._pool.shutdown()
        worker._pool, real = type(worker._pool)(4, thread_name_prefix="kv-check"), threading.Thread.start
        entered, drain = threading.Event(), threading.Event()

        def hold_first():
            entered.set()
            assert drain.wait(30)

        def start(thread):
            if thread.name == "kv-check_1":
                assert entered.wait(30)
                raise RuntimeError("can't start new thread")
            real(thread)

        # Keep the first thread busy until submit has cancelled the queued transfer.
        ready.synchronize = hold_first
        worker._end = lambda pending: drain.set() or PinnedKVWorker._end(pending)
        threading.Thread.start = start
        try:
            worker.submit_io([block("0.bin", 3), block("1.bin", 2)], False, ready)
            raise AssertionError("the second submit found a thread")
        except RuntimeError as error:
            assert "can't start new thread" in str(error)
            assert torch.equal(pages[3], want[0])
        finally:
            threading.Thread.start = real
            drain.set()
            worker.shutdown()
        assert torch.equal(pages[2], want[0])
        return {"direct_io": bool(worker.direct), "row_of_the_first_file": torch.equal(pages[3], want[0])}

    @check
    def flashinfer_has_the_sm120_sparse_mla_kernels():
        from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120_config

        topk = released["sliding_window"] + released["index_topk"]
        found = {heads: has_flashinfer_sparse_mla_sm120_config(heads, topk) for heads in (64, 32)}
        assert found == {64: True, 32: True}, found
        return {"topk": topk, "heads": found}

    failed = {}
    for tag, child in children.items():
        try:
            failed[tag] = child.wait(300)
        except subprocess.TimeoutExpired:
            child.kill()
            failed[tag] = "timeout"
    ranks = lambda name: [json.loads((out / f"{name}-{r}.json").read_text()) for r in range(TOPOLOGIES[name][1] * TOPOLOGIES[name][2])]

    def topology(name):
        def run():
            from vllm_pqx.ledger import reconcile

            bad = {tag: code for tag, code in failed.items() if tag.startswith(name) and code != 0}
            assert not bad, "\n".join(f"{tag} exit {code}\n{(out / f'{tag}.log').read_text()[-1800:]}" for tag, code in bad.items())
            found = ranks(name)
            kept = reconcile([(tuple(r["place"]), {k: tuple(v) for k, v in r["ledger"].items()}) for r in found])
            kinds = [{} for _ in found]
            for r, count in zip(found, kinds):
                for how, *_ in r["ledger"].values():
                    count[how] = count.get(how, 0) + 1
            return {"layers": [r["layers"] for r in found], "tensors": kinds, "elements_kept": list(kept.values()), "routes": [r["routes"] for r in found],
                    "resident_bytes": [r["resident_bytes"] for r in found], "engram_heads": [r["engram_heads"] for r in found], "same": [r["same"] for r in found]}
        run.__name__ = f"load_and_run_{name}"
        return run

    for name in TOPOLOGIES:
        check(topology(name))

    @check
    def refusals_before_the_load():
        assert failed["refusals"] == 0, (out / "refusals.log").read_text()[-2500:]
        return json.loads((out / "refusals.json").read_text())

    (out / "checks.json").write_text(json.dumps(results, indent=1, default=str))
    bad = [name for name, r in results.items() if not r["pass"]]
    print(f"{len(results) - len(bad)} of {len(results)} checks passed", f"FAILED {bad}" if bad else "", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "--rank":
        one_rank(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5])
    elif mode == "--refusals":
        refusals(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        sys.exit(parent(mode, Path(sys.argv[2])))
