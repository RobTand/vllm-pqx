"""embed_tokens on file tiers: placement, eager and replayed reads, vocabulary shards and the choice of the config."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_pqx import tiering
from _checkpoint import configured, dense, write
from test_release import record_hashes, seal
from test_row_tables import bf16, opened

GB = 1 << 30


def test_embed_file_tiers():
    def topo(uma, free, **kw):
        return tiering.HostTopology(uma, free, 100 * GB, **kw)

    nvme, rdma = {"nvme_roots": (Path("/n"),)}, {"rdma_store": tiering.RdmaEndpoint("r", "rdma://r", GB, mount_root=Path("/r"))}
    pick = tiering.select_embed_placement
    for uma in (True, False, None):
        assert pick(topo(uma, 90 * GB, **nvme), embed_bytes=GB, mode="nvme").backing_tier == "nvme"
        assert pick(topo(uma, 90 * GB, **rdma), embed_bytes=GB, mode="rdma").backing_tier == "rdma"
        for mode in ("nvme", "rdma"):
            with pytest.raises(ValueError, match="no .* tier"):
                pick(topo(uma, 90 * GB), embed_bytes=GB, mode=mode)
    with pytest.raises(ValueError, match="discrete VRAM"):
        pick(topo(True, 90 * GB, **nvme), embed_bytes=GB, mode="host_ram")
    with pytest.raises(ValueError, match="ring token"):
        pick(topo(True, 90 * GB, **nvme), embed_bytes=GB, mode="nvme", is_ring_embedding=True)
    # auto keeps a table that fits, streams one that does not, and follows the measured order.
    assert pick(topo(True, 90 * GB, **nvme), embed_bytes=GB, kv_bytes=GB, mode="auto").mode == "resident"  # cannot stream
    assert pick(topo(True, 2 * GB, **nvme), embed_bytes=GB, kv_bytes=GB, mode="auto").mode == "resident"  # no stager
    auto = {"embed_bytes": GB, "kv_bytes": GB, "mode": "auto", "file_tiers": True}
    assert pick(topo(True, 2 * GB, **nvme), **auto).mode == "nvme"
    assert pick(topo(True, 90 * GB, **nvme), **auto).mode == "nvme"  # The default on unified memory.
    assert {pick(topo(uma, 90 * GB, **nvme), **auto).mode for uma in (False, None)} == {"resident"}
    assert pick(topo(True, 90 * GB, **nvme), **auto, already_resident=True).mode == "resident"
    assert pick(topo(True, 90 * GB, **nvme), **auto, is_ring_embedding=True).mode == "resident"
    assert pick(topo(True, 90 * GB, **rdma), **auto).mode == "resident"
    assert pick(topo(True, 2 * GB, **rdma), **auto).mode == "rdma"  # Only when the pool cannot hold the table.
    assert pick(topo(True, 2 * GB), **auto).mode == "resident"
    for free in (2 * GB, 90 * GB):
        assert pick(topo(True, free, **nvme, **rdma), **auto).mode == "nvme"
    faster = topo(True, 2 * GB, **nvme, **rdma, tier_metrics=(
        tiering.TierMetrics("rdma", 5, 9, 17.8), tiering.TierMetrics("nvme:0", 168, 550, 23.8)))
    assert pick(faster, **auto).mode == "rdma"
    measured = topo(True, 2 * GB, **nvme, **rdma, tier_metrics=(
        tiering.TierMetrics("rdma", 225, 1940, 17.8), tiering.TierMetrics("nvme:0", 168, 550, 23.8)))
    assert pick(measured, **auto).backing_tier == "nvme:0"
    assert tiering.parse_embed_mode("nvme") == "nvme" and tiering.parse_embed_mode("rdma") == "rdma"


def streamed(table, **kwargs):
    from vllm_pqx import config

    spec, layer = table.spec, torch.nn.Module()
    layer.org_vocab_size, layer.reduce_results, layer.tp_size = spec.rows, True, 1
    method = config._StreamedEmbeddingMethod(table, **kwargs)
    method.create_weights(layer, spec.dim, [spec.rows], spec.dim, spec.rows, torch.bfloat16)
    return method, layer


def test_streamed_embedding_reads_every_step(tmp_path, runtime):
    path, sha, spec, data = bf16(tmp_path)
    capturing = [False]
    method, layer = streamed(opened(path, spec, sha, capturing=lambda: capturing[0]))
    assert layer.weight.numel() == 0 and layer.reduce_results is True
    layer.weight.weight_loader(layer.weight, data)
    with pytest.raises(ValueError, match="shape"):
        layer.weight.weight_loader(layer.weight, data[:3])
    first, second = torch.tensor([4, 9, 7]), torch.tensor([7, 1, 4])  # Equal length, other tokens, another order.
    kept = method.embedding(layer, first)
    assert torch.equal(method.embedding(layer, second), data[second])
    assert torch.equal(kept, data[first])  # A later step does not write to the rows of an earlier one.
    assert method.embedding(layer, first.view(1, 3)).shape == (1, 3, spec.dim)
    capturing[0] = True
    with pytest.raises(RuntimeError, match="inside a graph capture"):  # Also right after an eager step with the same ids.
        method.embedding(layer, first)
    method.table.close()


def test_a_replayed_graph_reads_the_new_ids(tmp_path, runtime):
    """A breakable graph records the read as a call between two segments and replays it with the captured addresses."""
    path, sha, spec, data = bf16(tmp_path)
    recorded = []

    def between_segments(read):
        def call(*args):
            recorded.append(lambda: read(*args))
            return read(*args)
        return call

    method, layer = streamed(opened(path, spec, sha), between_segments=between_segments)
    ids = torch.tensor([4, 9, 7])
    out = method.embedding(layer, ids)
    for step in ([1, 2, 3], [3, 2, 1], [49, 0, 49]):
        ids.copy_(torch.tensor(step))
        recorded[0]()
        assert torch.equal(out, data[step])
    ids.fill_(10 ** 6)  # A step that fails publishes nothing and does not block the next one.
    with pytest.raises(ValueError, match="out of range"):
        recorded[0]()
    assert torch.equal(out, data[[49, 0, 49]])
    ids.copy_(torch.tensor([8, 8, 1]))
    recorded[0]()
    assert torch.equal(out, data[[8, 8, 1]])
    method.table.close()


def test_a_graph_capture_reads_no_token_id(tmp_path, runtime, monkeypatch):
    """A capture runs the read before any kernel has written the ids. Only a replay has them, at the same addresses."""
    path, sha, spec, data = bf16(tmp_path)
    recorded, reads, capturing, full = [], [], [True], [False]

    def between_segments(read):
        def call(*args):
            recorded.append(lambda: read(*args))
            return read(*args)
        return call

    table = opened(path, spec, sha, capturing=lambda: full[0])
    start = table.start
    monkeypatch.setattr(table, "start", lambda rows: reads.append(rows.tolist()) or start(rows))
    method, layer = streamed(table, between_segments=between_segments, is_capturing=lambda: capturing[0])
    ids = torch.tensor([2 ** 62, -7, 10 ** 6])
    out = method.embedding(layer, ids)
    assert out.shape == (3, spec.dim) and not out.any()
    for unwritten in ([2 ** 62, -7, 10 ** 6], [4, 9, 7]):  # Old memory can also hold ids of real rows.
        ids.copy_(torch.tensor(unwritten))
        out.fill_(1)
        recorded[0]()
        assert not out.any() and not reads
    full[0] = True  # A full graph is refused first, also inside a breakable capture.
    with pytest.raises(RuntimeError, match="inside a graph capture"):
        recorded[0]()
    capturing[0] = full[0] = False
    for step in ([4, 9, 7], [49, 0, 49]):
        ids.copy_(torch.tensor(step))
        recorded[0]()
        assert torch.equal(out, data[step]) and reads.pop() == step and not reads
    ids.fill_(2 ** 62)
    with pytest.raises(ValueError, match="row id out of range"):
        recorded[0]()
    assert torch.equal(out, data[[49, 0, 49]])
    table.close()


@pytest.fixture
def pinned(tmp_path, runtime, monkeypatch):
    """A pinned release with a raw embed_tokens and lm_head. choose() asks the config for the method of embed_tokens."""
    from vllm_pqx import config, release

    data = torch.randn(8, 16, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16)
    raw = {"embed.weight": ("BF16", [8, 16], data.view(torch.uint8).numpy().tobytes()), "lm_head.weight": ("BF16", [8, 16], bytes(256))}
    (tmp_path / "m").mkdir()
    root = write(tmp_path / "m", dense() | raw, config={"tie_word_embeddings": False})
    pin, s = seal(root), NS(root=root, data=data, kind="nvme", proofs=[], uma=True, free=90 * GB, eager=True, graphs=None, breakable=False, capturing=False)
    runtime.module("vllm.compilation.breakable_cudagraph", eager_break_during_capture=lambda read: read,
                   BreakableCUDAGraphCapture=NS(is_active=lambda: s.capturing))
    runtime.module("vllm.config", get_current_vllm_config=lambda: NS(
        load_config=NS(load_format="pqx"), model_config=NS(enforce_eager=s.eager),
        compilation_config=NS(cudagraph_mode=s.graphs, use_breakable_cudagraph=s.breakable)))
    here = tiering.storage_of(root)
    for module in (config, tiering):
        monkeypatch.setattr(module, "storage_of", lambda p: replace(here, kind=s.kind))
    monkeypatch.setattr(tiering, "prove_rdma", lambda fd: s.proofs.append(os.fstat(fd).st_ino))
    monkeypatch.setattr(config, "detect_host_topology", lambda **kw: tiering.HostTopology(s.uma, s.free, 100 * GB, device_total_bytes=100 * GB))

    def choose(mode=None, pinned=True):
        for name, value in (("PQX_EMBED_MODE", mode), (release.RELEASE_ENV, pin if pinned else None)):
            monkeypatch.setenv(name, value) if value else monkeypatch.delenv(name, raising=False)
        cfg = configured(runtime, root)
        return cfg, cfg.get_quant_method(runtime.embedding(), "embed")

    s.choose = choose
    return s


@pytest.mark.parametrize("mirror", [False, True])
def test_streamed_embed_hashes_each_copy_once(pinned, tmp_path, monkeypatch, mirror):
    shard = next(pinned.root.glob("*.safetensors"))
    expected = [shard.stat().st_ino]
    if mirror:
        copy = tmp_path / shard.name
        copy.write_bytes(shard.read_bytes())
        monkeypatch.setenv(tiering.NVME_ROOT_ENV, str(tmp_path))
        expected.append(copy.stat().st_ino)
    hashed = record_hashes(monkeypatch)
    cfg, method = pinned.choose("nvme")
    cfg.release.close()
    assert hashed == expected
    assert torch.equal(method.embedding(None, torch.arange(len(pinned.data))), pinned.data)
    method.table.close()


def test_explicit_embed_tiers(pinned, tmp_path, monkeypatch):
    cfg, m = pinned.choose("nvme")
    assert torch.equal(m.embedding(None, torch.tensor([5, 0, 5])), pinned.data[[5, 0, 5]])
    assert cfg._embed_placement_decision.mode == "nvme" and not pinned.proofs and m.table._io.inline == 4
    pinned.capturing = True  # The method asks vLLM's own capture.
    assert not m.embedding(None, torch.tensor([2 ** 62])).any()
    pinned.capturing = False
    with pytest.raises(ValueError, match="needs PQX_RELEASE_SHA256"):
        pinned.choose("nvme", pinned=False)
    with pytest.raises(ValueError, match="tier rdma is required, but the file is served by nvme"):
        pinned.choose("rdma")
    pinned.kind = "rdma"
    shard = next(pinned.root.glob("*.safetensors"))
    pinned.choose("rdma")
    assert pinned.proofs == [shard.stat().st_ino]
    copy = tmp_path / "mirror"  # A mirror with other bytes is refused by the same release digest.
    copy.mkdir()
    blob = bytearray(shard.read_bytes())
    blob[-1] ^= 1
    (copy / shard.name).write_bytes(blob)
    monkeypatch.setenv(tiering.RDMA_ROOT_ENV, str(copy))
    with pytest.raises(ValueError, match="sha256 differs"):
        pinned.choose("rdma")


def test_auto_streams_embed_from_nvme_on_unified_memory(pinned):
    def mode(**changes):
        saved = {k: getattr(pinned, k) for k in changes}
        vars(pinned).update(changes)
        cfg, method = pinned.choose()
        vars(pinned).update(saved)
        chosen = cfg._embed_placement_decision.mode
        assert (method is not None) == (chosen == "nvme")
        return chosen

    full, piecewise = (NS(name=n, has_full_cudagraphs=lambda full=n == "FULL_AND_PIECEWISE": full) for n in ("FULL_AND_PIECEWISE", "PIECEWISE"))
    assert mode() == mode(eager=False) == mode(eager=False, graphs=NS(name="NONE")) == "nvme"
    assert mode(eager=False, graphs=piecewise, breakable=True) == "nvme"
    assert mode(eager=False, graphs=piecewise) == mode(eager=False, graphs=full, breakable=True) == "resident"  # A capture would refuse.
    assert mode(kind="disk") == mode(kind="nfs") == mode(kind="rdma") == mode(uma=None) == "resident"
    cfg, method = pinned.choose(pinned=False)
    assert method is None and cfg._embed_placement_decision.mode == "resident"


def test_a_ring_embedding_refuses_every_other_tier(runtime, tmp_path, monkeypatch):
    from vllm_pqx import config

    ring = {"embed.trellis": ("I16", [8, 33], bytes(8 * 33 * 2)), "embed.signs": ("F16", [1, 256], bytes(512))}
    write(tmp_path, dense() | ring, edit=lambda storage: storage["embed"].update(quant_format="mul1_ring"))
    cfg = configured(runtime, tmp_path)
    monkeypatch.setattr(config, "_ring_method", lambda layer, leaf, cfg: "ring")
    for mode in ("host_ram", "nvme", "rdma"):
        monkeypatch.setenv("PQX_EMBED_MODE", mode)
        with pytest.raises(ValueError, match=f"stay resident; {mode} refused"):
            cfg.get_quant_method(runtime.embedding(), "embed")
    monkeypatch.setenv("PQX_EMBED_MODE", "resident")
    assert cfg.get_quant_method(runtime.embedding(), "embed") == "ring"


def test_streamed_embedding_with_vocabulary_shards(tmp_path, runtime):
    """vLLM's TP path: masked shard-local ids in, foreign tokens zeroed, one sum over the ranks."""
    from vllm_pqx import config

    path, sha, spec, data = bf16(tmp_path)
    ids, half, total = torch.tensor([0, 24, 25, 49, 30, 3]), spec.rows // 2, 0
    for rank in range(2):
        table = opened(path, spec, sha)
        method, layer = config._StreamedEmbeddingMethod(table), torch.nn.Module()
        layer.org_vocab_size, layer.reduce_results, layer.tp_size = spec.rows, True, 2
        layer.shard_indices = NS(org_vocab_start_index=rank * half)
        method.create_weights(layer, spec.dim, [half], spec.dim, half, torch.bfloat16)
        foreign = (ids < rank * half) | (ids >= (rank + 1) * half)
        local = (ids - rank * half).masked_fill(foreign, 0)
        out = method.embedding(layer, local)
        assert torch.equal(out[~foreign], data[ids[~foreign]])
        total = total + out.masked_fill_(foreign.unsqueeze(-1), 0)
        table.close()
    assert layer.reduce_results is True and torch.equal(total, data[ids])
