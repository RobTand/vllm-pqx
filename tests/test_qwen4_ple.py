"""CPU unit tests for Qwen4 PLE sidecar validation, companion layout, resident & streaming decode."""

import gc
import hashlib
import os
import struct
from types import SimpleNamespace

import pytest
import torch

from _qwen4 import SMALL_TEXT_CONFIG, fake_ngram_ext, write_ple_sidecar
from vllm_pqx import qwen4_ple as ple, qwen4_tiering as tiering, ring

GB = 1 << 30


def test_expected_ple_layout_matches_qwen4_defaults_without_sympy():
    # Exact prime progression starting at 10_000_000 for default Qwen4-35B-A3B.
    vec = ple.expected_ple_layout(None)
    assert vec.head_vocab_sizes == (
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
    )
    assert vec.head_offsets[0] == 0 and vec.head_offsets[-1] == sum(vec.head_vocab_sizes[:-1])
    assert vec.logical_rows == sum(vec.head_vocab_sizes)
    assert vec.padded_rows % 512 == 0 and vec.padded_rows >= vec.logical_rows
    assert vec.layer_multipliers == (23703573157769, 20109073645365, 8052911324071)
    assert ple._next_prime(0) == 2 and ple._next_prime(1) == 2 and ple._next_prime(2) == 3 and ple._next_prime(3) == 5


def test_resolve_ple_sidecar_binding(runtime, tmp_path):
    sidecar = tmp_path / "ngram_embedding.safetensors"
    tensors, _, _ = write_ple_sidecar(sidecar, SMALL_TEXT_CONFIG, k=4)
    spec, _ = ring.inspect_ple_sidecar_with_tensors(sidecar, require_strict_format=True)
    binding = ple.resolve_ple_sidecar_binding(str(tmp_path), spec)
    assert binding is not None and binding.owner == ple.PLE_SIDECAR_OWNER
    assert binding.tensor_keys == frozenset(tensors) and binding.name == ple.BINDING

    other = tmp_path / "other.safetensors"
    write_ple_sidecar(other, SMALL_TEXT_CONFIG, k=4, owner="other.ngram_embedding")
    other_spec, _ = ring.inspect_ple_sidecar_with_tensors(other, require_strict_format=True)
    assert ple.resolve_ple_sidecar_binding(str(tmp_path), other_spec) is None


def test_read_and_validate_ple_companions_and_refusals(tmp_path):
    good = tmp_path / "good.safetensors"
    tensors, _, bias = write_ple_sidecar(good, SMALL_TEXT_CONFIG, k=4)
    layout = ple.read_and_validate_ple_companions(good, SMALL_TEXT_CONFIG)
    assert layout.spec.prefix == ple.PLE_SIDECAR_OWNER and layout.spec.k == 4
    assert layout.tensor_keys == frozenset(tensors) and len(layout.shard_offsets) == 2
    assert torch.equal(layout.adapter.head_bias, bias)

    # Non-finite head_bias refused.
    bad_bias = bias.clone()
    bad_bias[0, 0] = float("nan")
    nan_path = tmp_path / "nan.safetensors"
    write_ple_sidecar(nan_path, SMALL_TEXT_CONFIG, k=4, head_bias=bad_bias)
    with pytest.raises(ValueError, match="non-finite head_bias"):
        ple.read_and_validate_ple_companions(nan_path, SMALL_TEXT_CONFIG)

    # Tampered companion vector refused.
    bad_vec = tmp_path / "bad_vec.safetensors"
    def tamper(c):
        vals = list(struct.unpack("<4q", c["head_offsets"][2]))
        vals[1] += 1
        c["head_offsets"] = ("I64", [4], struct.pack("<4q", *vals))
    write_ple_sidecar(bad_vec, SMALL_TEXT_CONFIG, k=4, mutate_companions=tamper)
    with pytest.raises(ValueError, match="invalid head_offsets"):
        ple.read_and_validate_ple_companions(bad_vec, SMALL_TEXT_CONFIG)

    # Wrong owner refused.
    bad_owner = tmp_path / "bad_owner.safetensors"
    write_ple_sidecar(bad_owner, SMALL_TEXT_CONFIG, k=4, owner="wrong.owner")
    with pytest.raises(ValueError, match="invalid PLE owner"):
        ple.read_and_validate_ple_companions(bad_owner, SMALL_TEXT_CONFIG)

    # Wrong rate refused (only K in (4, 8)).
    bad_k = tmp_path / "bad_k.safetensors"
    write_ple_sidecar(bad_k, SMALL_TEXT_CONFIG, k=2)
    with pytest.raises(ValueError, match="invalid PLE owner or rate"):
        ple.read_and_validate_ple_companions(bad_k, SMALL_TEXT_CONFIG)


def test_resident_and_streaming_ple_parity_and_capture(tmp_path):
    sidecar = tmp_path / "ngram_embedding.safetensors"
    write_ple_sidecar(sidecar, SMALL_TEXT_CONFIG, k=4)
    layout = ple.read_and_validate_ple_companions(sidecar, SMALL_TEXT_CONFIG)
    ext = fake_ngram_ext()

    resident = ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext)
    resident.load_from_sidecar(sidecar, text_config=SMALL_TEXT_CONFIG, chunk_rows=16)
    assert resident.active_transport == "device" and not resident.supports_prefetch

    # Small eager, large dedup eager, and capture-safe resident paths match bit-for-bit.
    ids_small = torch.tensor([[0, 19, 38, 57], [5, 22, 41, 60]], dtype=torch.long)
    ids_large = ids_small.repeat(12, 1)  # 24 tokens > DEDUP_MIN_TOKENS=16
    out_small = resident(ids_small)
    out_large = resident(ids_large)
    assert torch.equal(out_large[:2], out_small)

    resident._is_capturing_fn = lambda t: True
    out_capture = resident(ids_large)
    resident._is_capturing_fn = None
    assert torch.equal(out_capture, out_large)

    # Streaming via fd_pread, pinned_ram, and rdma match resident bit-for-bit.
    mount = tmp_path / "rdma"
    mount.mkdir()
    raw = sidecar.read_bytes()
    (mount / sidecar.name).write_bytes(raw)
    rdma_ep = tiering.RdmaEndpoint("ram", "rdma://store", GB, mount_root=mount,
                                   expected_file_sha256=hashlib.sha256(raw).hexdigest())

    discrete = tiering.HostTopology(False, 2 * GB, 32 * GB, rdma_store=rdma_ep)
    for source, expected_transport in (("file", "fd_pread"), ("pinned_ram", "pinned_host"), ("rdma", "rdma")):
        decision = tiering.select_ple_placement(discrete, ple_bytes=layout.spec.rows * layout.row_bytes,
                                                mode="streaming", ple_source=source, chunk_rows=3)
        streaming = ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext)
        streaming.bind_streaming_sidecar(sidecar, text_config=SMALL_TEXT_CONFIG, placement=decision, chunk_rows=3)
        assert streaming.supports_prefetch and streaming.active_transport == expected_transport
        assert torch.equal(streaming(ids_large), out_large)

        # Prefetch from CPU tokens with ragged batch lengths and EOS boundary resets.
        tokens = torch.tensor([4, 5, 1, 7, 8, 9, 10], dtype=torch.long)
        qsl = torch.tensor([0, 4, 6, 7], dtype=torch.long)
        ctx = torch.tensor([[2, 3], [1, 6], [8, 9]], dtype=torch.long)
        expected_ids = streaming.ngram_ids_cpu(tokens, qsl, ctx, eos_token=1)
        want = resident(expected_ids).flatten(-2)

        streaming.start_prefetch_from_tokens(tokens, qsl, ctx, eos_token=1)
        assert streaming.last_prefetch_used_cpu_hash is True and streaming.has_pending_prefetch
        got = streaming.finalize_prefetch(total_tokens=tokens.numel())
        assert torch.equal(got, want)

        # Capture under streaming must fail closed.
        streaming._is_capturing_fn = lambda t: True
        with pytest.raises(RuntimeError, match="CUDA graph capture"):
            streaming.start_prefetch(ids_small)
        streaming._is_capturing_fn = None

        streaming.close()
        streaming.close()
        assert streaming.active_transport == "none"
        with pytest.raises(RuntimeError, match="closed"):
            streaming.start_prefetch(ids_small)


def test_rdma_missing_mirror_auto_falls_back_explicit_fails_closed(tmp_path):
    sidecar = tmp_path / "ngram_embedding.safetensors"
    write_ple_sidecar(sidecar, SMALL_TEXT_CONFIG, k=4)
    layout = ple.read_and_validate_ple_companions(sidecar, SMALL_TEXT_CONFIG)
    empty_mount = tmp_path / "empty_rdma"
    empty_mount.mkdir()
    rdma_ep = tiering.RdmaEndpoint("ram", "rdma://store", GB, mount_root=empty_mount)
    uma = tiering.HostTopology(True, 1 * GB, 1 * GB, rdma_store=rdma_ep)

    auto_dec = tiering.select_ple_placement(uma, ple_bytes=layout.spec.rows * layout.row_bytes,
                                            mode="streaming", ple_source="auto")
    assert auto_dec.active_transport == "rdma"
    auto_tbl = ple.PqxPleRingEmbedding(layout, ext=fake_ngram_ext())
    auto_tbl.bind_streaming_sidecar(sidecar, placement=auto_dec)
    assert auto_tbl.active_transport == "fd_pread"
    auto_tbl.close()

    explicit_dec = tiering.select_ple_placement(uma, ple_bytes=layout.spec.rows * layout.row_bytes,
                                                mode="streaming", ple_source="rdma")
    explicit_tbl = ple.PqxPleRingEmbedding(layout, ext=fake_ngram_ext())
    with pytest.raises(RuntimeError, match="no fd_pread fallback"):
        explicit_tbl.bind_streaming_sidecar(sidecar, placement=explicit_dec)


def test_streaming_slab_events_and_gc_cleanup(tmp_path):
    sidecar = tmp_path / "ngram_embedding.safetensors"
    write_ple_sidecar(sidecar, SMALL_TEXT_CONFIG, k=4)
    layout = ple.read_and_validate_ple_companions(sidecar, SMALL_TEXT_CONFIG)
    table = ple.PqxPleRingEmbedding(layout, ext=fake_ngram_ext())

    events_log = []

    class FakeEvent:
        def __init__(self):
            self.id = len(events_log)
            events_log.append(("create", self.id))

        def record(self):
            events_log.append(("record", self.id))

        def synchronize(self):
            events_log.append(("sync", self.id))

    table._event_factory = FakeEvent
    table.bind_streaming_sidecar(sidecar, chunk_rows=2)
    ids = torch.tensor([[0, 19, 38, 57], [1, 20, 39, 58]], dtype=torch.long)  # 8 unique rows -> 4 chunks of 2
    table.start_prefetch(ids)
    table.finalize_prefetch(total_tokens=2)
    # Chunk 0 uses slot 0 (event 0), chunk 1 uses slot 1 (event 1), chunk 2 must sync slot 0 before reuse!
    assert ("record", 0) in events_log and ("sync", 0) in events_log
    assert events_log.index(("record", 0)) < events_log.index(("sync", 0))

    # Release via GC finalizer closes fd without leaking.
    fd = table._fd
    table.start_prefetch(ids)
    del table
    gc.collect()
    with pytest.raises(OSError):
        os.fstat(fd)
