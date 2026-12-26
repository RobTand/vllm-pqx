"""CPU unit tests for Qwen4 PLE sidecar validation, companion layout, resident & streaming decode."""

import gc
import hashlib
import os
import struct
import threading
from types import SimpleNamespace

import pytest
import torch

from _qwen4 import SMALL_TEXT_CONFIG, fake_ngram_ext, write_ple_sidecar
from vllm_pqx import qwen4_ple as ple, tiering, ring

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


def test_resident_and_streaming_ple_parity_and_capture(tmp_path, monkeypatch):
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

    monkeypatch.setattr(tiering, "require_tier", lambda fd, tier, label: None)  # The mirror is on the test's file system.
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


@pytest.mark.parametrize("mirror", (False, True))
def test_ple_reader_collects_its_owner_after_launch(tmp_path, monkeypatch, mirror):
    path = tmp_path / "sidecar"
    write_ple_sidecar(path, SMALL_TEXT_CONFIG, k=4)
    layout = ple.read_and_validate_ple_companions(path, SMALL_TEXT_CONFIG)
    if mirror:
        monkeypatch.setattr(tiering, "require_tier", lambda *args: None)
        endpoint = tiering.RdmaEndpoint("r", "rdma://r", 0, mount_root=str(tmp_path))
        owner = tiering.RdmaRowSource.from_mount(endpoint, path, layout)
    else:
        owner = ple.PqxPleRingEmbedding(layout, ext=SimpleNamespace())
        owner.bind_streaming_sidecar(path, chunk_rows=2)
    fd, read, close = owner._fd, os.preadv, os.close
    collect, closed, sizes = threading.Event(), threading.Event(), []

    def preadv(f, buffers, offset):
        nonlocal owner
        assert threading.current_thread().name.startswith("ple-pread_")
        if not sizes:
            assert collect.wait(30)
            del owner
            gc.collect()
        sizes.append(read(f, buffers, offset))
        return sizes[-1]

    def release(f):
        close(f)
        if f == fd:
            closed.set()

    monkeypatch.setattr(os, "preadv", preadv)
    monkeypatch.setattr(os, "close", release)
    owner.cycle = [owner]
    if mirror:
        for i in range(2):
            owner.start_gather(torch.tensor([i]), torch.empty((1, layout.row_bytes // 2), dtype=torch.int16))
    else:
        owner.start_prefetch(torch.tensor([[0, 19, 38, 57]]))
    collect.set()
    assert closed.wait(30) and sum(sizes) == 2 * layout.row_bytes
    with pytest.raises(OSError):
        os.fstat(fd)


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


def test_uva_pinned_ple_discrete_bind_bounds_dedup_compile_and_teardown(runtime, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from vllm_pqx import ops

    sidecar = tmp_path / "ngram_embedding.safetensors"
    write_ple_sidecar(sidecar, SMALL_TEXT_CONFIG, k=4)
    layout = ple.read_and_validate_ple_companions(sidecar, SMALL_TEXT_CONFIG)
    ext = fake_ngram_ext()

    resident = ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext)
    resident.load_from_sidecar(sidecar, text_config=SMALL_TEXT_CONFIG)

    # 1. Verified discrete topology only: UMA and unknown topologies must fail closed.
    for bad_uma in (True, None):
        bad_topo = tiering.HostTopology(bad_uma, 2 * GB, 32 * GB)
        with pytest.raises(ValueError, match="discrete VRAM"):
            tiering.select_ple_placement(bad_topo, ple_bytes=layout.spec.rows * layout.row_bytes,
                                         mode="streaming", ple_source="pinned_ram")

    # 2. Simulate discrete accelerator UVA pinned-RAM binding on CPU test host.
    dev0 = torch.device("cuda", 0)
    discrete = tiering.HostTopology(False, 2 * GB, 32 * GB)
    decision = tiering.select_ple_placement(discrete, ple_bytes=layout.spec.rows * layout.row_bytes,
                                            mode="streaming", ple_source="pinned_ram")
    assert decision.active_transport == "pinned_host"

    class _FakePinnedTable(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def is_pinned(self, device=None):
            return True

    source = tiering.PinnedRamRowSource.from_sidecar(sidecar, layout, discrete, pin_memory=False)
    source.table = _FakePinnedTable(source.table)

    # Truncated, wrong-dtype, or non-pinned source.table MUST fail closed before UVA bind!
    bad_trunc = tiering.PinnedRamRowSource.from_sidecar(sidecar, layout, discrete, pin_memory=False)
    bad_trunc.table = _FakePinnedTable(bad_trunc.table[:1].contiguous())
    with pytest.raises(ValueError, match="contiguous pinned CPU int16"):
        ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext).bind_streaming_sidecar(
            sidecar, placement=decision, device=dev0, row_source=bad_trunc,
        )
    bad_unpinned = tiering.PinnedRamRowSource.from_sidecar(sidecar, layout, discrete, pin_memory=False)
    with pytest.raises(ValueError, match="contiguous pinned CPU int16"):
        ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext).bind_streaming_sidecar(
            sidecar, placement=decision, device=dev0, row_source=bad_unpinned,
        )

    # Capture-time bind must fail closed before calling native UVA mapper.
    monkeypatch.setattr(ops, "_capturing_device", lambda dev: True)
    cap_tbl = ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext)
    with pytest.raises(ValueError, match="outside graph capture"):
        cap_tbl.bind_streaming_sidecar(sidecar, placement=decision, device=dev0, row_source=source)
    monkeypatch.setattr(ops, "_capturing_device", lambda dev: False)

    # Bind outside capture with freeze=True, zero VRAM rows, zero open fd, zero staging slabs.
    host_cache_clears = []
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: host_cache_clears.append(1), raising=False)

    def _fake_bind(owner, weight, target_device, *, freeze=False, weight_attr=None, topology=None):
        assert topology is discrete
        assert freeze is True and weight_attr == "_uva_table" and weight.dtype == torch.int16
        key, storage = ops._uva_cache_key(weight, torch.device("cpu"))
        bid = f"uva:{next(ops._UVA_BINDING_COUNTER)}"
        entry = ops._UvaCacheEntry(
            key=key,
            view=weight.detach().clone(),
            detached=weight.detach(),
            storage=storage,
            storage_cdata=getattr(storage, "_cdata", None),
            param_ref=ops.weakref.ref(weight),
            owner_ref=ops.weakref.ref(owner),
            weight_attr=weight_attr,
            binding_id=bid,
            frozen=True,
        )
        owner._pqx_uva_weight_cache = entry
        ops._register_uva_binding(entry)
        return entry.view

    orig_register_ops = ops.register_custom_ops
    orig_uva_op = ops.pqx_uva_embedding
    monkeypatch.setattr(ops, "ensure_host_ram_uva_view", _fake_bind)
    monkeypatch.setattr(ops, "register_custom_ops", lambda: None)

    def _cpu_uva_gather(ids, w_uva, binding_id="", weight=None):
        ops._verify_uva_call(binding_id, w_uva, weight)
        flat = ids.reshape(-1).resolve_neg().resolve_conj()
        v, d = w_uva.shape
        out = torch.zeros((flat.numel(), d), dtype=w_uva.dtype)
        in_b = (flat >= 0) & (flat < v)
        if in_b.any():
            out[in_b] = w_uva.index_select(0, flat[in_b].long())
        return out.reshape(*ids.shape, d)

    monkeypatch.setattr(ops, "pqx_uva_embedding", _cpu_uva_gather)

    orig_empty = torch.empty

    def _cpu_empty_for_packed(size, *, dtype=None, device=None, **kwargs):
        if device is not None and torch.device(device).type == "cuda":
            return orig_empty(size, dtype=dtype, device="cpu", **kwargs)
        return orig_empty(size, dtype=dtype, device=device, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_empty_for_packed)

    uva_tbl = ple.PqxPleRingEmbedding(layout, out_dtype=torch.bfloat16, ext=ext)
    # Keep head_bias on CPU during CPU-double test by overriding _bind_companions target device to CPU after bind.
    orig_bind_comp = uva_tbl._bind_companions
    monkeypatch.setattr(uva_tbl, "_bind_companions", lambda pe, dev: orig_bind_comp(pe, torch.device("cpu")))
    uva_tbl.bind_streaming_sidecar(sidecar, placement=decision, device=dev0, row_source=source)
    # Make table own source so close() exercises PinnedRamRowSource.close() + _host_emptyCache().
    uva_tbl._owns_source = True
    uva_tbl._state.owns_source = True

    assert uva_tbl.is_uva_pinned is True
    assert uva_tbl.supports_cuda_graph is True
    assert uva_tbl.supports_prefetch is False
    assert uva_tbl.active_transport == "pinned_host"
    assert uva_tbl._fd is None and uva_tbl._stage_buffers is None
    assert uva_tbl.packed.numel() == 0
    # Resident tensors must NOT include the pinned host table (only head_bias buffer!).
    res_ptrs = {t.untyped_storage().data_ptr() for t in ops.resident_tensors(uva_tbl)}
    assert source.table.untyped_storage().data_ptr() not in res_ptrs

    # 3. Caller-supplied IDs: valid small & large-dedup (with cross-head duplicates) match resident bit-for-bit!
    ids_small = torch.tensor([[0, 19, 38, 57], [3, 21, 40, 59]], dtype=torch.long)
    # Cross-head duplicate IDs (same row index appearing across multiple heads and tokens, > DEDUP_MIN_TOKENS rows):
    ids_large = torch.tensor([[5, 5, 19, 19], [5, 19, 5, 19]] * 40, dtype=torch.long)
    assert torch.equal(uva_tbl(ids_small), resident(ids_small))
    assert torch.equal(uva_tbl(ids_large), resident(ids_large))
    # Empty 0-token batch works cleanly.
    empty_ids = torch.empty((0, layout.spec.num_heads), dtype=torch.long)
    assert uva_tbl.forward_trusted(empty_ids).shape == (0, layout.spec.num_heads, layout.spec.row_dim)

    # 4. Caller-supplied OOB IDs (-1, rows, extreme integers) MUST fail closed!
    for bad_id in (-1, layout.spec.rows, -(1 << 50), 1 << 50):
        bad_ids = ids_small.clone()
        bad_ids[0, 1] = bad_id
        with pytest.raises(ValueError, match="PLE ID out of range"):
            uva_tbl(bad_ids)

    # 5. Graph capture refuses untrusted caller forward(ids), while forward_trusted(ids) succeeds sync-free!
    uva_tbl._is_capturing_fn = lambda t: True
    with pytest.raises(RuntimeError, match="validated internal n-gram ID producer"):
        uva_tbl(ids_small)
    assert torch.equal(uva_tbl.forward_trusted(ids_small), resident(ids_small))
    uva_tbl._is_capturing_fn = None

    # 6. Real torch.compile(fullgraph=True) on forward_trusted emits pqx_uva_embedding + pqx_ple_decode with 0 breaks!
    lib = torch.library.Library("vllm", "FRAGMENT")

    def _cpu_ple_decode(packed, head_bias, k, row_dim, out_dtype):
        return ext.ngram_dequant_wrapper(packed, head_bias, k, row_dim, out_dtype)

    def _ngram_dequant_wrapper(packed, head_bias, k, row_dim, out_dtype):
        return ring._decode(packed, k, None, head_bias, row_dim, False, out_dtype, ext.ngram_dequant,
                            validate_heads=False)

    ext.ngram_dequant_wrapper = _ngram_dequant_wrapper

    def _op(name, fn, mutates_args, fake_impl):
        lib.define(name + torch.library.infer_schema(fn, mutates_args=mutates_args))
        impl = _cpu_uva_gather if name == "pqx_uva_embedding" else (_cpu_ple_decode if name == "pqx_ple_decode" else fn)
        lib.impl(name, impl, "CPU")
        lib._register_fake(name, fake_impl)

    monkeypatch.setattr(ops, "register_custom_ops", orig_register_ops)
    monkeypatch.setattr(ops, "pqx_uva_embedding", orig_uva_op)
    monkeypatch.setattr(ops, "_REGISTERED", False)
    runtime.module("vllm.utils.torch_utils", direct_register_custom_op=_op)
    ops.register_custom_ops()
    saved_ext = uva_tbl.ext
    uva_tbl.ext = None  # Force compiled path through torch.ops.vllm.pqx_ple_decode!
    try:
        graphs = []

        def _backend(gm, inputs):
            graphs.append(gm.graph)
            return gm.forward

        compiled = torch.compile(lambda x: uva_tbl.forward_trusted(x), backend=_backend, fullgraph=True)
        got_c = compiled(ids_small)
        assert torch.equal(got_c, resident(ids_small))
        calls = [str(n.target) for g in graphs for n in g.nodes if n.op == "call_function"]
        assert len(graphs) == 1
        assert sum("pqx_uva_embedding" in c for c in calls) == 1
        assert sum("pqx_ple_decode" in c for c in calls) == 1

        # Untrusted forward() under real torch.compile(fullgraph=True) fails closed!
        compiled_untrusted = torch.compile(lambda x: uva_tbl(x), backend=_backend, fullgraph=True)
        with pytest.raises(Exception, match="validated internal n-gram ID producer"):
            compiled_untrusted(ids_small)
    finally:
        uva_tbl.ext = saved_ext
        torch._dynamo.reset()
        lib._destroy()

    # 7. close() synchronizes UVA device BEFORE invalidating/freeing pinned table and calling _host_emptyCache() at refcount 0!
    import weakref as _weakref

    bid = uva_tbl._uva_binding_id
    assert bid in ops._UVA_BINDING_REGISTRY
    teardown_events = []
    tbl_ref = _weakref.ref(source.table)
    orig_inv = ops.invalidate_host_ram_uva_view
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: teardown_events.append(("sync", d)))

    def _spy_inv(owner, *, allow_frozen=False, sync_device=True):
        assert not sync_device
        teardown_events.append(("invalidate", allow_frozen))
        return orig_inv(owner, allow_frozen=allow_frozen, sync_device=sync_device)

    monkeypatch.setattr(ops, "invalidate_host_ram_uva_view", _spy_inv)
    monkeypatch.setattr(
        torch._C,
        "_host_emptyCache",
        lambda: (host_cache_clears.append(1), teardown_events.append(("host_emptyCache", tbl_ref() is None))),
        raising=False,
    )
    uva_tbl.close()
    assert bid not in ops._UVA_BINDING_REGISTRY
    assert uva_tbl.is_uva_pinned is False and uva_tbl.supports_cuda_graph is False
    assert source.table is None and len(host_cache_clears) == 1
    assert teardown_events == [
        ("sync", dev0),
        ("invalidate", True),
        ("host_emptyCache", True),  # Pinned table refcount hit 0 BEFORE _host_emptyCache()!
    ]
    with pytest.raises(RuntimeError, match="closed"):
        uva_tbl.forward_trusted(ids_small)
    with pytest.raises(RuntimeError, match="closed"):
        uva_tbl(ids_small)

    # 8. GC finalization without explicit close() ALSO syncs device, drops UVA refs to refcount 0, and frees slab!
    gc_events = []

    class _CpuBiasPle(ple.PqxPleRingEmbedding):
        def _bind_companions(self, ple_embedding, dev):
            return super()._bind_companions(ple_embedding, torch.device("cpu"))

    def _make_gc_uva_table():
        src_gc = tiering.PinnedRamRowSource.from_sidecar(sidecar, layout, discrete, pin_memory=False)
        src_gc.table = _FakePinnedTable(src_gc.table)
        t_ref = _weakref.ref(src_gc.table)
        tbl_gc = _CpuBiasPle(layout, out_dtype=torch.bfloat16, ext=ext)
        monkeypatch.setattr(ops, "register_custom_ops", lambda: None)
        tbl_gc.bind_streaming_sidecar(sidecar, placement=decision, device=dev0, row_source=src_gc)
        tbl_gc._owns_source = True
        tbl_gc._state.owns_source = True
        return tbl_gc, tbl_gc._uva_binding_id, t_ref

    gc_tbl, gc_bid, gc_tbl_ref = _make_gc_uva_table()
    assert gc_bid in ops._UVA_BINDING_REGISTRY and gc_tbl_ref() is not None
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d=None: gc_events.append(("sync", d)))
    monkeypatch.setattr(
        torch._C,
        "_host_emptyCache",
        lambda: gc_events.append(("host_emptyCache", gc_tbl_ref() is None)),
        raising=False,
    )
    del gc_tbl
    gc.collect()
    assert gc_bid not in ops._UVA_BINDING_REGISTRY
    assert gc_events == [
        ("sync", dev0),
        ("host_emptyCache", True),  # Pinned table refcount hit 0 BEFORE _host_emptyCache() in GC finalizer!
    ]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_uva_pinned_ple_resolves_cuda_device_and_closes_on_sync_error(monkeypatch, tmp_path):
    import weakref as _weakref
    from vllm_pqx import ops

    sidecar = tmp_path / "ngram_embedding.safetensors"
    write_ple_sidecar(sidecar, SMALL_TEXT_CONFIG, k=4)
    layout = ple.read_and_validate_ple_companions(sidecar, SMALL_TEXT_CONFIG)
    ext = fake_ngram_ext()
    discrete = tiering.HostTopology(False, 2 * GB, 32 * GB)
    decision = tiering.select_ple_placement(discrete, ple_bytes=layout.spec.rows * layout.row_bytes,
                                            mode="streaming", ple_source="pinned_ram")

    class _FakePinnedTable(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def is_pinned(self, device=None):
            return True

    class _FakeCudaView(torch.Tensor):
        @staticmethod
        def __new__(cls, data, dev):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
            obj._fake_dev = dev
            return obj

        @property
        def device(self):
            return self._fake_dev

        @property
        def is_cuda(self):
            return True

    class _CpuBiasPle(ple.PqxPleRingEmbedding):
        def _bind_companions(self, ple_embedding, dev):
            return super()._bind_companions(ple_embedding, torch.device("cpu"))

    resolved_dev = torch.device("cuda", 1)
    orig_empty = torch.empty

    def _cpu_empty_for_packed(size, *, dtype=None, device=None, **kwargs):
        if device is not None and torch.device(device).type == "cuda":
            return orig_empty(size, dtype=dtype, device="cpu", **kwargs)
        return orig_empty(size, dtype=dtype, device=device, **kwargs)

    def _fake_bind_resolved(owner, weight, target_device, *, freeze=False, weight_attr=None, topology=None):
        assert topology is discrete
        key, storage = ops._uva_cache_key(weight, resolved_dev)
        bid_r = f"uva:{next(ops._UVA_BINDING_COUNTER)}"
        view_r = _FakeCudaView(weight.detach().clone(), resolved_dev)
        entry_r = ops._UvaCacheEntry(
            key=key,
            view=view_r,
            detached=weight.detach(),
            storage=storage,
            storage_cdata=getattr(storage, "_cdata", None),
            param_ref=ops.weakref.ref(weight),
            owner_ref=ops.weakref.ref(owner),
            weight_attr=weight_attr,
            binding_id=bid_r,
            frozen=True,
        )
        owner._pqx_uva_weight_cache = entry_r
        ops._register_uva_binding(entry_r)
        return view_r

    monkeypatch.setattr(torch, "empty", _cpu_empty_for_packed)
    monkeypatch.setattr(ops, "register_custom_ops", lambda: None)
    monkeypatch.setattr(ops, "_capturing_device", lambda dev: False)
    monkeypatch.setattr(ops, "ensure_host_ram_uva_view", _fake_bind_resolved)

    src_res = tiering.PinnedRamRowSource.from_sidecar(sidecar, layout, discrete, pin_memory=False)
    src_res.table = _FakePinnedTable(src_res.table)
    res_tbl_ref = _weakref.ref(src_res.table)
    res_tbl = _CpuBiasPle(layout, out_dtype=torch.bfloat16, ext=ext)
    res_tbl.bind_streaming_sidecar(sidecar, placement=decision, device="cuda", row_source=src_res)
    res_tbl._owns_source = True
    res_tbl._state.owns_source = True
    assert res_tbl._state.uva_device == resolved_dev and res_tbl._state.uva_device.index == 1

    res_bid = res_tbl._uva_binding_id
    sync_err_events = []

    def _fail_sync(d=None):
        sync_err_events.append(("sync_fail", d))
        raise RuntimeError("simulated sticky CUDA sync failure")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", _fail_sync)
    with monkeypatch.context() as capture:
        capture.setattr(ops, "_capturing_device", lambda dev: dev == resolved_dev)
        with pytest.raises(RuntimeError, match="outside graph capture"):
            res_tbl.close()
        assert res_bid in ops._UVA_BINDING_REGISTRY and not sync_err_events
    monkeypatch.setattr(
        torch._C,
        "_host_emptyCache",
        lambda: sync_err_events.append(("host_emptyCache", res_tbl_ref() is None)),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="simulated sticky CUDA sync failure"):
        res_tbl.close()
    assert res_bid not in ops._UVA_BINDING_REGISTRY
    assert src_res.table is None and res_tbl._closed is True and res_tbl._state is None
    assert sync_err_events == [
        ("sync_fail", resolved_dev),
        ("host_emptyCache", True),  # Teardown still released pinned slab at refcount 0 despite sync error!
    ]
