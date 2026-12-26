"""Packed Qwen4 PLE table and exact CPU companion layout."""

import inspect
import os
import weakref
from copy import copy
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import accumulate, islice
from pathlib import Path

import torch
from torch import nn

from . import ops, ring
from .tiering import (
    PLE_SOURCE_ENV,
    FdPreadRowSource,
    PinnedRamRowSource,
    RdmaRowSource,
    _defer_reader_gc,
    _discrete,
    file_identity as _file_id,
)
from .spec_ext import PLE_SIDECAR_OWNER, read_header, require

COMPANIONS = ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers")
BUFFERS = ("ngram_heads_offsets", "ngram_heads_vocab_sizes", "layer_multipliers")
BINDING = "qwen4_exp_ple"

_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (exact for all integers < 3.317e24)."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        if a >= n:
            break
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_prime(n: int) -> int:
    """Smallest prime strictly greater than n."""
    if n < 2:
        return 2
    candidate = n + 1 if n % 2 == 0 else n + 2
    while not _is_prime(candidate):
        candidate += 2
    return candidate


def resolve_ple_sidecar_binding(model_dir, sidecar_spec):
    if sidecar_spec.prefix != PLE_SIDECAR_OWNER:
        return None
    from .config import SidecarBinding

    keys = (*sidecar_spec.shard_names, *(f"{sidecar_spec.prefix}.{s}" for s in COMPANIONS))
    return SidecarBinding(sidecar_spec.prefix, frozenset(keys), BINDING)


@dataclass(frozen=True)
class PleVectors:
    head_vocab_sizes: tuple[int, ...]
    head_offsets: tuple[int, ...]
    layer_multipliers: tuple[int, ...]
    logical_rows: int
    padded_rows: int


_DEFAULT_TEXT = {
    "ngram_vocab_size_base": 10_000_000,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "vocab_size": 248320,
    "make_ngram_vocab_size_divisible_by": 512,
    "ple_embed_dim": 2048,
    "split_ngram_parts": 128,
}
_MISSING = object()


def _field(text_config, key):
    if text_config is None:
        return _DEFAULT_TEXT[key]
    value = text_config.get(key, _MISSING) if isinstance(text_config, dict) else getattr(text_config, key, _MISSING)
    require(value is not _MISSING, f"missing PLE text_config field {key}")
    return value


def _read_exact(file, view, label):
    pos, total = 0, len(view)
    while pos < total:
        n = file.readinto(view[pos:])
        require(bool(n) and n > 0, f"short {label}")
        pos += n


def expected_ple_layout(text_config=None, *, seed=None, ple_dense_layer_id=0):
    get = text_config.get if isinstance(text_config, dict) else lambda k, d: getattr(text_config, k, d)
    base, n = _field(text_config, "ngram_vocab_size_base"), _field(text_config, "ngram_size")
    per, vocab = _field(text_config, "heads_per_ngram"), _field(text_config, "vocab_size")
    divisor = _field(text_config, "make_ngram_vocab_size_divisible_by")
    require(all(type(x) is int and x > 0 for x in (base, per, vocab, divisor, n))
            and n >= 2 and ple_dense_layer_id >= 0, "invalid PLE layout")
    heads = (n - 1) * per

    def primes():
        p = base - 1
        while True:
            p = _next_prime(p)
            yield p

    start = heads * ple_dense_layer_id
    sizes = tuple(islice(primes(), start, start + heads))
    offsets = tuple(accumulate(sizes, initial=0))
    bound = max(1, ((1 << 63) - 1) // vocab // 2)
    initial = (get("seed", 1234) if seed is None else seed) + 10007 * ple_dense_layer_id
    mask = (1 << 64) - 1

    def multiplier(i):
        x = (initial + (i + 2) * 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return 2 * ((x ^ (x >> 31)) % bound) + 1

    return PleVectors(sizes, offsets[:-1], tuple(map(multiplier, range(n))),
                      offsets[-1], -(-offsets[-1] // divisor) * divisor)


@dataclass(frozen=True)
class PleSidecarLayout:
    spec: ring.PleSidecarSpec
    adapter: ring.PleRingAdapter
    shard_offsets: tuple[tuple[str, int, int], ...]
    data_base_offset: int
    row_bytes: int
    tensor_keys: frozenset[str]
    head_bias_sha256: str
    file_id: tuple[int, ...]
    text_config: object = field(default=None, compare=False)

    def require_mirror(self, path):
        """Return the identity of a copy whose header, companions and row extent equal this layout."""
        other = read_and_validate_ple_companions(path, self.text_config)
        same = [getattr(other, f) == getattr(self, f) for f in (
            "spec", "shard_offsets", "data_base_offset", "row_bytes", "tensor_keys", "head_bias_sha256",
        )]
        require(all(same), "RDMA mirror differs from the PLE sidecar")
        return other.file_id


def read_and_validate_ple_companions(sidecar_path, text_config=None) -> PleSidecarLayout:
    s, tensors = ring.inspect_ple_sidecar_with_tensors(sidecar_path, require_strict_format=True)
    expected = expected_ple_layout(text_config)
    require(s.prefix == PLE_SIDECAR_OWNER and s.k in (4, 8), "invalid PLE owner or rate")
    require(s.num_heads == len(expected.head_offsets) and s.num_layers == len(expected.layer_multipliers)
            and s.num_heads * s.row_dim == _field(text_config, "ple_embed_dim"), "invalid PLE heads or dimension")
    require(s.rows == expected.padded_rows and len(s.shard_names) == _field(text_config, "split_ngram_parts")
            and s.shard_names[0].endswith(".shard_0.trellis"), "invalid PLE rows or shard count")
    shards, vectors = [], {}
    with Path(sidecar_path).open("rb", buffering=0) as file:
        identity = _file_id(file.fileno())
        _, table, cursor = read_header(file)
        require(table == tensors, "PLE header changed")
        for key, desc in table.items():
            length = desc["n_bytes"]
            if key.endswith(".trellis"):
                require(key == s.shard_names[len(shards)] and (not shards or shards[-1][2] == cursor),
                        "PLE shard sequence or adjacency")
                shards.append((key, cursor, cursor + length))
            else:
                suffix = key.rsplit(".", 1)[1]
                file.seek(cursor)
                data = bytearray(length)
                _read_exact(file, memoryview(data), key)
                if suffix == "head_bias":
                    digest = sha256(data).hexdigest()
                    bias = torch.frombuffer(data, dtype=torch.half).view(s.num_heads, s.row_dim)
                    require(torch.isfinite(bias).all(), "non-finite head_bias")
                else:
                    vector = torch.frombuffer(data, dtype=torch.long)
                    require(tuple(vector.tolist()) == getattr(expected, suffix), f"invalid {suffix}")
                    vectors[suffix] = vector
            cursor += length
    adapter = ring.PleRingAdapter(s, bias, **vectors)
    return PleSidecarLayout(s, adapter, tuple(shards), shards[0][1], 2 * (1 + s.row_dim * s.k // 16),
                            frozenset(tensors), digest, identity, text_config)


class _UvaHolder:
    """Mutable box holding UVA view/table/cache references shared between PqxPleRingEmbedding and _StreamingState.

    Storing UVA references here (instead of directly in PqxPleRingEmbedding.__dict__) lets GC finalization
    drop every reference to the pinned host table BEFORE PinnedRamRowSource.close() invokes _host_emptyCache().
    """

    __slots__ = ("view", "table", "cache")

    def __init__(self):
        self.view = None
        self.table = None
        self.cache = None

    def clear(self):
        self.cache = None
        self.view = None
        self.table = None


class _StreamingState:
    """Standalone cleanup state owned by both the table and its GC finalizer (never holds a ref to self)."""

    __slots__ = ("fd", "source", "owns_source", "stages", "events", "pending_handle",
                 "uva_binding_id", "uva_device", "uva_holder")

    def __init__(self, fd, source, owns_source, stages, *, uva_binding_id: str = "",
                 uva_device=None, uva_holder=None):
        self.fd = fd
        self.source = source
        self.owns_source = owns_source
        self.stages = stages
        self.events = [None, None]
        self.pending_handle = None
        self.uva_binding_id = uva_binding_id
        self.uva_device = uva_device
        self.uva_holder = uva_holder

    def release(self):
        """Sync UVA streams, drop UVA binding/refs, drain pending gather, then close source, sync events and close fd."""
        err = None
        handle, self.pending_handle = self.pending_handle, None
        source, self.source = self.source, None
        fd, self.fd = self.fd, None
        events, self.events = self.events, [None, None]
        uva_binding_id, self.uva_binding_id = self.uva_binding_id, ""
        uva_device, self.uva_device = self.uva_device, None
        uva_holder, self.uva_holder = self.uva_holder, None
        try:
            if uva_device is not None and uva_device.type == "cuda" and torch.cuda.is_available():
                try:
                    torch.cuda.synchronize(uva_device)
                except BaseException as exc:
                    err = exc
            if uva_binding_id:
                ops._unregister_uva_binding(uva_binding_id)
            if uva_holder is not None:
                uva_holder.clear()
            if handle is not None and source is not None:
                try:
                    source.wait_gather(handle)
                except BaseException as exc:
                    if err is None:
                        err = exc
        finally:
            try:
                if source is not None and self.owns_source:
                    try:
                        source.close()
                    except BaseException as exc:
                        if err is None:
                            err = exc
            finally:
                try:
                    for ev in events:
                        if ev is not None:
                            try:
                                ev.synchronize()
                            except BaseException as exc:
                                if err is None:
                                    err = exc
                finally:
                    self.stages = None
                    if fd is not None:
                        try:
                            os.close(fd)
                        except OSError as exc:
                            if err is None:
                                err = exc
        if err is not None:
            raise err


def _release_gc(state: _StreamingState):
    """Finalizer: drain the pending gather, release slabs and close the fd without raising during GC."""
    try:
        if not _defer_reader_gc(state.source, state.release):
            state.release()
    except BaseException:
        pass


def _require_source_identity(source, layout):
    attest = getattr(source, "sidecar_identity", None)
    require(callable(attest), "row_source cannot establish sidecar identity")
    try:
        identity = attest()
    except OSError as exc:
        raise ValueError("row_source sidecar identity unreadable") from exc
    expected = (layout.file_id, layout.data_base_offset, layout.row_bytes, layout.spec.rows)
    require(identity == expected, "row_source sidecar identity mismatch")


class PqxPleRingEmbedding(nn.Module):
    _event_factory = None  # Test hook. CUDA/ROCm tables use torch.cuda.Event.
    _is_capturing_fn = None  # Test hook. Device tables ask torch whether the current stream is capturing.

    def __init__(self, layout, *, out_dtype=torch.bfloat16, device=None, ext=None, tp_size=1):
        super().__init__()
        require(tp_size == 1, "resident PLE requires TP=1")
        require(out_dtype in (torch.bfloat16, torch.float16, torch.float32), "invalid PLE output dtype")
        self.layout, self.spec = layout, layout.spec
        self.out_dtype, self.ext, self._bound, self._closed = out_dtype, ext, False, False
        self._decoder = copy(layout.adapter)
        accepts = "validate_heads" in inspect.signature(self._decoder.decode_rows).parameters
        self._decode_kwargs = {"validate_heads": False} if accepts else {}
        self.register_buffer("packed", torch.empty((0, layout.row_bytes // 2), device=device, dtype=torch.int16))
        self.register_buffer("head_bias", layout.adapter.head_bias.to(self.packed.device))
        self._decoder.head_bias = self.head_bias
        self._fd = self._row_source = self._finalizer = self._pending_prefetch = self._stage_buffers = None
        self._uva_holder = _UvaHolder()
        self._bound_companions = self._trusted_companions = None
        self._uva_binding_id = ""
        self._state, self.last_prefetch_used_cpu_hash = None, None
        self._stage_events, self._stage_slot, self._owns_source, self._fadvise_dontneed = [None, None], 0, False, False

    @property
    def _uva_view(self):
        return self._uva_holder.view

    @_uva_view.setter
    def _uva_view(self, value):
        self._uva_holder.view = value

    @property
    def _uva_table(self):
        return self._uva_holder.table

    @_uva_table.setter
    def _uva_table(self, value):
        self._uva_holder.table = value

    @property
    def _pqx_uva_weight_cache(self):
        return self._uva_holder.cache

    @_pqx_uva_weight_cache.setter
    def _pqx_uva_weight_cache(self, value):
        self._uva_holder.cache = value

    @property
    def active_transport(self):
        if self._row_source is not None:
            return getattr(self._row_source, "active_transport", "external")
        if self._uva_view is not None and not self._closed:
            return "pinned_host"
        return "device" if self._bound and not self._closed else "none"

    @property
    def is_uva_pinned(self):
        return self._uva_view is not None and not self._closed

    @property
    def supports_cuda_graph(self):
        return self._bound and not self._closed and (self._fd is None or self._uva_view is not None)

    def _capturing(self, t):
        if torch.compiler.is_compiling():
            return False
        fn = self._is_capturing_fn
        return bool(fn(t)) if fn is not None else t.is_cuda and torch.cuda.is_current_stream_capturing()

    def _refuse_capture(self):
        if self._capturing(self.head_bias):
            raise RuntimeError("streaming PLE cannot run under CUDA graph capture")

    @property
    def weight(self):
        return self.packed

    @property
    def params_dtype(self):
        return self.out_dtype  # The AMD resident lookup op sizes its output with it.

    @property
    def org_vocab_size(self):
        return self.spec.rows

    @property
    def supports_prefetch(self):
        return self._fd is not None and self._uva_view is None

    is_streaming = supports_prefetch

    @property
    def has_pending_prefetch(self):
        return self._pending_prefetch is not None

    def dequantize(self, embeddings, output_dtype):
        return embeddings.to(output_dtype)

    def _native(self):
        if self.ext is not None:
            return self.ext
        import pqx_ext
        return pqx_ext

    def _gather_ext(self):
        ext = self.ext
        if ext is None:
            try:
                import pqx_ext as ext
            except ImportError:
                return None
        has_start = callable(getattr(ext, "ngram_gather_start_cpu", None))
        has_wait = callable(getattr(ext, "ngram_gather_wait_cpu", None))
        require(has_start == has_wait, "native gather requires both ngram_gather_start_cpu and ngram_gather_wait_cpu")
        return ext if has_start else None

    def _claim(self, sidecar_path, text_config, config, mapped_owner, chunk_rows):
        require(not self._bound, "duplicate PLE load")
        require(type(chunk_rows) is int and chunk_rows > 0, "invalid chunk_rows")
        layout, s = self.layout, self.spec
        if text_config is not None:
            checked = read_and_validate_ple_companions(sidecar_path, text_config)
            require(checked.spec == s and checked.file_id == layout.file_id, "PLE layout changed")
        owner = mapped_owner or s.prefix
        if config is not None:
            require(not getattr(config, "_sidecar_bound", False), "duplicate sidecar ownership")
            binding = getattr(config, "_sidecar_binding", None)
            if binding is not None:
                require(binding.owner == owner and binding.tensor_keys == layout.tensor_keys,
                        "incorrect sidecar ownership")
        return owner

    def _bind_companions(self, ple_embedding, device):
        dev = torch.device(device)
        if ple_embedding is not None:
            for name, suffix in zip(BUFFERS, COMPANIONS[1:]):
                src = getattr(self.layout.adapter, suffix)
                cur = getattr(ple_embedding, name, None)
                if cur is None or cur.is_meta or cur.device != dev or cur.shape != src.shape or cur.dtype != src.dtype:
                    setattr(ple_embedding, name, src.to(device=dev, copy=True))
                else:
                    cur.copy_(src)
            self._bound_companions = tuple(getattr(ple_embedding, name) for name in BUFFERS)
            # Snapshot private cloned frozen copies after validating exact head bounds so in-place mutation of
            # public companion buffers cannot silently redirect trusted UVA gathers out of bounds.
            a = self.layout.adapter
            require(
                bool((a.head_vocab_sizes > 0).all().item())
                and bool((a.head_offsets >= 0).all().item())
                and bool((a.head_offsets <= self.spec.rows).all().item())
                and bool((a.head_vocab_sizes <= (self.spec.rows - a.head_offsets)).all().item()),
                "PLE companion head bounds exceed table rows",
            )
            self._trusted_companions = tuple(
                getattr(a, suffix).to(device=dev, copy=True) for suffix in COMPANIONS[1:]
            )
        src_bias = self.layout.adapter.head_bias
        if (self.head_bias.is_meta or self.head_bias.device != dev
                or self.head_bias.shape != src_bias.shape or self.head_bias.dtype != src_bias.dtype):
            self.head_bias = src_bias.to(device=dev, copy=True)
        else:
            self.head_bias.copy_(src_bias)
        self._decoder.head_bias = self.head_bias  # Bound once; _decode refuses a stale copy.

    def _owned_source(self, sidecar_path, placement, fd, dontneed, target, release_sha256):
        """Rows from the placement's transport. A missing RDMA mount or mirror degrades to the local sidecar, unless
        PQX_PLE_SOURCE named rdma."""
        layout, kind = self.layout, "fd_pread" if placement is None else placement.active_transport
        if kind == "pinned_host":
            return PinnedRamRowSource.from_sidecar(sidecar_path, layout, placement.topology,
                                                   pin_memory=target.type == "cuda")
        if kind == "rdma":
            try:
                return RdmaRowSource.from_mount(placement.topology.rdma_store, sidecar_path, layout,
                                                ext=self._gather_ext(), fadvise_dontneed=dontneed,
                                                expected_file_sha256=release_sha256)
            except OSError as exc:
                if placement.requested_source == "rdma":
                    raise RuntimeError(f"{PLE_SOURCE_ENV}=rdma: RDMA mirror unavailable ({exc}); "
                                       "no fd_pread fallback") from exc
        return FdPreadRowSource(fd, layout.data_base_offset, layout.row_bytes, self.spec.rows,
                                ext=self._gather_ext(), fadvise_dontneed=dontneed)

    def bind_streaming_sidecar(self, sidecar_path, *, text_config=None, device=None, chunk_rows=None, config=None,
                               mapped_owner=None, ple_embedding=None, fadvise_dontneed=False,
                               use_pinned_staging=None, placement=None, row_source=None, release_sha256=None):
        """Bind the sidecar without reading the table. Rows are gathered per step into two reused slabs. release_sha256 is
        the digest of the sidecar in the pinned release: an RDMA mirror must be that file, byte for byte."""
        layout, s = self.layout, self.spec
        if placement is not None:
            if placement.active_transport == "pinned_host" or (
                    row_source is not None and (isinstance(row_source, PinnedRamRowSource)
                                                or getattr(row_source, "active_transport", None) == "pinned_host")):
                _discrete(placement.topology)
            if row_source is not None and placement.requested_source != "auto":
                got_transport = getattr(row_source, "active_transport", None)
                require(got_transport == placement.active_transport,
                        f"{PLE_SOURCE_ENV}={placement.requested_source} requires {placement.active_transport} "
                        f"row_source, not {got_transport!r}")
            max_rows = placement.staging_chunk_rows
            if placement.staging_budget_bytes is not None:
                budget_rows = placement.staging_budget_bytes // (2 * layout.row_bytes)
                require(budget_rows >= 1,
                        f"staging budget {placement.staging_budget_bytes} B < 2 * row_bytes ({2 * layout.row_bytes} B)")
                max_rows = min(max_rows, budget_rows)
            if chunk_rows is None:
                chunk_rows = max_rows
            else:
                require(type(chunk_rows) is int and chunk_rows > 0, "invalid chunk_rows")
                require(chunk_rows <= max_rows, f"chunk_rows {chunk_rows} exceeds placement staging cap {max_rows}")
            fadvise_dontneed = fadvise_dontneed or placement.fadvise_dontneed
            use_pinned_staging = placement.use_pinned_staging if use_pinned_staging is None else use_pinned_staging
        chunk_rows = 32768 if chunk_rows is None else chunk_rows
        owner = self._claim(sidecar_path, text_config, config, mapped_owner, chunk_rows)
        target = torch.device(self.packed.device if device is None else device)
        require(target.type in ("cpu", "cuda"), "invalid streaming device")
        fd = os.open(os.fspath(sidecar_path), os.O_RDONLY | os.O_CLOEXEC)
        owned_source = None
        uva_view = None
        uva_binding_id = ""
        uva_table = None
        stages = None
        try:
            require(_file_id(fd) == layout.file_id, "wrong PLE file")
            if row_source is None:
                owned_source = self._owned_source(sidecar_path, placement, fd, bool(fadvise_dontneed), target, release_sha256)
                source = owned_source
            else:
                source = row_source
            _require_source_identity(source, layout)
            use_uva_pinned = (
                target.type == "cuda"
                and (isinstance(source, PinnedRamRowSource)
                     or getattr(source, "active_transport", None) == "pinned_host")
            )
            if use_uva_pinned:
                topo = placement.topology if placement is not None else getattr(source, "topology", None)
                _discrete(topo)
                require(isinstance(source, PinnedRamRowSource) and isinstance(source.table, torch.Tensor),
                        "UVA pinned PLE requires PinnedRamRowSource with materialized CPU table")
                expected_shape = (s.rows, layout.row_bytes // 2)
                require(
                    not source.table.is_meta
                    and source.table.device.type == "cpu"
                    and source.table.dtype == torch.int16
                    and tuple(source.table.shape) == expected_shape
                    and source.table.is_contiguous()
                    and not source.table.is_neg()
                    and not source.table.is_conj()
                    and source.table.is_pinned(),
                    f"UVA pinned PLE source table must be contiguous pinned CPU int16 of shape {expected_shape}",
                )
                require(not ops._capturing_device(target),
                        "UVA pinned PLE must be bound and canary-verified outside graph capture")
                ops.register_custom_ops()
                uva_table = source.table
                self._uva_table = uva_table
                uva_view = ops.ensure_host_ram_uva_view(self, uva_table, target, freeze=True, weight_attr="_uva_table")
                uva_binding_id = self._pqx_uva_weight_cache.binding_id
            else:
                alloc_rows = min(chunk_rows, s.rows)
                if placement is not None and placement.staging_budget_bytes is not None:
                    require(2 * alloc_rows * layout.row_bytes <= placement.staging_budget_bytes,
                            "staging allocation exceeds budget")
                stages = torch.empty((2, alloc_rows, layout.row_bytes // 2), dtype=torch.int16, device="cpu",
                                     pin_memory=target.type == "cuda" and use_pinned_staging is not False)
            self.packed = torch.empty((0, layout.row_bytes // 2), dtype=torch.int16, device=target)
            self._bind_companions(ple_embedding, target)
            if config is not None:
                config.mark_sidecar_bound(owner, layout.tensor_keys)
        except BaseException:
            try:
                ops.invalidate_host_ram_uva_view(self, allow_frozen=True)
            finally:
                self._uva_table = self._uva_view = None
                self._uva_binding_id = ""
                try:
                    if owned_source is not None:
                        owned_source.close()
                finally:
                    os.close(fd)
            raise
        if use_uva_pinned:
            os.close(fd)
            fd = None
        uva_dev = (uva_view.device if uva_view is not None and uva_view.is_cuda else target) if use_uva_pinned else None
        state = _StreamingState(
            fd, source, row_source is None, stages,
            uva_binding_id=uva_binding_id,
            uva_device=uva_dev,
            uva_holder=self._uva_holder if use_uva_pinned else None,
        )
        self._state = state
        self._fd, self._row_source, self._owns_source = fd, source, row_source is None
        self._uva_view, self._uva_table, self._uva_binding_id = uva_view, uva_table, uva_binding_id
        self._stage_buffers, self._stage_events, self._stage_slot = stages, state.events, 0
        self._fadvise_dontneed, self._bound, self._closed = bool(fadvise_dontneed), True, False
        self._finalizer = weakref.finalize(self, _release_gc, state)
        return self

    def close(self):
        """Sync UVA streams, drain any prefetch, then release UVA binding, row source, slabs and fd. Safe to repeat."""
        state = self._state
        uva_view = self._uva_view
        had_uva = uva_view is not None or self._uva_table is not None
        if state is None and not had_uva:
            return
        finalizer = self._finalizer
        uva_dev = (state.uva_device if state is not None else None) or (
            uva_view.device if uva_view is not None and uva_view.is_cuda else None
        )
        sync_err = None
        try:
            if uva_dev is not None and uva_dev.type == "cuda" and torch.cuda.is_available():
                # Ensure every in-flight UVA read across all streams completes before invalidating/freeing pinned memory.
                torch.cuda.synchronize(uva_dev)
        except BaseException as exc:
            sync_err = exc
        finally:
            if state is not None:
                state.uva_device = None
            if finalizer is not None:
                finalizer.detach()
            # Invalidate and release detached UVA references BEFORE state.release() so PinnedRamRowSource.close()
            # drops the final reference to the pinned table before calling torch._C._host_emptyCache().
            try:
                ops.invalidate_host_ram_uva_view(self, allow_frozen=True)
            finally:
                self._uva_holder.clear()
                del uva_view
                self._uva_binding_id = ""
                self._state = self._finalizer = self._fd = self._row_source = self._pending_prefetch = None
                self._stage_buffers, self._stage_events, self._closed = None, [None, None], True
                if state is not None:
                    state.release()
        if sync_err is not None:
            raise sync_err

    def _require_prefetch(self):
        if self._fd is None:
            raise RuntimeError("streaming PLE is closed; no prefetch" if self._closed
                               else "resident PLE does not support prefetch")

    def _sync_slot(self, slot):
        event, self._stage_events[slot] = self._stage_events[slot], None
        if event is not None:
            event.synchronize()

    def _record_slot(self, slot):
        factory = self._event_factory or (torch.cuda.Event if self.head_bias.is_cuda else None)
        if factory is not None:
            event = factory()
            event.record()
            self._stage_events[slot] = event

    def _launch(self, slot, rows):
        self._sync_slot(slot)
        handle = self._row_source.start_gather(rows, self._stage_buffers[slot, :len(rows)])
        self._state.pending_handle = handle
        return handle

    def _drain_pending(self):
        state = self._state
        if state is None or state.pending_handle is None:
            return
        handle, state.pending_handle = state.pending_handle, None
        self._row_source.wait_gather(handle)

    def start_prefetch(self, ngram_ids=None):
        """Copy computed IDs to CPU (synchronous if CUDA), dedup and launch chunk 0 gather."""
        self._require_prefetch()
        self._refuse_capture()
        self._start_step(*self._unique(ngram_ids.cpu()), tuple(ngram_ids.shape))
        self.last_prefetch_used_cpu_hash = False

    def start_prefetch_from_tokens(self, input_ids, query_start_loc, ngram_context, *, eos_token):
        """Hash CPU tokens, dedup and launch chunk 0 gather. No device tensor is read back."""
        self._require_prefetch()
        self._refuse_capture()
        uids, heads, inverse = self.hash_and_dedup_ragged(input_ids, query_start_loc, ngram_context,
                                                          eos_token=eos_token)
        self._start_step(uids, heads, inverse, (input_ids.numel(), self.spec.num_heads))
        self.last_prefetch_used_cpu_hash = True

    def _start_step(self, uids, heads, inverse, shape):
        if self._pending_prefetch is not None:
            raise RuntimeError("PLE prefetch already in flight")
        require(_file_id(self._fd) == self.layout.file_id, "wrong PLE file")
        _require_source_identity(self._row_source, self.layout)
        slot = self._stage_slot & 1
        if len(uids):
            self._launch(slot, uids[:self._stage_buffers.size(1)])
        self._pending_prefetch = slot, uids, heads, inverse, shape

    def finalize_prefetch(self, total_tokens=None):
        """Wait chunk j, start chunk j + 1 in the other slab, decode chunk j. Return (tokens, heads * row_dim)."""
        self._require_prefetch()
        self._refuse_capture()
        if self._pending_prefetch is None:
            raise RuntimeError("PLE finalize_prefetch requires a prior start_prefetch")
        (slot, uids, heads, inverse, shape), self._pending_prefetch = self._pending_prefetch, None
        try:
            require(total_tokens is None or (type(total_tokens) is int and len(shape) == 2
                                             and total_tokens == shape[0]), "invalid total_tokens")
            n, chunk, device, s = len(uids), self._stage_buffers.size(1), self.head_bias.device, self.spec
            result = torch.empty((n, s.row_dim), dtype=self.out_dtype, device=device)
            for j, start in enumerate(range(0, n, chunk)):
                cur, end = (slot + j) & 1, min(start + chunk, n)
                self._drain_pending()
                if end < n:
                    self._launch(cur ^ 1, uids[end:end + chunk])
                packed = self._stage_buffers[cur, :end - start].to(device, non_blocking=True)
                self._record_slot(cur)
                result[start:end] = self._decode(packed, heads[start:end].to(device))
            self._stage_slot = slot + -(-n // chunk)
        finally:
            self._drain_pending()
        return result.index_select(0, inverse.to(device)).view(*shape[:-1], s.num_heads * s.row_dim)

    def abort_prefetch(self):
        self._pending_prefetch = None
        self._drain_pending()

    def load_from_sidecar(self, sidecar_path, *, text_config=None, device=None, chunk_rows=262144,
                          config=None, mapped_owner=None, ple_embedding=None):
        owner = self._claim(sidecar_path, text_config, config, mapped_owner, chunk_rows)
        layout, s = self.layout, self.spec
        with Path(sidecar_path).open("rb", buffering=0) as file:
            require(_file_id(file.fileno()) == layout.file_id, "wrong PLE file")
            target = torch.empty((s.rows, layout.row_bytes // 2), dtype=torch.int16,
                                 device=self.packed.device if device is None else device)
            require(target.device.type in ("cpu", "cuda"), "invalid resident device")
            stages = ([torch.empty((min(chunk_rows, s.rows), target.size(1)), dtype=torch.int16,
                                   device="cpu", pin_memory=True) for _ in range(2)]
                      if target.is_cuda else None)
            events = [None, None]
            file.seek(layout.data_base_offset)
            try:
                for idx, start in enumerate(range(0, s.rows, chunk_rows)):
                    dest = target[start:start + chunk_rows]
                    if stages is None:
                        buf = dest
                    else:
                        slot = idx & 1
                        if events[slot] is not None:
                            events[slot].synchronize()
                        buf = stages[slot][:len(dest)]
                    _read_exact(file, memoryview(buf.numpy()).cast("B"), "PLE read")
                    if stages is not None:
                        dest.copy_(buf, non_blocking=True)
                        ev = torch.cuda.Event()
                        ev.record()
                        events[idx & 1] = ev
            finally:
                for ev in events:
                    if ev is not None:
                        ev.synchronize()
            require(file.tell() == layout.shard_offsets[-1][2], "PLE read extent")
        if target.is_cuda:
            ops.register_custom_ops()
        self._bind_companions(ple_embedding, target.device)
        if config is not None:
            config.mark_sidecar_bound(owner, layout.tensor_keys)
        self.packed, self._bound = target, True
        return self

    def _decode(self, rows, heads):
        # Heads come from this table (dedup or row order), never from a caller, so the decoder need not re-check them.
        require(self._decoder.head_bias is self.head_bias, "PLE head_bias moved after bind")
        if torch.compiler.is_compiling() and heads is None and self.ext is None:
            return torch.ops.vllm.pqx_ple_decode(rows, self.head_bias, self.spec.k, self.spec.row_dim, self.out_dtype)
        if rows.size(0) == 0:
            return rows.new_empty((0, self.spec.row_dim), dtype=self.out_dtype)
        return self._decoder.decode_rows(rows, heads, ext=self.ext, out_dtype=self.out_dtype, **self._decode_kwargs)

    def _check_ids(self, ids):
        require(ids.ndim > 0 and ids.size(-1) == self.spec.num_heads and ids.dtype in (torch.long, torch.int)
                and (torch.compiler.is_compiling() or not ids.is_neg()),
                "expected integer PLE IDs with one column per head")

    @staticmethod
    def _dedup(ids, h):
        # The same global ID can occur in more than one head in a padded batch.
        pairs = ids.long() * h + torch.arange(h, device=ids.device)
        unique, inverse = torch.unique(pairs.flatten(), return_inverse=True)
        return unique // h, (unique % h).int(), inverse

    def _unique(self, ids):
        self._check_ids(ids)
        require(((ids >= 0) & (ids < self.spec.rows)).all(), "PLE ID out of range")
        return self._dedup(ids, self.spec.num_heads)

    def _gather_uva(self, flat_ids):
        if torch.compiler.is_compiling():
            return torch.ops.vllm.pqx_uva_embedding(flat_ids, self._uva_view, self._uva_binding_id, self._uva_table)
        return ops.pqx_uva_embedding(flat_ids, self._uva_view, self._uva_binding_id, self._uva_table)

    def _forward_uva(self, ngram_ids, *, trusted: bool):
        if self._closed:
            raise RuntimeError("streaming PLE is closed")
        require(self._bound and self._uva_view is not None, "PLE UVA table unavailable")
        require(ngram_ids.device == self.head_bias.device, "PLE table unavailable on this device")
        self._check_ids(ngram_ids)
        compiling = torch.compiler.is_compiling()
        capturing = False if compiling else self._capturing(ngram_ids)
        if not trusted:
            if compiling or capturing:
                raise RuntimeError(
                    "graph-captured or compiled UVA PLE requires validated internal n-gram ID producer"
                )
            require(((ngram_ids >= 0) & (ngram_ids < self.spec.rows)).all(), "PLE ID out of range")
        if compiling or capturing or ngram_ids.numel() <= ring.DEDUP_MIN_TOKENS * self.spec.num_heads:
            rows = self._gather_uva(ngram_ids.reshape(-1))
            return self._decode(rows, None).view(*ngram_ids.shape, self.spec.row_dim)
        # Large eager prefill: deduplicate on GPU so each distinct (row, head) crosses PCIe once.
        rows, heads, inverse = self._dedup(ngram_ids, self.spec.num_heads)
        values = self._decode(self._gather_uva(rows), heads)
        return values.index_select(0, inverse).view(*ngram_ids.shape, self.spec.row_dim)

    def forward_trusted(self, ngram_ids):
        """Sync-free UVA gather/decode ONLY for IDs produced by StreamingNGramMixin._compute_ngram_ids
        after host metadata and companion validation (guaranteed in [0, spec.rows) by construction)."""
        if self._uva_view is not None:
            return self._forward_uva(ngram_ids, trusted=True)
        return self.forward(ngram_ids)

    def forward(self, ngram_ids):
        if self._uva_view is not None:
            return self._forward_uva(ngram_ids, trusted=False)
        if self._fd is not None:
            self.start_prefetch(ngram_ids)
            return self.finalize_prefetch().view(*ngram_ids.shape, self.spec.row_dim)
        if self._closed:
            raise RuntimeError("streaming PLE is closed")
        require(self._bound and ngram_ids.device == self.packed.device, "PLE table unavailable on this device")
        self._check_ids(ngram_ids)
        compiling = torch.compiler.is_compiling()
        capturing = False if compiling else self._capturing(ngram_ids)
        if compiling or capturing or ngram_ids.numel() <= ring.DEDUP_MIN_TOKENS * self.spec.num_heads:
            # Fixed shape: one row per (token, head). heads=None lets the kernel use row % num_heads, so no check
            # reads the device. Under compile/capture the IDs come from the upstream hash, in range by construction.
            if not compiling and not capturing:
                require(((ngram_ids >= 0) & (ngram_ids < self.spec.rows)).all(), "PLE ID out of range")
            rows = self.packed.index_select(0, ngram_ids.reshape(-1).long())
            return self._decode(rows, None).view(*ngram_ids.shape, self.spec.row_dim)
        rows, heads, inverse = self._unique(ngram_ids)  # Large eager prefill: decode each distinct row once.
        values = self._decode(self.packed.index_select(0, rows), heads)
        return values.index_select(0, inverse).view(*ngram_ids.shape, self.spec.row_dim)

    def _hash_cpu(self, ids, seq_len, eos_token):
        """Exact CPU twin of ngram_hash_cpu and upstream compute_ngram_ids: same shifts, wrap and modulo."""
        a, s = self.layout.adapter, self.spec
        per, (batch, width) = s.num_heads // (s.num_layers - 1), ids.shape
        pos = torch.arange(width, device="cpu")
        eos = torch.where(ids == eos_token, pos, -1)
        previous = torch.cat((eos.new_full((batch, 1), -1), torch.cummax(eos, 1).values[:, :-1]), 1)
        in_segment, mixed, blocks = pos - previous - 1, ids * a.layer_multipliers[0], []
        for shift in range(1, s.num_layers):
            src = pos - shift
            old = ids.gather(1, src.clamp_min(0).expand(batch, -1))
            mixed = mixed ^ torch.where((src >= 0) & (in_segment >= shift), old, eos_token) * a.layer_multipliers[shift]
            heads = slice((shift - 1) * per, shift * per)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), a.head_vocab_sizes[heads]) + a.head_offsets[heads])
        return self._dedup(torch.cat(blocks, -1)[:, width - seq_len:], s.num_heads)

    def hash_and_dedup(self, ids, seq_len, *, eos_token):
        a, s = self.layout.adapter, self.spec
        require(type(eos_token) is int and eos_token >= 0, "invalid eos_token")
        require(ids.ndim == 2 and ids.dtype == torch.long and ids.device.type == "cpu"
                and not ids.is_neg() and 0 <= seq_len <= ids.size(1)
                and (ids.numel() == 0 or int(ids.min()) >= 0), "invalid CPU token IDs")
        ext = self.ext
        if ext is None:
            try:
                import pqx_ext as ext
            except ImportError:
                ext = None
        native = getattr(ext, "ngram_hash_cpu", None)
        if native is None:
            return self._hash_cpu(ids, seq_len, eos_token)
        cap = len(ids) * seq_len * s.num_heads
        uids = torch.empty(cap, dtype=torch.long, device="cpu")
        inverse = torch.empty_like(uids)
        heads = torch.empty_like(uids, dtype=torch.int)
        count = native(ids.contiguous(), seq_len, a.layer_multipliers, a.head_offsets, a.head_vocab_sizes,
                       s.num_heads // (s.num_layers - 1), eos_token, uids, inverse, heads)
        require(0 <= count <= cap and ((inverse >= 0) & (inverse < count)).all(), "invalid hash result")
        return uids[:count], heads[:count], inverse

    def hash_and_dedup_ragged(self, input_ids, query_start_loc, ngram_context, *, eos_token):
        """Hash a CPU batch of requests. One hash call per distinct request length, then one global dedup."""
        require(type(eos_token) is int and eos_token >= 0, "invalid eos_token")
        require(all(isinstance(t, torch.Tensor) and t.device.type == "cpu" and not t.is_neg()
                    and t.dtype in (torch.int32, torch.int64) for t in (input_ids, query_start_loc, ngram_context)),
                "CPU token hashing requires CPU integer input_ids, query_start_loc and ngram_context")
        require(input_ids.ndim == 1, "input_ids must be 1D")
        require(query_start_loc.ndim == 1 and query_start_loc.numel() >= 1, "invalid query_start_loc")
        require(ngram_context.ndim == 2 and ngram_context.size(1) == self.spec.num_layers - 1,
                "invalid ngram_context shape")
        tokens, starts, h = input_ids.long(), query_start_loc.tolist(), self.spec.num_heads
        lengths = [b - a for a, b in zip(starts, starts[1:])]
        require(starts[0] == 0 and starts[-1] == len(tokens) and min(lengths, default=0) >= 0
                and len(ngram_context) >= len(lengths), "invalid query_start_loc")
        require(len(tokens) == 0 or int(tokens.min()) >= 0, "invalid negative token IDs")
        active_ctx = ngram_context[:len(lengths)]
        require(active_ctx.numel() == 0 or int(active_ctx.min()) >= 0, "invalid negative ngram_context")
        groups = {}
        for r, n in enumerate(lengths):
            if n:
                groups.setdefault(n, []).append(r)
        if not groups:
            return (torch.empty(0, dtype=torch.long, device="cpu"), torch.empty(0, dtype=torch.int, device="cpu"),
                    torch.empty(0, dtype=torch.long, device="cpu"))
        context, parts = ngram_context.long(), []
        for n, reqs in groups.items():
            rows = torch.stack([torch.cat((context[r], tokens[starts[r]:starts[r] + n])) for r in reqs])
            where = torch.cat([torch.arange(starts[r], starts[r] + n, device="cpu") for r in reqs])
            parts.append((where, *self.hash_and_dedup(rows, n, eos_token=eos_token)))
        if len(parts) == 1:
            return parts[0][1:]  # One length covers every token in order.
        uids, slot = torch.unique(torch.cat([p[1] for p in parts]), return_inverse=True)
        heads = torch.empty(len(uids), dtype=torch.int, device="cpu")
        inverse, first = torch.empty((len(tokens), h), dtype=torch.long, device="cpu"), 0
        for where, local, local_heads, local_inverse in parts:
            mapped = slot[first:first + len(local)]
            heads[mapped] = local_heads
            inverse[where] = mapped[local_inverse].view(-1, h)
            first += len(local)
        return uids, heads, inverse.reshape(-1)

    def ngram_ids_cpu(self, input_ids, query_start_loc, ngram_context, *, eos_token):
        """Per-token row IDs (tokens, heads) for CPU tokens: the hash of hash_and_dedup_ragged, expanded back."""
        uids, _, inverse = self.hash_and_dedup_ragged(input_ids, query_start_loc, ngram_context, eos_token=eos_token)
        return uids.index_select(0, inverse).view(input_ids.numel(), self.spec.num_heads)

    def _gather(self, fd, uids, heads, inverse, shape, chunk_rows):
        require(type(chunk_rows) is int and chunk_rows > 0, "invalid chunk_rows")
        with os.fdopen(os.dup(fd), "rb", buffering=0) as file:
            return self._gather_rows(file.fileno(), uids, heads, inverse, shape, chunk_rows)

    def _gather_rows(self, fd, uids, heads, inverse, shape, chunk_rows):
        require(_file_id(fd) == self.layout.file_id, "wrong PLE file")
        require(((uids >= 0) & (uids < self.spec.rows)).all(), "PLE ID out of range")
        if self._fd is not None:  # A streaming table reads through its own slabs, events and row source.
            self._start_step(uids, heads, inverse, tuple(shape))
            return self.finalize_prefetch().view(*shape, self.spec.row_dim)
        ext, device = self._native(), self.head_bias.device
        n = len(uids)
        result = torch.empty((n, self.spec.row_dim), dtype=self.out_dtype, device=device)
        args = (fd, self.layout.data_base_offset, self.layout.row_bytes)
        buffers = torch.empty((1 if n <= chunk_rows else 2, min(n, chunk_rows), args[2] // 2),
                              dtype=torch.int16, device="cpu", pin_memory=device.type == "cuda")
        handle = None
        try:
            for j, start in enumerate(range(0, n, chunk_rows)):
                end = start + chunk_rows
                rows = uids[start:end]
                buf = buffers[j % len(buffers), :len(rows)]
                if j == 0:
                    ext.ngram_gather_cpu(*args, rows, 0, buf)
                else:
                    ready, handle = handle, None
                    ext.ngram_gather_wait_cpu(ready)
                if end < n:
                    upcoming = uids[end:end + chunk_rows]
                    handle = ext.ngram_gather_start_cpu(*args, upcoming, 0, self.spec.rows,
                                                        buffers[(j + 1) % 2, :len(upcoming)])
                result[start:end] = self._decode(buf.to(device), heads[start:end].to(device))
        finally:
            if handle is not None:
                ext.ngram_gather_wait_cpu(handle)
        return result.index_select(0, inverse.to(device)).view(*shape, self.spec.row_dim)

    def gather_and_decode_from_fd(self, fd, ngram_ids, *, chunk_rows=262144):
        return self._gather(fd, *self._unique(ngram_ids.cpu()), ngram_ids.shape, chunk_rows)

    def load_via_ngram_gather(self, fd, ids, seq_len, *, eos_token, chunk_rows=262144):
        packed = self.hash_and_dedup(ids, seq_len, eos_token=eos_token)
        return self._gather(fd, *packed, (len(ids), seq_len, self.spec.num_heads), chunk_rows)
