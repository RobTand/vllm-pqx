"""Host topology, capability-ordered PLE tiers and narrow row sources. Top-level imports are stdlib only."""

import errno
import hashlib
import math
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

PLE_MODE_ENV = "PQX_PLE_MODE"
MODES = ("auto", "resident", "streaming")
EMBED_MODE_ENV = "PQX_EMBED_MODE"
EMBED_MODES = ("auto", "resident", "host_ram")
PLE_SOURCE_ENV = "PQX_PLE_SOURCE"
PLE_SOURCES = ("auto", "file", "pinned_ram", "rdma", "device")
STREAMING_SOURCES = {"file": "fd_pread", "pinned_ram": "pinned_host", "rdma": "rdma"}  # Source -> transport.
ALLOW_CUDAGRAPH_ENV = "PQX_ALLOW_CUDAGRAPH"
RDMA_ROOT_ENV = "PQX_RDMA_ROOT"
RDMA_SHA256_ENV = "PQX_RDMA_SHA256"
DEFAULT_LADDER = ("pinned_host", "rdma", "nvme", "nfs")
_HEX = frozenset("0123456789abcdefABCDEF")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def parse_rdma_sha256(raw) -> str | None:
    if raw is None:
        return None
    _check(isinstance(raw, str) and len(raw) == 64 and all(c in _HEX for c in raw),
           f"{RDMA_SHA256_ENV} must be a 64-character hex digest, not {raw!r}")
    return raw.lower()


def _choice(env, choices, raw):
    if raw is None:
        return choices[0]
    _check(raw in choices, f"{env} must be one of {choices}, not {raw!r}")
    return raw


def parse_ple_mode(raw) -> Literal["auto", "resident", "streaming"]:
    return _choice(PLE_MODE_ENV, MODES, raw)


def parse_ple_source(raw) -> Literal["auto", "file", "pinned_ram", "rdma", "device"]:
    return _choice(PLE_SOURCE_ENV, PLE_SOURCES, raw)


def check_ple_source(mode, source):
    """Refuse a PLE source that cannot serve the PLE mode. select_ple_placement resolves auto mode first."""
    _check(mode != "resident" or source in ("auto", "device"),
           f"{PLE_SOURCE_ENV}={source} needs streaming PLE, not resident")
    _check(mode != "streaming" or source != "device",
           f"{PLE_SOURCE_ENV}=device needs resident PLE, not streaming")


def parse_embed_mode(raw) -> Literal["auto", "resident", "host_ram"]:
    return _choice(EMBED_MODE_ENV, EMBED_MODES, raw)


def parse_allow_cudagraph(raw) -> bool:
    """Unset or '1' allows CUDA/HIP graphs for an all-resident model; '0' forbids them."""
    return _choice(ALLOW_CUDAGRAPH_ENV, ("1", "0"), raw) == "1"


def _bytes(value):
    return type(value) is int and value >= 0


@dataclass(frozen=True)
class TierMetrics:
    tier_id: str
    gather_16_p50_us: float
    gather_16_p99_us: float
    gather_32k_mbps: float

    def __post_init__(self):
        lat = (self.gather_16_p50_us, self.gather_16_p99_us)
        _check(bool(self.tier_id) and all(math.isfinite(x) and x >= 0 for x in lat)
               and math.isfinite(self.gather_32k_mbps) and self.gather_32k_mbps > 0, "invalid tier metrics")


@dataclass(frozen=True)
class RdmaEndpoint:
    name: str
    uri: str
    ramdisk_free_bytes: int
    reachable: bool = True
    bandwidth_gbps: float = 100.0
    rtt_us: float = 3.0
    mount_root: Path | None = None  # RAMdisk mirror mount; detect_host_topology fills it from PQX_RDMA_ROOT.
    expected_file_sha256: str | None = None

    def __post_init__(self):
        _check(bool(self.name) and bool(self.uri) and _bytes(self.ramdisk_free_bytes)
               and self.bandwidth_gbps > 0 and self.rtt_us > 0, "invalid RDMA endpoint")
        if self.expected_file_sha256 is not None:
            _check(isinstance(self.expected_file_sha256, str) and len(self.expected_file_sha256) == 64
                   and all(c in "0123456789abcdef" for c in self.expected_file_sha256),
                   "invalid RDMA expected_file_sha256")


@dataclass(frozen=True)
class HostTopology:
    """is_uma: True for one shared pool, False for discrete VRAM, None when the backend cannot say."""

    is_uma: bool | None
    device_free_bytes: int
    host_free_bytes: int
    rdma_store: RdmaEndpoint | None = None
    nvme_roots: tuple[Path, ...] = ()
    nfs_roots: tuple[Path, ...] = ()
    tier_metrics: tuple[TierMetrics, ...] = ()
    device_total_bytes: int | None = None

    def __post_init__(self):
        _check(any(self.is_uma is v for v in (True, False, None))
               and _bytes(self.device_free_bytes) and _bytes(self.host_free_bytes)
               and (self.device_total_bytes is None or _bytes(self.device_total_bytes)), "invalid host topology")


@dataclass(frozen=True)
class PlePlacementDecision:
    mode: str
    backing_tier: str
    tier_ladder: tuple[str, ...]
    use_pinned_host_cache: bool
    pinned_host_cache_bytes: int
    use_pinned_staging: bool
    staging_chunk_rows: int
    fadvise_dontneed: bool
    reason: str
    active_transport: str = "fd_pread"
    staging_budget_bytes: int | None = None
    topology: HostTopology | None = None
    requested_source: str = "auto"  # An explicit source never degrades to another transport.


def file_identity(fd) -> tuple[int, int, int, int]:
    st = os.fstat(fd)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _mem_available(path):
    try:
        for line in Path(path).read_text().splitlines():
            key, _, value = line.partition(":")
            if key == "MemAvailable":
                return int(value.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def probe_configured_rdma(*, root_env=RDMA_ROOT_ENV, sha256_env=RDMA_SHA256_ENV) -> RdmaEndpoint | None:
    """Bounded stat-only probe for a serving-configured RDMA mount root (no directory walks)."""
    digest = parse_rdma_sha256(os.environ.get(sha256_env))
    raw_root = os.environ.get(root_env)
    if not raw_root:
        return None
    root = Path(raw_root)
    try:
        if not root.is_dir():
            return None
        st = os.statvfs(root)
        free = int(st.f_bavail * st.f_frsize)
    except OSError:
        return None
    return RdmaEndpoint("configured_rdma", "rdma://configured", free, reachable=True,
                        mount_root=root, expected_file_sha256=digest)


def detect_host_topology(*, device=None, probe_rdma=None, nvme_roots=(), nfs_roots=(), tier_metrics=(),
                         meminfo_path="/proc/meminfo", cuda_props_fn=None, cuda_mem_fn=None,
                         is_mps_fn=None) -> HostTopology:
    """Read UMA status from the backend's own attribute. Never infer it from names or memory ratios."""
    import torch

    if device is None:
        if torch.cuda.is_available():
            device = f"cuda:{torch.cuda.current_device()}"
        elif (is_mps_fn or torch.backends.mps.is_available)():
            device = "mps"
        else:
            device = "cpu"
    kind = str(device).split(":")[0]
    is_uma, free, total = None, 0, None
    if kind == "cuda":  # ROCm builds report through torch.cuda too.
        flag = getattr((cuda_props_fn or torch.cuda.get_device_properties)(device), "is_integrated", None)
        is_uma = None if flag is None else bool(flag)
        free, total = map(int, (cuda_mem_fn or torch.cuda.mem_get_info)(device))
    elif kind == "mps":
        is_uma = True
        try:
            total = int(torch.mps.recommended_max_memory())
            free = max(0, total - int(torch.mps.driver_allocated_memory()))
        except (AttributeError, RuntimeError):
            total = None
    env_sha = parse_rdma_sha256(os.environ.get(RDMA_SHA256_ENV))
    root = os.environ.get(RDMA_ROOT_ENV)
    rdma = None
    if probe_rdma is not None:
        try:
            rdma = probe_rdma()
        except Exception:  # A missing transport never blocks startup.
            rdma = None
        if rdma is not None:
            updates = {}
            if rdma.mount_root is None and root:
                updates["mount_root"] = Path(root)
            if rdma.expected_file_sha256 is None and env_sha is not None:
                updates["expected_file_sha256"] = env_sha
            if updates:
                rdma = replace(rdma, **updates)
    elif root:
        rdma = probe_configured_rdma()
    host_free = _mem_available(meminfo_path)
    if kind == "cuda" and is_uma is True and host_free > free:
        # On Linux UMA (e.g. GB10 / Strix Halo), cudaMemGetInfo reports MemFree excluding reclaimable page cache;
        # MemAvailable reflects the actual shared pool reclaimable by allocations, clamped to device total.
        free = min(host_free, total) if total is not None and total > 0 else host_free
    return HostTopology(is_uma, free, host_free, rdma, tuple(map(Path, nvme_roots)),
                        tuple(map(Path, nfs_roots)), tuple(tier_metrics), total)


def rank_backing_tiers(topology: HostTopology, *, safety_margin_bytes: int = 0) -> tuple[str, ...]:
    _check(_bytes(safety_margin_bytes), "invalid safety_margin_bytes")
    reachable = {
        "pinned_host": topology.is_uma is False and topology.host_free_bytes > safety_margin_bytes,
        "rdma": topology.rdma_store is not None and topology.rdma_store.reachable,
        "nvme": bool(topology.nvme_roots),
        "nfs": True,  # The sidecar path itself, read with pread, is the unmeasured fallback tier.
    }
    measured = sorted((m for m in topology.tier_metrics if reachable.get(m.tier_id.split(":")[0], False)),
                      key=lambda m: (m.gather_16_p99_us, m.gather_16_p50_us, -m.gather_32k_mbps, m.tier_id))
    families = {m.tier_id.split(":")[0] for m in measured}
    rest = (t for t in DEFAULT_LADDER if reachable[t] and t not in families)
    return (*(m.tier_id for m in measured), *rest)


def _pinned_alloc_bytes(nbytes: int) -> int:
    """PyTorch's CachingHostAllocator rounds pin_memory=True slabs up to the next power of two (min 4 KiB):
    e.g. 9.84 GiB -> 16 GiB, 19.37 GiB -> 32 GiB."""
    if nbytes <= 0:
        return 0
    return max(4096, 1 << (nbytes - 1).bit_length())


def select_ple_placement(topology: HostTopology, *, ple_bytes: int, body_bytes: int = 0, kv_bytes: int | None = None,
                         safety_margin_bytes: int = 1 << 30, mode: str | None = None, chunk_rows: int = 32768,
                         uma_bounce_budget_bytes: int = 16 << 20, row_bytes: int = 66,
                         tight_uma_ratio: float = 0.15, ple_source: str | None = None) -> PlePlacementDecision:
    """ple_source "auto" (the default, from PQX_PLE_SOURCE) keeps the capability ladder. An explicit file, pinned_ram
    or rdma source streams through exactly that transport or fails closed; device requires resident PLE."""
    mode = parse_ple_mode(os.environ.get(PLE_MODE_ENV, "auto") if mode is None else mode)
    source = parse_ple_source(os.environ.get(PLE_SOURCE_ENV) if ple_source is None else ple_source)
    _check(type(ple_bytes) is int and ple_bytes > 0 and all(map(_bytes, (body_bytes, safety_margin_bytes)))
           and (kv_bytes is None or _bytes(kv_bytes))
           and all(type(x) is int and x > 0 for x in (chunk_rows, uma_bounce_budget_bytes, row_bytes))
           and 0 <= tight_uma_ratio <= 1, "invalid PLE placement inputs")
    reserved_kv = 0 if kv_bytes is None else kv_bytes
    headroom = topology.device_free_bytes - body_bytes - reserved_kv - safety_margin_bytes
    ladder = rank_backing_tiers(topology, safety_margin_bytes=safety_margin_bytes)
    if mode == "auto" and source in STREAMING_SOURCES:
        mode, reason = "streaming", f"auto: {PLE_SOURCE_ENV}={source} streams"
    elif mode == "auto":
        if topology.is_uma is None:
            mode, reason = "streaming", "auto: backend did not report UMA status; conservative streaming"
        elif kv_bytes is None:
            mode, reason = "streaming", "auto: required KV capacity unknown; conservative streaming"
        elif headroom >= ple_bytes:
            mode, reason = "resident", f"auto: device headroom {headroom} >= PLE {ple_bytes}"
        else:
            mode, reason = "streaming", f"auto: device headroom {headroom} < PLE {ple_bytes}"
    else:
        reason = f"{PLE_MODE_ENV}={mode}"
    check_ple_source(mode, source)
    if source != "auto":
        reason += f"; {PLE_SOURCE_ENV}={source}"
    if mode == "resident":
        return PlePlacementDecision("resident", "device", ladder, False, 0, False, chunk_rows, False, reason,
                                    active_transport="device", staging_budget_bytes=None, topology=topology,
                                    requested_source=source)
    rdma = topology.rdma_store
    rdma_ready = rdma is not None and rdma.reachable and rdma.mount_root is not None
    _check(source != "rdma" or rdma_ready, f"{PLE_SOURCE_ENV}=rdma needs a reachable RDMA store with a mount_root")
    pinned_alloc_bytes = _pinned_alloc_bytes(ple_bytes)
    if source == "pinned_ram":
        _discrete(topology)
        _check(topology.host_free_bytes - safety_margin_bytes >= pinned_alloc_bytes,
               f"{PLE_SOURCE_ENV}=pinned_ram: host RAM {topology.host_free_bytes} B less the {safety_margin_bytes} B "
               f"margin cannot hold the {ple_bytes} B PLE table "
               f"(pinned allocator requires {pinned_alloc_bytes} B power-of-2 slab)")

    def tier(transport):
        families = {"fd_pread": ("nvme", "nfs"), "pinned_host": ("pinned_host",), "rdma": ("rdma",)}[transport]
        return next((t for t in ladder if t.partition(":")[0] in families), families[-1])

    def pick_transport(can_pin_whole: bool) -> str:
        if source != "auto":
            return STREAMING_SOURCES[source]
        for tier_id in ladder:
            family = tier_id.partition(":")[0]
            if family == "pinned_host" and can_pin_whole:
                return "pinned_host"
            if family == "rdma" and rdma_ready:
                return "rdma"
            if family in ("nvme", "nfs"):
                return "fd_pread"
        return "fd_pread"

    if topology.is_uma is not False:
        # One physical pool: a host copy frees nothing. Enforce the hard bounce budget and disable host cache.
        max_rows = uma_bounce_budget_bytes // (2 * row_bytes)
        _check(max_rows >= 1,
               f"UMA staging budget {uma_bounce_budget_bytes} B is smaller than 2 * row_bytes ({2 * row_bytes} B)")
        rows = min(chunk_rows, max_rows)
        total = topology.device_total_bytes
        tight = headroom < 0 or (total is not None and total > 0 and headroom < tight_uma_ratio * total)
        transport = pick_transport(False)
        return PlePlacementDecision("streaming", tier(transport), ladder, False, 0, False, rows, tight, reason,
                                    active_transport=transport, staging_budget_bytes=uma_bounce_budget_bytes,
                                    topology=topology, requested_source=source)
    host_avail = max(0, topology.host_free_bytes - safety_margin_bytes)
    can_pin_whole = source not in ("file", "rdma") and host_avail >= pinned_alloc_bytes
    cache = host_avail > 0 and source not in ("file", "rdma")
    size = min(ple_bytes, host_avail) if cache else 0
    transport = pick_transport(can_pin_whole)
    if source == "auto" and cache and not can_pin_whole and transport != "pinned_host":
        reason += (f"; pinned_host skipped (needs {pinned_alloc_bytes} B power-of-2 slab "
                   f"for {ple_bytes} B PLE, host headroom {host_avail} B)")
    return PlePlacementDecision("streaming", tier(transport), ladder, cache, size, source != "file", chunk_rows, False,
                                reason, active_transport=transport, staging_budget_bytes=None, topology=topology,
                                requested_source=source)


@dataclass(frozen=True)
class EmbedPlacementDecision:
    mode: str
    backing_tier: str
    use_pinned_host: bool
    weight_bytes: int
    reason: str


def select_embed_placement(topology: HostTopology, *, embed_bytes: int, body_bytes: int = 0, kv_bytes: int | None = None,
                           safety_margin_bytes: int = 1 << 30, mode: str | None = None,
                           is_ring_embedding: bool = False, already_resident: bool = False) -> EmbedPlacementDecision:
    """Offload a raw embed_tokens table to host RAM only on discrete VRAM. A UMA host copy frees nothing."""
    mode = parse_embed_mode(os.environ.get(EMBED_MODE_ENV) if mode is None else mode)
    _check(all(map(_bytes, (embed_bytes, body_bytes, safety_margin_bytes))) and (kv_bytes is None or _bytes(kv_bytes))
           and type(already_resident) is bool, "invalid embed placement inputs")

    def decide(chosen, reason):
        host = chosen == "host_ram"
        return EmbedPlacementDecision(chosen, "pinned_host" if host else "device", host, embed_bytes, reason)

    if topology.is_uma is not False:
        _check(mode != "host_ram",
               "host_ram embed_tokens offload requires discrete VRAM; unified or unknown memory refused")
        return decide("resident", "unified or unknown memory: a host copy frees nothing")
    if is_ring_embedding:
        _check(mode != "host_ram", "ring token embeddings stay resident; host_ram refused")
        return decide("resident", "ring token embedding stays resident")
    if mode != "auto":
        return decide(mode, f"{EMBED_MODE_ENV}={mode}")
    headroom = topology.device_free_bytes - body_bytes - (kv_bytes or 0) - safety_margin_bytes
    required = 0 if already_resident else embed_bytes
    if kv_bytes is not None and headroom >= required:
        return decide("resident", f"auto: device headroom {headroom} >= required {required}")
    if topology.host_free_bytes > safety_margin_bytes + embed_bytes:
        return decide("host_ram", f"auto: device headroom {headroom} < required {required} or KV unknown")
    return decide("resident", "auto: host RAM cannot hold embed_tokens")


class RowSource(Protocol):
    def start_gather(self, row_ids, dst_buf) -> object: ...

    def wait_gather(self, handle) -> None: ...

    def close(self) -> None: ...


class ResidentRowSource:
    """Rows already in memory: a synchronous index_select."""

    active_transport = "device"

    def __init__(self, table):
        self.table = table

    def start_gather(self, row_ids, dst_buf):
        import torch

        torch.index_select(self.table, 0, row_ids.to(self.table.device), out=dst_buf)

    def wait_gather(self, handle):
        pass

    def close(self):
        pass


def _check_disjoint(a, b, message):
    if a.numel() and b.numel():
        a0, b0 = a.data_ptr(), b.data_ptr()
        a1, b1 = a0 + a.numel() * a.element_size(), b0 + b.numel() * b.element_size()
        _check(a1 <= b0 or b1 <= a0, message)


def _check_gather(row_ids, dst_buf, cols, rows):
    import torch

    _check(row_ids.dtype == torch.long and row_ids.ndim == 1 and row_ids.device.type == "cpu"
           and row_ids.is_contiguous() and not row_ids.is_neg()
           and dst_buf.dtype == torch.int16 and dst_buf.is_contiguous() and dst_buf.device.type == "cpu"
           and not dst_buf.is_neg() and tuple(dst_buf.shape) == (len(row_ids), cols), "invalid PLE gather buffers")
    _check_disjoint(row_ids, dst_buf, "PLE gather row_ids and dst_buf storage must not overlap")
    _check(not len(row_ids) or (0 <= int(row_ids.min()) and int(row_ids.max()) < rows), "PLE ID out of range")


def _discrete(topology):
    _check(getattr(topology, "is_uma", None) is False,
           "pinned host rows need discrete VRAM; unified or unknown memory refused")


class PinnedRamRowSource(ResidentRowSource):
    """Discrete Tier 1: the whole packed table in host RAM. Refused where host and device share one pool."""

    active_transport = "pinned_host"

    def __init__(self, table, topology: HostTopology):
        _discrete(topology)
        super().__init__(table)
        self.topology = topology
        self._identity = None

    def close(self):
        table, self.table = self.table, None
        if table is not None:
            was_pinned = table.device.type == "cpu" and table.is_pinned()
            del table
            if was_pinned:
                import torch

                host_empty = getattr(torch._C, "_host_emptyCache", None)
                if callable(host_empty):
                    host_empty()

    @classmethod
    def from_sidecar(cls, sidecar_path, layout, topology, *, pin_memory=None, chunk_rows=262144):
        """Read the table once in bounded full reads, close the fd and keep the verified sidecar identity."""
        _discrete(topology)
        import torch

        s, width = layout.spec, layout.row_bytes
        _check(type(chunk_rows) is int and chunk_rows > 0, "invalid chunk_rows")
        total, step = s.rows * width, chunk_rows * width
        fd = os.open(os.fspath(sidecar_path), os.O_RDONLY | os.O_CLOEXEC)
        try:
            _check(file_identity(fd) == layout.file_id, "wrong PLE file")
            _check(layout.data_base_offset + total <= layout.file_id[2], "PLE row source extent exceeds file size")
            pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
            table = torch.empty((s.rows, width // 2), dtype=torch.int16, device="cpu", pin_memory=pin)
            view, pos = memoryview(table.numpy()).cast("B"), 0
            while pos < total:
                n = os.preadv(fd, [view[pos:min(pos + step, total)]], layout.data_base_offset + pos)
                _check(n > 0, "short PLE read")
                pos += n
            _check(pos == total, "PLE read extent")
        finally:
            os.close(fd)
        source = cls(table, topology)
        source._identity = (layout.file_id, layout.data_base_offset, width, s.rows)
        return source

    def sidecar_identity(self):
        return self._identity  # None for a caller-built table: the bind refuses it.

    def start_gather(self, row_ids, dst_buf):
        import torch

        _check_gather(row_ids, dst_buf, self.table.size(1), len(self.table))
        _check(self.table.device.type == "cpu" and self.table.is_contiguous() and not self.table.is_neg(),
               "invalid pinned table")
        _check_disjoint(self.table, dst_buf, "PLE pinned table and dst_buf storage must not overlap")
        torch.index_select(self.table, 0, row_ids, out=dst_buf)


def _sha256_fd(fd, size, step=1 << 20):
    digest, pos = hashlib.sha256(), 0
    while pos < size:
        block = os.pread(fd, min(step, size - pos), pos)
        _check(bool(block), "short RDMA mirror read")
        digest.update(block)
        pos += len(block)
    return digest.hexdigest()


class _RdmaState:
    """Standalone RDMA cleanup state: drains pending gathers while dst_buf and fd stay alive."""

    __slots__ = ("fd", "inner", "transport", "pending_transport")

    def __init__(self, fd, inner, transport):
        self.fd = fd
        self.inner = inner
        self.transport = transport
        self.pending_transport = {}

    def release(self):
        err = None
        inner, self.inner = self.inner, None
        fd, self.fd = self.fd, None
        transport, self.transport = self.transport, None
        pending = list(self.pending_transport.values())
        self.pending_transport.clear()
        try:
            if inner is not None:
                try:
                    inner.close()
                except BaseException as exc:
                    err = exc
        finally:
            try:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError as exc:
                        if err is None:
                            err = exc
            finally:
                if transport is not None:
                    try:
                        for handle, _dst in pending:
                            try:
                                transport.wait(handle)
                            except BaseException as exc:
                                if err is None:
                                    err = exc
                    finally:
                        try:
                            transport.close()
                        except BaseException as exc:
                            if err is None:
                                err = exc
        if err is not None:
            raise err


def _release_rdma_gc(state: _RdmaState):
    try:
        state.release()
    except BaseException:
        pass


class RdmaRowSource:
    """Remote RAM tier: a sidecar mirror on an RDMA-mounted RAMdisk, or a transport with read_rows, wait, close."""

    active_transport = "rdma"

    def __init__(self, endpoint: RdmaEndpoint | None, *, transport=None, attested_identity=None):
        self.endpoint, self.transport, self._attested = endpoint, transport, attested_identity
        self._fd = self._inner = self._bound_id = self._state = self._finalizer = None
        if transport is not None:
            self._state = _RdmaState(None, None, transport)
            self._finalizer = weakref.finalize(self, _release_rdma_gc, self._state)

    @classmethod
    def from_mount(cls, endpoint, sidecar_path, layout, *, ext=None, fadvise_dontneed=False,
                   expected_file_sha256=None, remote_path=None):
        """Open the mirror inside mount_root, verify its digest and identity. OSError means: use local rows."""
        if endpoint is None or not endpoint.reachable or endpoint.mount_root is None:
            raise OSError(errno.ENODEV, "RDMA mount unavailable")
        resolved_root = Path(endpoint.mount_root).resolve(strict=True)
        if not resolved_root.is_dir():
            raise OSError(errno.ENOTDIR, "RDMA mount_root is not a directory")
        local = Path(sidecar_path)
        if remote_path is not None:
            cand = Path(remote_path)
        else:
            try:
                local_resolved = local.resolve(strict=True)
                cand = local_resolved if local_resolved.is_relative_to(resolved_root) else resolved_root / local.name
            except OSError:
                cand = resolved_root / local.name
        resolved_path = cand.resolve(strict=True)
        _check(resolved_path.is_relative_to(resolved_root), "RDMA mirror path escapes mount_root")
        flags = os.O_RDONLY | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(resolved_path, flags)
        try:
            fid = file_identity(fd)
            digest = expected_file_sha256 if expected_file_sha256 is not None else endpoint.expected_file_sha256
            if digest is not None:
                digest = parse_rdma_sha256(digest)
            if fid != layout.file_id:
                _check(digest is not None, "distinct RDMA mirror requires expected_file_sha256")
                _check(fid[2] == layout.file_id[2], "RDMA mirror size differs from the PLE sidecar")
                _check(layout.require_mirror(resolved_path) == fid, "RDMA mirror changed during validation")
            if digest is not None:
                _check(_sha256_fd(fd, fid[2]) == digest, "RDMA mirror sha256 mismatch")
                _check(file_identity(fd) == fid, "RDMA mirror changed during sha256 verification")
            inner = FdPreadRowSource(fd, layout.data_base_offset, layout.row_bytes, layout.spec.rows, ext=ext,
                                     fadvise_dontneed=fadvise_dontneed)
        except BaseException:
            os.close(fd)
            raise
        source = cls(endpoint, attested_identity=(layout.file_id, layout.data_base_offset, layout.row_bytes,
                                                  layout.spec.rows))
        state = _RdmaState(fd, inner, None)
        source._state, source._fd, source._inner, source._bound_id = state, fd, inner, fid
        source._finalizer = weakref.finalize(source, _release_rdma_gc, state)
        return source

    @property
    def available(self):
        return (self.endpoint is not None and self.endpoint.reachable
                and (self.transport is not None or self._inner is not None))

    def sidecar_identity(self):
        if self._fd is not None:
            _check(file_identity(self._fd) == self._bound_id, "RDMA mirror changed after bind")
        return self._attested  # None unless the mount was verified or the transport attested it.

    def start_gather(self, row_ids, dst_buf):
        if not self.available:
            raise RuntimeError("RDMA row source unavailable")
        if self._inner is not None:
            return self._inner.start_gather(row_ids, dst_buf)
        handle = self.transport.read_rows(row_ids, dst_buf)
        token = object()
        self._state.pending_transport[token] = (handle, dst_buf)
        return token

    def wait_gather(self, handle):
        if self._inner is not None:
            self._inner.wait_gather(handle)
            return
        if self._state is None or self.transport is None:
            return
        entry = self._state.pending_transport.pop(handle, None)
        if entry is not None:
            self.transport.wait(entry[0])

    def close(self):
        state, finalizer = self._state, self._finalizer
        self._state = self._finalizer = self.transport = self._inner = self._fd = self._attested = None
        if finalizer is not None:
            finalizer.detach()
        if state is not None:
            state.release()


def fadvise(fd, offset, length, advice):
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, offset, length, getattr(os, advice))


class FdPreadRowSource:
    """Scattered row reads from one fd: the native start/wait pair, else os.preadv on one worker thread."""

    active_transport = "fd_pread"

    def __init__(self, fd, base_offset, row_bytes, num_rows, *, ext=None, fadvise_dontneed=False,
                 random_access=True):
        _check(_bytes(base_offset) and type(row_bytes) is int and row_bytes > 0 and row_bytes % 2 == 0
               and type(num_rows) is int and num_rows > 0, "invalid PLE row source layout")
        if ext is not None:
            _check(callable(getattr(ext, "ngram_gather_start_cpu", None))
                   and callable(getattr(ext, "ngram_gather_wait_cpu", None)),
                   "native gather requires both ngram_gather_start_cpu and ngram_gather_wait_cpu")
        self.fd, self.base, self.width, self.rows = fd, base_offset, row_bytes, num_rows
        self.ext, self.dontneed, self._pool = ext, fadvise_dontneed, None
        self._pending, self._closed = {}, False
        if random_access:
            fadvise(fd, 0, 0, "POSIX_FADV_RANDOM")

    def sidecar_identity(self) -> tuple[tuple[int, int, int, int], int, int, int]:
        fid = file_identity(self.fd)
        _check(self.base + self.rows * self.width <= fid[2], "PLE row source extent exceeds file size")
        return fid, self.base, self.width, self.rows

    def start_gather(self, row_ids, dst_buf):
        if self._closed:
            raise RuntimeError("PLE row source is closed")
        _check_gather(row_ids, dst_buf, self.width // 2, self.rows)
        if self.ext is not None:
            inner = self.ext.ngram_gather_start_cpu(self.fd, self.base, self.width, row_ids, 0, self.rows, dst_buf)
        else:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(1, thread_name_prefix="ple-pread")
            inner = self._pool.submit(self._read, row_ids.tolist(), memoryview(dst_buf.numpy()).cast("B"))
        token = object()
        self._pending[token] = (inner, row_ids, dst_buf)
        return token

    def wait_gather(self, handle):
        entry = self._pending.pop(handle, None)
        if entry is None:
            return
        inner, rows, _dst_buf = entry
        if self.ext is not None:
            self.ext.ngram_gather_wait_cpu(inner)
        else:
            inner.result()
        if self.dontneed and len(rows):
            lo, hi = int(rows.min()), int(rows.max())
            fadvise(self.fd, self.base + lo * self.width, (hi - lo + 1) * self.width, "POSIX_FADV_DONTNEED")

    def close(self):
        self._closed = True
        err = None
        try:
            for token in list(self._pending):
                try:
                    self.wait_gather(token)
                except BaseException as exc:
                    if err is None:
                        err = exc
        finally:
            pool, self._pool = self._pool, None
            if pool is not None:
                try:
                    pool.shutdown(wait=True)
                except BaseException as exc:
                    if err is None:
                        err = exc
        if err is not None:
            raise err

    def _read(self, rows, view):
        w = self.width
        for i, row in enumerate(rows):
            pos = 0
            while pos < w:
                n = os.preadv(self.fd, [view[i * w + pos:(i + 1) * w]], self.base + row * w + pos)
                if n <= 0:
                    raise OSError(f"short PLE read at row {row}")
                pos += n
