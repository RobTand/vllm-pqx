"""Plan one rank's table placements from a snapshot. Planning never binds a table or changes serving policy."""

import math
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Literal

from . import tiering
from .spec_ext import PLE_SIDECAR_OWNER, require

LINK_EFFICIENCY = 0.88
KINDS = ("device", "pinned_host", "rdma", "nvme", "slow")
GRAPH_SAFE = ("resident_device", "uva_zero_copy")
MAX_TABLES = 16
MAX_SEARCH_STATES = 1_000_000
RateSource = Literal["measured", "estimated", "unmeasured"]
RouteStatus = Literal["supported", "planned_phase2"]


class PlacementError(ValueError):
    def __init__(self, reason_code, **context):
        self.reason_code, self.context = reason_code, context
        super().__init__(f"{reason_code}: {context}")


def _number(value):
    try:
        return float(value)
    except OverflowError as exc:
        raise PlacementError("NUMERIC_OVERFLOW", field="traffic or transfer time") from exc


def _counts(*values, minimum=0):
    require(all(type(n) is int and n >= minimum for n in values), f"expected integers >= {minimum}, got {values}")


def _flags(*values):
    require(all(type(x) is bool for x in values), f"expected booleans, got {values}")


def _rate(bandwidth, latency):
    require(all(type(x) in (int, float) and math.isfinite(_number(x)) for x in (bandwidth, latency))
            and bandwidth > 0 and latency >= 0, f"invalid rate or latency: {bandwidth}, {latency}")


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _storage(key, store):
    require(_name(key), "invalid storage ID")
    require(isinstance(store.existing_tables, frozenset) and all(map(_name, store.existing_tables)),
            "invalid existing table names")
    require(store.pool_key is None or _name(store.pool_key), "invalid pool key")
    _counts(store.available_bytes)
    _rate(store.bandwidth_gb_s, store.latency_us)


@dataclass(frozen=True)
class NvmeMount:
    mount_id: str
    path: Path
    available_bytes: int
    bandwidth_gb_s: float = 1.2
    latency_us: float = 120.0
    existing_tables: frozenset[str] = frozenset()
    pool_key: str | None = None
    rate_source: RateSource = "estimated"

    def __post_init__(self):
        _storage(self.mount_id, self)
        require(isinstance(self.path, Path), "invalid NVMe path")


@dataclass(frozen=True)
class RdmaTierEndpoint:
    endpoint_id: str
    uri: str
    available_bytes: int
    bandwidth_gb_s: float = 11.0
    latency_us: float = 4.0
    reachable: bool = True
    transport_kind: Literal["ib_verbs", "rdma_mount"] = "ib_verbs"
    mount_root: Path | None = None
    existing_tables: frozenset[str] = frozenset()
    expected_file_sha256: str | None = None
    pool_key: str | None = None
    rate_source: RateSource = "estimated"

    def __post_init__(self):
        _storage(self.endpoint_id, self)
        require(self.mount_root is None or isinstance(self.mount_root, Path), "invalid RDMA mount root")
        _flags(self.reachable)
        require(_name(self.uri) and self.transport_kind in ("ib_verbs", "rdma_mount"), "invalid RDMA transport")
        tiering.parse_rdma_sha256(self.expected_file_sha256)


@dataclass(frozen=True)
class SlowMount:
    mount_id: str
    path: Path
    kind: Literal["disk", "nfs"]
    available_bytes: int
    bandwidth_gb_s: float = 0.25
    latency_us: float = 500.0
    existing_tables: frozenset[str] = frozenset()
    pool_key: str | None = None
    rate_source: RateSource = "estimated"

    def __post_init__(self):
        _storage(self.mount_id, self)
        require(isinstance(self.path, Path), "invalid slow mount path")
        require(self.kind in ("disk", "nfs"), "invalid slow mount kind")


def _local_nvme(leaf, sysfs):
    match = re.fullmatch(r"(nvme\d+)(?:c\d+)?n\d+(?:p\d+)?", leaf.name)
    if not match or not leaf.is_dir() or {"virtual", "nvme-fabrics"}.intersection(leaf.parts):
        return False
    paths = [leaf / "device", sysfs / "class/nvme" / match[1]]
    paths.extend(p for p in (leaf, *leaf.parents) if p.is_relative_to(sysfs))
    for path in paths:
        try:
            if (path / "transport").read_text().strip() != "pcie":
                return False
        except FileNotFoundError:
            pass
    return True


def classify_mount_storage(target, *, mountinfo="/proc/self/mountinfo", sysfs="/sys") -> tiering.Storage:
    """Keep the descriptor's mount identity. Require block evidence for the source and every physical member."""
    storage = tiering.storage_of(target, mountinfo=mountinfo, sysfs=sysfs)
    if storage.kind != "nvme":
        return storage
    source = storage.source
    block = Path(sysfs, "class/block", Path(source).resolve().name)
    if source.startswith("/dev/") and block.is_dir():
        leaves = tiering._physical_devices(sysfs, source)
        if leaves and all(_local_nvme(Path(p).resolve(), Path(sysfs).resolve()) for p in leaves):
            return storage
    return replace(storage, kind="disk")


def _available_bytes(path):
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


@dataclass(frozen=True)
class ExcludedTier:
    tier_id: str
    reason_code: str
    reason: str


@dataclass(frozen=True)
class HardwareTopology:
    is_uma: bool | None
    device_free_bytes: int
    device_total_bytes: int | None = None
    device_bandwidth_gb_s: float = 273.0
    device_latency_us: float = 0.5
    host_free_bytes: int = 0
    host_pcie_bandwidth_gb_s: float = 24.0
    host_latency_us: float = 2.0
    uva_supported: bool = True
    rdma_endpoints: tuple[RdmaTierEndpoint, ...] = ()
    nvme_mounts: tuple[NvmeMount, ...] = ()
    slow_mounts: tuple[SlowMount, ...] = ()
    tier_metrics: tuple[tiering.TierMetrics, ...] = ()
    probe_exclusions: tuple[ExcludedTier, ...] = ()
    device_rate_source: RateSource = "estimated"
    host_rate_source: RateSource = "estimated"

    def __post_init__(self):
        if self.is_uma is not None:
            _flags(self.is_uma)
        _flags(self.uva_supported)
        _counts(self.device_free_bytes, self.host_free_bytes)
        if self.device_total_bytes is not None:
            _counts(self.device_total_bytes)
            require(self.device_free_bytes <= self.device_total_bytes, "device free bytes exceed total")
        _rate(self.device_bandwidth_gb_s, self.device_latency_us)
        _rate(self.host_pcie_bandwidth_gb_s, self.host_latency_us)
        for group, cls in ((self.probe_exclusions, ExcludedTier), (self.rdma_endpoints, RdmaTierEndpoint),
                           (self.nvme_mounts, NvmeMount), (self.slow_mounts, SlowMount),
                           (self.tier_metrics, tiering.TierMetrics)):
            require(isinstance(group, tuple) and all(isinstance(t, cls) for t in group), f"expected tuple of {cls.__name__}")
        mounts = self.nvme_mounts + self.slow_mounts
        roots = [m.path for m in mounts] + [e.mount_root for e in self.rdma_endpoints if e.mount_root is not None]
        keys = [m.pool_key for m in mounts + self.rdma_endpoints if m.pool_key is not None]
        if len(set(roots)) != len(roots) or len(set(keys)) != len(keys):
            raise PlacementError("DUPLICATE_STORAGE_POOL", paths=list(map(str, roots)), pool_keys=keys)
        require(len({m.mount_id for m in mounts}) == len(mounts), "duplicate mount")
        require(len({e.endpoint_id for e in self.rdma_endpoints}) == len(self.rdma_endpoints), "duplicate endpoint")
        require(len({m.tier_id for m in self.tier_metrics}) == len(self.tier_metrics), "duplicate tier metrics")

    @classmethod
    def from_host_topology(cls, host_topo: tiering.HostTopology, *, available_bytes_fn=_available_bytes,
                           classify_fn=classify_mount_storage, stat_dev_fn=lambda p: os.stat(p).st_dev,
                           existing_tables_by_root: Mapping[Path | str, Iterable[str]] | None = None,
                           rdma_existing_tables: Iterable[str] = (), **options):
        """Read gather_32k_mbps as decimal MB/s. Prefer an exact measurement over the family rate."""
        h = host_topo
        metrics = {m.tier_id: m for m in h.tier_metrics}
        copies = {Path(p): frozenset(names) for p, names in (existing_tables_by_root or {}).items()}
        pools, exclusions, drives, slow, rdma = {}, [], [], [], []

        def measured(*keys):
            for key in keys:
                if key in metrics:
                    m = metrics[key]
                    return dict(bandwidth_gb_s=m.gather_32k_mbps / 1000, latency_us=m.gather_16_p50_us,
                                rate_source="measured")
            return {}

        def probe(key, path, capacity=None):
            try:
                storage = classify_fn(path)
                identities = [f"mount:{(storage.mount, storage.source)!r}"]
                if storage.fstype == "zfs" or storage.source.startswith("/dev/"):  # Subvolumes and datasets share free bytes.
                    identities.append(f"pool:{storage.source.partition('/')[0] or os.path.realpath(storage.source)}")
                try:
                    identities.append(f"dev:{stat_dev_fn(path)}")
                except OSError:
                    pass  # The mount and source still identify the pool.
                for identity in identities:
                    if identity in pools:
                        raise PlacementError("DUPLICATE_STORAGE_POOL", pool=identity, roots=[pools[identity], str(path)])
                    pools[identity] = str(path)
                if storage.kind == "ram":
                    exclusions.append(ExcludedTier(key, "ram_mount_prohibited", str(path)))
                    return None
                if storage.read_only:
                    capacity = 0
                elif capacity is None:
                    capacity = available_bytes_fn(path)
                return storage.kind, dict(available_bytes=capacity, pool_key=identities[-1],
                                          existing_tables=copies.get(path, frozenset()))
            except PlacementError:
                raise
            except (OSError, ValueError, AttributeError) as exc:
                exclusions.append(ExcludedTier(key, "mount_probe_failed", f"{path}: {exc}"))
                return None

        for prefix, roots in (("", h.nvme_roots), ("nfs", h.nfs_roots)):
            for i, root in enumerate(roots):
                path, name = Path(root), f"{prefix}{i}"
                result = probe(f"slow:{name}" if prefix else f"nvme:{name}", path)
                if result is None:
                    continue
                kind, fields = result
                if kind == "nvme":
                    drives.append(NvmeMount(name, path, **fields, **measured(f"nvme:{name}", "nvme")))
                elif kind in ("disk", "nfs"):
                    rate = measured(f"slow:{name}", f"{kind}:{name}", f"{kind}:{i}")
                    slow.append(SlowMount(name, path, kind, **fields, **rate))
                else:
                    exclusions.append(ExcludedTier(f"rdma:{name}", "mount_probe_failed", "Supply an RDMA endpoint."))

        ep = h.rdma_store
        if ep is not None:
            key, root = f"rdma:{ep.name}", ep.mount_root
            rate = measured(key, "rdma")
            if root is None:
                result = "rdma", dict(available_bytes=ep.ramdisk_free_bytes, existing_tables=frozenset())
                rate = rate or dict(bandwidth_gb_s=ep.bandwidth_gbps * LINK_EFFICIENCY / 8, latency_us=ep.rtt_us)
            else:
                root = Path(root)
                result = probe(key, root, ep.ramdisk_free_bytes)
                rate = rate or dict(rate_source="unmeasured")
            if result is not None:
                kind, fields = result
                fields["existing_tables"] |= frozenset(rdma_existing_tables)
                rdma.append(RdmaTierEndpoint(ep.name, ep.uri, reachable=ep.reachable and kind == "rdma",
                                             transport_kind="rdma_mount" if root is not None else "ib_verbs",
                                             mount_root=root, expected_file_sha256=ep.expected_file_sha256,
                                             **fields, **rate))
        for key, prefix, bw in (("device", "device", "device_bandwidth_gb_s"),
                                ("pinned_host", "host", "host_pcie_bandwidth_gb_s")):
            rate, latency = measured(key), f"{prefix}_latency_us"
            if rate:
                if bw not in options and latency not in options:
                    options.setdefault(f"{prefix}_rate_source", "measured")
                options.setdefault(bw, rate["bandwidth_gb_s"])
                options.setdefault(latency, rate["latency_us"])
        return cls(h.is_uma, h.device_free_bytes, h.device_total_bytes, host_free_bytes=h.host_free_bytes,
                   rdma_endpoints=tuple(rdma), tier_metrics=h.tier_metrics, probe_exclusions=tuple(exclusions),
                   nvme_mounts=tuple(drives), slow_mounts=tuple(slow), **options)


def detect_hardware_topology(*, nvme_roots=None, nfs_roots=(), probe_rdma=None, tier_metrics=(),
                             release_root: Path | str | None = None,
                             existing_tables_by_root: Mapping[Path | str, Iterable[str]] | None = None,
                             rdma_existing_tables: Iterable[str] = (),
                             device=None, cuda_props_fn=None, cuda_mem_fn=None, is_mps_fn=None,
                             meminfo_path="/proc/meminfo", host_probe=tiering.detect_host_topology,
                             **options) -> HardwareTopology:
    """Probe only configured stores. The backend probe imports torch on demand."""
    if nvme_roots is None:
        root = os.environ.get(tiering.NVME_ROOT_ENV) or release_root
        nvme_roots = (root,) if root else ()
    host = host_probe(device=device, cuda_props_fn=cuda_props_fn, cuda_mem_fn=cuda_mem_fn, is_mps_fn=is_mps_fn,
                      meminfo_path=meminfo_path, probe_rdma=probe_rdma, tier_metrics=tier_metrics,
                      nvme_roots=nvme_roots, nfs_roots=nfs_roots)
    h = HardwareTopology.from_host_topology(host, existing_tables_by_root=existing_tables_by_root,
                                            rdma_existing_tables=rdma_existing_tables, **options)
    root = os.environ.get(tiering.RDMA_ROOT_ENV)
    if root and probe_rdma is None and host.rdma_store is None:
        # The backend returns no endpoint if it cannot stat the configured directory.
        failure = ExcludedTier("rdma:configured_rdma", "mount_probe_failed", root)
        return replace(h, probe_exclusions=(*h.probe_exclusions, failure))
    return h


@dataclass(frozen=True)
class TableInventoryItem:
    """table_bytes excludes file headers and companions. TP-sharded embed_tokens prices the per-rank shard."""

    name: str
    kind: Literal["embed_tokens", "ngram_embedding", "engram", "other"]
    rows: int
    row_bytes: int
    table_bytes: int
    rows_per_step: float
    access_frequency: float = 1.0
    is_ring_embedding: bool = False
    tied_word_embeddings: bool = False
    explicit_tier: str | None = None
    staging_bytes: int | None = None
    plane_widths: tuple[int, ...] = ()
    model_family: Literal["generic", "dsv41", "qwen4"] = "generic"
    max_inverse_rows: int = 0
    inverse_slabs: int = 2

    def __post_init__(self):
        require(_name(self.name) and self.kind in ("embed_tokens", "ngram_embedding", "engram", "other"),
                "invalid table name or kind")
        require(self.model_family in ("generic", "dsv41", "qwen4"), "invalid model family")
        require(isinstance(self.plane_widths, tuple), "expected plane widths as a tuple")
        _counts(*self.plane_widths, minimum=1)
        require(not self.plane_widths or sum(self.plane_widths) == self.row_bytes, "wrong sum of plane widths")
        _counts(self.rows, self.row_bytes, self.table_bytes, minimum=1)
        _inverse_counts(self.max_inverse_rows, self.inverse_slabs)
        require(self.table_bytes >= self.rows * self.row_bytes, "table is smaller than its rows")
        _rate(self.rows_per_step, 0)
        _rate(self.access_frequency, 0)
        _flags(self.is_ring_embedding, self.tied_word_embeddings)
        require(self.explicit_tier is None or _name(self.explicit_tier), "invalid explicit tier")
        if self.staging_bytes is not None:
            _counts(self.staging_bytes)

    @property
    def effective_plane_widths(self):
        return self.plane_widths or (self.row_bytes,)

    @property
    def bytes_per_step(self):
        return _number(self._traffic)

    @property
    def _traffic(self):
        return Fraction(str(self.rows_per_step)) * self.row_bytes * Fraction(str(self.access_frequency))

    def pinned_slab_bytes(self, power_of_two=True):
        return tiering._pinned_alloc_bytes(self.table_bytes) if power_of_two else self.table_bytes


def _inverse_counts(rows, slabs):
    _counts(rows, slabs)
    require(slabs <= 2, "a row table has at most two inverse slabs")


def row_table_inverse_bytes(max_inverse_rows: int, *, inverse_slabs: int = 2, pinned_power_of_two: bool = True) -> int:
    """Count retained int64 indices for the largest input before deduplication."""
    _inverse_counts(max_inverse_rows, inverse_slabs)
    if not max_inverse_rows or not inverse_slabs:
        return 0
    raw = tiering._inverse_capacity(max_inverse_rows) * 8
    return inverse_slabs * (tiering._pinned_alloc_bytes(raw) if pinned_power_of_two else raw)


def row_table_staging_bytes(plane_widths: tuple[int, ...], budget_bytes: int, *, pinned_power_of_two: bool = True,
                            max_inverse_rows: int = 0, inverse_slabs: int = 2) -> int:
    """Price both sets of planes plus the inverse buffers outside the plane budget."""
    require(bool(plane_widths), "expected at least one plane")
    _counts(*plane_widths, minimum=1)
    _counts(budget_bytes)
    chunk = budget_bytes // (2 * sum(plane_widths))
    if chunk < 1:
        raise PlacementError("INVALID_STAGING_BUDGET", budget_bytes=budget_bytes, minimum=2 * sum(plane_widths))
    planes = 2 * sum(tiering._pinned_alloc_bytes(chunk * w) if pinned_power_of_two else chunk * w for w in plane_widths)
    return planes + row_table_inverse_bytes(max_inverse_rows, inverse_slabs=inverse_slabs,
                                            pinned_power_of_two=pinned_power_of_two)


def _embed(rows, width, tp, include, family):
    _counts(tp, minimum=1)
    _flags(include)
    if not include:
        return ()
    require(rows % tp == 0, "uneven vocabulary shard")
    return (TableInventoryItem("embed_tokens", "embed_tokens", rows // tp, width, rows // tp * width, 1.0,
                               model_family=family),)


def dsv41_table_inventory(*, engram_k: int | None = None, tp_size: int = 1, include_embed: bool = True
                          ) -> tuple[TableInventoryItem, ...]:
    embed = _embed(129_280, 10_240, tp_size, include_embed, "dsv41")
    require(24 % tp_size == 0, "uneven Engram head shard")
    require(engram_k is None or type(engram_k) is int and 1 <= engram_k <= 8, "invalid Engram rate")
    width = 264 if engram_k is None else 2 * (1 + 256 * engram_k // 16)
    return embed + tuple(TableInventoryItem(f"layers.{layer}.engram.embed_tokens", "engram", rows, width,
                                            rows * width, 24 / tp_size, model_family="dsv41",
                                            plane_widths=(256, 8) if engram_k is None else ())
                         for layer, rows in ((1, 384_006_168), (14, 384_016_682)))


def qwen4_table_inventory(*, ple_k: int = 4, tp_size: int = 1, include_embed: bool = True
                         ) -> tuple[TableInventoryItem, ...]:
    require(tp_size == 1, "Qwen4 PLE requires TP=1")
    embed = _embed(248_320, 4096, tp_size, include_embed, "qwen4")
    require(type(ple_k) is int and ple_k in (4, 8), "invalid PLE rate")
    rows, width = 160_003_584, 2 * (1 + 128 * ple_k // 16)
    return embed + (TableInventoryItem(PLE_SIDECAR_OWNER, "ngram_embedding", rows, width, rows * width, 16.0,
                                       model_family="qwen4"),)


_ALL_GRAPHS = ("full", "breakable_piecewise", "eager")
_MEMORY = dict.fromkeys(GRAPH_SAFE, _ALL_GRAPHS)
_FILES = dict.fromkeys(("staged_nvme", "staged_rdma"), ("breakable_piecewise", "eager"))
_PLE = _MEMORY | dict.fromkeys(_FILES, ("eager",))
RUNTIME_ROUTE_SUPPORT = {
    ("generic", "other"): _MEMORY | _FILES,
    ("generic", "embed_tokens"): _MEMORY | _FILES,
    ("generic", "ngram_embedding"): _PLE,
    ("generic", "engram"): _FILES,
    ("dsv41", "embed_tokens"): _MEMORY | _FILES,
    ("dsv41", "engram"): _FILES,
    ("qwen4", "embed_tokens"): _MEMORY,
    ("qwen4", "ngram_embedding"): _PLE,
}


def route_status_for(item, gather_mode, cudagraph_mode, *, transport_kind=None) -> RouteStatus:
    """Check the 0.3.1 binder for this model, table, transport and graph mode."""
    routes = RUNTIME_ROUTE_SUPPORT.get((item.model_family, item.kind), {})
    if transport_kind == "ib_verbs" or (gather_mode == "staged_rdma" and transport_kind != "rdma_mount"):
        return "planned_phase2"
    return "supported" if cudagraph_mode in routes.get(gather_mode, ()) else "planned_phase2"


@dataclass(frozen=True)
class PlacementConstraints:
    body_bytes: int
    kv_bytes: int
    device_safety_margin_bytes: int = 1 << 30
    host_safety_margin_bytes: int = 1 << 30
    cudagraph_mode: Literal["full", "breakable_piecewise", "eager"] = "breakable_piecewise"
    uma_bounce_budget_bytes: int = 16 << 20
    discrete_staging_bytes_per_table: int = 16 << 20
    allow_slow_storage: bool = False
    pinned_power_of_two: bool = True
    require_runtime_supported_routes: bool = False

    def __post_init__(self):
        _counts(self.body_bytes, self.kv_bytes, self.device_safety_margin_bytes, self.host_safety_margin_bytes,
                self.uma_bounce_budget_bytes, self.discrete_staging_bytes_per_table)
        _flags(self.allow_slow_storage, self.pinned_power_of_two, self.require_runtime_supported_routes)
        require(self.cudagraph_mode in _ALL_GRAPHS, "invalid graph mode")


@dataclass(frozen=True)
class TierCandidate:
    tier_id: str
    kind: str
    gather_mode: str
    bandwidth_gb_s: float
    latency_us: float
    capacity_bytes: int
    location: str | None = None
    transport_kind: str | None = None
    existing_tables: tuple[str, ...] = ()
    rate_source: RateSource = "estimated"


def _tiers(h):
    yield TierCandidate("device", "device", "resident_device", h.device_bandwidth_gb_s, h.device_latency_us,
                        h.device_free_bytes, rate_source=h.device_rate_source)
    yield TierCandidate("pinned_host", "pinned_host", "uva_zero_copy" if h.uva_supported else "staged_host",
                        h.host_pcie_bandwidth_gb_s, h.host_latency_us, h.host_free_bytes if h.is_uma is False else 0,
                        rate_source=h.host_rate_source)
    for e in h.rdma_endpoints:
        yield TierCandidate(f"rdma:{e.endpoint_id}", "rdma", "staged_rdma", e.bandwidth_gb_s, e.latency_us,
                            e.available_bytes, e.uri, e.transport_kind, tuple(sorted(e.existing_tables)), e.rate_source)
    for m in h.nvme_mounts + h.slow_mounts:
        kind = "nvme" if isinstance(m, NvmeMount) else "slow"
        source = m.kind if isinstance(m, SlowMount) else "nvme"
        yield TierCandidate(f"{kind}:{m.mount_id}", kind, f"staged_{kind}", m.bandwidth_gb_s, m.latency_us,
                            m.available_bytes, str(m.path), source, tuple(sorted(m.existing_tables)), m.rate_source)


def rank_candidate_tiers(topology: HardwareTopology, constraints: PlacementConstraints | None = None
                         ) -> tuple[tuple[TierCandidate, ...], tuple[ExcludedTier, ...]]:
    """Return the eligible ladder and all exclusions. Capacity for a particular table is a solver constraint."""
    h, c = topology, constraints or PlacementConstraints(body_bytes=0, kv_bytes=0)
    excluded, eligible = list(h.probe_exclusions), []
    if not h.rdma_endpoints and not any(e.tier_id.startswith("rdma:") for e in excluded):
        excluded.append(ExcludedTier("rdma", "rdma_absent", "No RDMA endpoint was supplied."))
    offline = {f"rdma:{e.endpoint_id}" for e in h.rdma_endpoints if not e.reachable}
    for t in _tiers(h):
        if t.kind == "pinned_host" and h.is_uma is not False:
            code = "uma_anti_spill_prohibited" if h.is_uma else "unknown_uma_anti_spill_prohibited"
            reason = "Host spill requires a separate memory pool."
        elif t.kind == "pinned_host" and t.capacity_bytes <= c.host_safety_margin_bytes:
            code, reason = "host_margin_exhausted", "No host memory remains after the safety margin."
        elif t.tier_id in offline:
            code, reason = "rdma_unreachable", "The RDMA endpoint is unreachable."
        elif t.kind == "rdma" and t.rate_source == "unmeasured":
            code, reason = "rdma_unmeasured", "The RDMA mount needs a row gather measurement."
        elif t.kind == "slow" and not c.allow_slow_storage:
            code, reason = "slow_storage_refused", f"{t.transport_kind} requires allow_slow_storage."
        elif c.cudagraph_mode == "full" and t.gather_mode not in GRAPH_SAFE:
            code, reason = "cudagraph_full_incompatible", "A full graph cannot stage rows."
        else:
            eligible.append(t)
            continue
        excluded.append(ExcludedTier(t.tier_id, code, reason))
    eligible.sort(key=lambda t: (-t.bandwidth_gb_s, t.latency_us, KINDS.index(t.kind), t.tier_id))
    return tuple(eligible), tuple(sorted(excluded, key=lambda t: t.tier_id))


@dataclass(frozen=True)
class TablePlacement:
    name: str
    kind: str
    tier_id: str
    tier_kind: str
    gather_mode: str
    explicit_tier: str | None
    table_bytes: int
    pool_charge_bytes: int
    staging_budget_bytes: int
    staging_bytes: int
    bytes_per_step: float
    step_transfer_time_us: float
    route_status: RouteStatus
    rate_source: RateSource = "estimated"


@dataclass(frozen=True)
class PoolUsage:
    capacity_bytes: int
    reserved_bytes: int
    table_bytes: int
    staging_bytes: int
    used_bytes: int
    headroom_bytes: int


@dataclass(frozen=True)
class PoolUsageSummary:
    device: PoolUsage
    pinned_host: PoolUsage
    storage: dict[str, PoolUsage]


@dataclass(frozen=True)
class PlacementPlan:
    assignments: tuple[TablePlacement, ...]
    eligible_tier_ladder: tuple[TierCandidate, ...]
    excluded_tiers: tuple[ExcludedTier, ...]
    pool_usage: PoolUsageSummary
    is_uma: bool | None
    constraints: PlacementConstraints
    cudagraph_mode: str
    all_tables_cudagraph_full_safe: bool
    all_routes_runtime_supported: bool
    slow_storage_used: bool
    total_step_transfer_time_us: float
    max_shared_tier_time_us: float
    offloaded_bytes: int
    weighted_effective_bandwidth_gb_s: float
    states_evaluated: int
    schema: str = "vllm_pqx.tier_placement_plan.v1"
    solver_method: str = "exact_branch_and_bound"

    @property
    def by_name(self):
        return {a.name: a for a in self.assignments}

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("assignments", "eligible_tier_ladder", "excluded_tiers"):
            data[key] = list(data[key])
        for t in data["eligible_tier_ladder"]:
            t["existing_tables"] = list(t["existing_tables"])
        return data


@dataclass(frozen=True)
class _Option:
    tier: TierCandidate
    cost: Fraction
    charge: int
    staging: int  # Exact discrete charge, or minimum UMA share for a table without an override.


def _stage(item, budget, c):
    return row_table_staging_bytes(item.effective_plane_widths, budget, pinned_power_of_two=c.pinned_power_of_two,
                                   max_inverse_rows=item.max_inverse_rows, inverse_slabs=item.inverse_slabs)


def _route(item, tier, mode):
    return route_status_for(item, tier.gather_mode, mode, transport_kind=tier.transport_kind)


def _options(item, ladder, free, shared, c):
    pin = "device" if item.tied_word_embeddings or item.is_ring_embedding else item.explicit_tier
    frequency, traffic = Fraction(str(item.access_frequency)), item._traffic
    budget = item.staging_bytes or (2 * item.row_bytes if shared else c.discrete_staging_bytes_per_table)
    stage = _stage(item, budget, c) if budget >= 2 * item.row_bytes else None
    options = []
    for t in ladder:
        if pin not in (None, "auto", t.kind, t.tier_id):
            continue
        if c.require_runtime_supported_routes and _route(item, t, c.cudagraph_mode) != "supported":
            continue
        charge = item.table_bytes
        if t.kind == "pinned_host":
            charge = item.pinned_slab_bytes(c.pinned_power_of_two)
        elif item.name in t.existing_tables:
            charge = 0
        staging = 0 if t.gather_mode in GRAPH_SAFE else stage
        if staging is None or charge > free[t.tier_id]:
            continue
        cost = frequency * Fraction(str(t.latency_us)) + traffic / (1000 * Fraction(str(t.bandwidth_gb_s)))
        options.append(_Option(t, cost, charge, staging))
    return sorted(options, key=lambda o: (o.cost, o.tier.tier_id))


def _solve(tables, choices, free, shared, budget, *, grow_budget=False):
    if not all(choices):
        return None
    # A profile includes absent choices, exact costs and existing copies for every remaining table.
    n = len(tables)
    lower, charges, offload = [Fraction(0)] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    profiles = [{} for _ in range(n + 1)]
    for i in reversed(range(n)):
        row = {o.tier.tier_id: (o.cost, o.charge, o.staging) for o in choices[i]}
        future = profiles[i + 1]
        profiles[i] = {k: (row.get(k), *future.get(k, ())) for k in row.keys() | future.keys()}
        lower[i] = lower[i + 1] + choices[i][0].cost
        charges[i] = charges[i + 1] + min(o.charge for o in choices[i])
        offload[i] = offload[i + 1] + (0 if "device" in row else tables[i].table_bytes)
    # If each table adds one identical cost, the peak must be a whole multiple of it.
    unit = choices[0][0].cost if n else None
    uniform = all(o.cost == unit for row in choices for o in row)
    loads = dict.fromkeys(free, Fraction(0))
    best = solution = None
    states, path = 0, []

    def fits(j, opt, staging, split):
        key = opt.tier.tier_id
        if opt.charge > free[key]:
            return False
        stage = staging + opt.staging
        if not shared:
            return stage + (opt.charge if key == "pinned_host" else 0) <= free["pinned_host"]
        if stage > budget and not grow_budget:
            return False
        if split or (opt.staging and tables[j].staging_bytes is None):
            stage = max(budget, stage)
        return stage + (opt.charge if key == "device" else 0) <= free["device"]

    def visit(i, total, peak, offloaded, staging, split):
        nonlocal best, solution, states
        states += 1
        if states > MAX_SEARCH_STATES:
            raise PlacementError("SEARCH_STATE_LIMIT_EXCEEDED", states=states)
        if i == n:
            key = total, peak, offloaded, tuple(o.tier.tier_id for o in path)
            if best is None or key < best:
                best, solution = key, tuple(path)
            return
        tiers = profiles[i]
        if charges[i] > sum(free[k] for k in tiers):
            return
        if best:
            mean = (sum(loads[k] for k in tiers) + lower[i]) / len(tiers)
            if uniform:
                mean = math.ceil(mean / unit) * unit
            bound = total + lower[i], max(peak, mean), offloaded + offload[i]
            if bound > best[:3] or (bound == best[:3] and tuple(o.tier.tier_id for o in path) > best[3][:i]):
                return
        if any(not any(fits(j, o, staging, split) for o in choices[j]) for j in range(i, n)):
            return
        seen = set()
        for opt in choices[i]:
            t, key = opt.tier, opt.tier.tier_id
            if not fits(i, opt, staging, split):
                continue
            if key not in ("device", "pinned_host"):
                symmetry = t.kind, t.transport_kind, free[key], loads[key], tiers[key]
                if symmetry in seen:
                    continue
                seen.add(symmetry)
            free[key] -= opt.charge
            path.append(opt)
            loads[key] += opt.cost
            visit(i + 1, total + opt.cost, max(peak, loads[key]),
                  offloaded + (0 if key == "device" else tables[i].table_bytes), staging + opt.staging,
                  split or (opt.staging > 0 and tables[i].staging_bytes is None))
            loads[key] -= opt.cost
            path.pop()
            free[key] += opt.charge

    visit(0, Fraction(0), Fraction(0), 0, 0, False)
    return None if best is None else (solution, best, states)


def _split_staging(tables, solution, c, shared):
    """Water-fill actual bytes, then fit the largest whole chunk in each share."""
    amounts = [o.staging for o in solution]
    budgets = [(t.staging_bytes or c.discrete_staging_bytes_per_table) if size else 0
               for t, size in zip(tables, amounts)]
    if not shared:
        return budgets, amounts
    weights = {i: t._traffic for i, t in enumerate(tables) if amounts[i] and t.staging_bytes is None}
    left = c.uma_bounce_budget_bytes - sum(size for i, size in enumerate(amounts) if i not in weights)
    total = sum(weights.values())
    for i in sorted(weights, key=lambda j: amounts[j] / weights[j], reverse=True):
        share = max(amounts[i], left * weights[i] // total)
        left, total = left - share, total - weights[i]
        item = tables[i]
        unit = 2 * item.row_bytes
        lo, hi = 1, share // unit
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _stage(item, mid * unit, c) <= share:
                lo = mid
            else:
                hi = mid - 1
        budgets[i] = lo * unit
        amounts[i] = _stage(item, budgets[i], c)
    return budgets, amounts


def _refuse(h, tables, c, free, excluded, solve):
    pins = {t.name: t.explicit_tier for t in tables if t.explicit_tier not in (None, "auto")
            and not (t.tied_word_embeddings or t.is_ring_embedding)}
    context = dict(pins=pins, free_bytes=free, table_bytes={t.name: t.table_bytes for t in tables},
                   exclusions={e.tier_id: e.reason_code for e in excluded})
    codes = {}
    if c.cudagraph_mode != "eager":
        codes["cudagraph_mode"] = ("CUDAGRAPH_FULL_INFEASIBLE" if c.cudagraph_mode == "full"
                                    else "CUDAGRAPH_MODE_INFEASIBLE")
    if any(e.reason_code == "slow_storage_refused" for e in excluded):
        codes["allow_slow_storage"] = "SLOW_STORAGE_REFUSED"
    if pins:
        codes["explicit_tier"] = "EXPLICIT_TIER_INFEASIBLE"
    if c.require_runtime_supported_routes:
        codes["require_runtime_supported_routes"] = "RUNTIME_ROUTE_UNSUPPORTED"
    shared = h.is_uma is not False
    field = "uma_bounce_budget_bytes" if shared else "discrete_staging_bytes_per_table"
    larger = sorted({2 * t.row_bytes for t in tables if t.staging_bytes is None
                     and 2 * t.row_bytes > c.discrete_staging_bytes_per_table})
    if shared or larger:
        codes[field] = "INVALID_STAGING_BUDGET"

    def feasible(relax):
        items = tuple(replace(t, explicit_tier=None) if "explicit_tier" in relax and t.name in pins else t
                      for t in tables)
        changes = {"cudagraph_mode": "eager", "allow_slow_storage": True, "require_runtime_supported_routes": False}
        trial = replace(c, **{k: v for k, v in changes.items() if k in relax})
        if field in relax and not shared:
            # One common default. A feasible interval starts at a staged table's two-row threshold.
            return any(solve(items, replace(trial, discrete_staging_bytes_per_table=b)) for b in larger)
        return solve(items, trial, grow_budget=field in relax)

    singles = [k for k in codes if feasible((k,))]
    if singles:
        cause = singles[0]
        if "allow_slow_storage" in singles and any(p.partition(":")[0] == "slow" for p in pins.values()):
            cause = "allow_slow_storage"
        raise PlacementError(codes[cause], relaxations_that_succeed=singles, **context)
    for count in range(2, len(codes) + 1):
        for group in combinations(codes, count):
            if feasible(group):
                raise PlacementError("COMBINED_CONSTRAINTS_INFEASIBLE", required_relaxations=list(group), **context)
    raise PlacementError("INSUFFICIENT_CAPACITY", **context)


def plan_table_placement(topology: HardwareTopology, tables: tuple[TableInventoryItem, ...],
                         constraints: PlacementConstraints) -> PlacementPlan:
    """Minimize total time, peak tier time, off-device bytes, then tier IDs in inventory order."""
    h, c, tables = topology, constraints, tuple(tables)
    if len(tables) > MAX_TABLES:
        raise PlacementError("TABLE_COUNT_EXCEEDS_EXACT_SOLVER_LIMIT", count=len(tables), limit=MAX_TABLES)
    if len({t.name for t in tables}) != len(tables):
        raise PlacementError("DUPLICATE_TABLE_NAME", tables=[t.name for t in tables])
    shared = h.is_uma is not False
    for t in tables:
        if t.staging_bytes is not None and t.staging_bytes < 2 * t.row_bytes:
            raise PlacementError("INVALID_STAGING_BUDGET", table=t.name, minimum=2 * t.row_bytes)
        if (t.tied_word_embeddings or t.is_ring_embedding) and t.explicit_tier not in (None, "auto", "device"):
            raise PlacementError("TIED_OR_RING_EMBED_OFFLOAD_REFUSED", table=t.name, tier=t.explicit_tier)
        if shared and t.explicit_tier == "pinned_host":
            raise PlacementError("UMA_PINNED_HOST_PROHIBITED", table=t.name)
    reserve = c.body_bytes + c.kv_bytes + c.device_safety_margin_bytes
    reserved = {"device": reserve, "pinned_host": 0 if shared else c.host_safety_margin_bytes}
    free = {t.tier_id: t.capacity_bytes for t in _tiers(h)}
    for key, required in reserved.items():
        if required > free[key]:
            raise PlacementError("INSUFFICIENT_CAPACITY", pool=key, required=required, available=free[key])
        free[key] -= required
    ladder, excluded = rank_candidate_tiers(h, c)

    def solve(items, policy, grow_budget=False):
        tiers = ladder if policy is c else rank_candidate_tiers(h, policy)[0]
        choices = [_options(t, tiers, free, shared, policy) for t in items]
        return _solve(items, choices, free, shared, policy.uma_bounce_budget_bytes, grow_budget=grow_budget)

    result = solve(tables, c)
    if result is None:
        _refuse(h, tables, c, free, excluded, solve)
    solution, (total, peak, offloaded, _), states = result
    budgets, stages = _split_staging(tables, solution, c, shared)
    assignments = tuple(TablePlacement(t.name, t.kind, o.tier.tier_id, o.tier.kind, o.tier.gather_mode, t.explicit_tier,
                                       t.table_bytes, o.charge, budget, stage, t.bytes_per_step, _number(o.cost),
                                       _route(t, o.tier, c.cudagraph_mode), o.tier.rate_source)
                        for t, o, budget, stage in zip(tables, solution, budgets, stages, strict=True))
    pools = {}
    for key, available in free.items():
        base = reserved.get(key, 0)
        charge = sum(a.pool_charge_bytes for a in assignments if a.tier_id == key)
        stage = sum(stages) if key == ("device" if shared else "pinned_host") else 0
        pools[key] = PoolUsage(available + base, base, charge, stage, base + charge + stage, available - charge - stage)
    usage = PoolUsageSummary(pools.pop("device"), pools.pop("pinned_host"), pools)
    transfer = sum(t._traffic / Fraction(str(o.tier.bandwidth_gb_s)) for t, o in zip(tables, solution))
    full_safe = all(o.tier.gather_mode in GRAPH_SAFE and _route(t, o.tier, "full") == "supported"
                    for t, o in zip(tables, solution))
    return PlacementPlan(assignments, ladder, excluded, usage, h.is_uma, c, c.cudagraph_mode, full_safe,
                         all(a.route_status == "supported" for a in assignments),
                         any(a.tier_kind == "slow" for a in assignments), _number(total), _number(peak), offloaded,
                         _number(sum(t._traffic for t in tables) / transfer) if transfer else 0.0, states)
