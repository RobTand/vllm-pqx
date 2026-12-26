"""Plan one rank's table placements from a snapshot. Planning never binds a table or changes serving policy."""

import math
import os
import re
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Literal

from . import tiering
from .spec_ext import require

LINK_EFFICIENCY = 0.88
KINDS = ("device", "pinned_host", "rdma", "nvme", "slow")
GRAPH_SAFE = ("resident_device", "uva_zero_copy")
MAX_TABLES = 16


class PlacementError(ValueError):
    def __init__(self, reason_code, **context):
        self.reason_code, self.context = reason_code, context
        super().__init__(f"{reason_code}: {context}")


def _counts(*values, minimum=0):
    require(all(type(n) is int and n >= minimum for n in values), f"expected integers >= {minimum}, got {values}")


def _flags(*values):
    require(all(type(x) is bool for x in values), f"expected booleans, got {values}")


def _rate(bandwidth, latency):
    require(all(type(x) in (int, float) and math.isfinite(x) for x in (bandwidth, latency))
            and bandwidth > 0 and latency >= 0, f"invalid rate or latency: {bandwidth}, {latency}")


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _storage(key, store):
    require(_name(key), "invalid storage ID")
    require(isinstance(store.existing_tables, frozenset) and all(map(_name, store.existing_tables)),
            "invalid existing table names")
    _counts(store.available_bytes)
    _rate(store.bandwidth_gb_s, store.latency_us)


@dataclass(frozen=True)
class NvmeMount:
    mount_id: str
    path: Path
    available_bytes: int
    bandwidth_gb_s: float = 1.2
    latency_us: float = 120.0
    verified_nvme: bool = True
    existing_tables: frozenset[str] = frozenset()

    def __post_init__(self):
        _storage(self.mount_id, self)
        require(isinstance(self.path, Path), "invalid NVMe path")
        _flags(self.verified_nvme)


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

    def __post_init__(self):
        _storage(self.mount_id, self)
        require(isinstance(self.path, Path), "invalid slow mount path")
        require(self.kind in ("disk", "nfs"), "invalid slow mount kind")


def classify_mount_storage(target, *, mountinfo="/proc/self/mountinfo", sysfs="/sys") -> tiering.Storage:
    """Keep the descriptor's mount identity. Require block evidence for the source and every physical member."""
    storage = tiering.storage_of(target, mountinfo=mountinfo, sysfs=sysfs)
    if storage.kind != "nvme":
        return storage
    source = storage.source
    block = Path(sysfs, "class/block", Path(source).resolve().name)
    if source.startswith("/dev/") and block.is_dir():
        leaves = tiering._physical_devices(sysfs, source)
        if leaves and all(Path(p).is_dir() and re.fullmatch(r"nvme\d+(?:c\d+)?n\d+(?:p\d+)?", Path(p).name)
                          for p in leaves):
            return storage
    return replace(storage, kind="disk")


def _available_bytes(path):
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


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
        for group, cls in ((self.rdma_endpoints, RdmaTierEndpoint), (self.nvme_mounts, NvmeMount),
                           (self.slow_mounts, SlowMount), (self.tier_metrics, tiering.TierMetrics)):
            require(isinstance(group, tuple) and all(isinstance(t, cls) for t in group), f"expected tuple of {cls.__name__}")
        mounts = self.nvme_mounts + self.slow_mounts
        require(len({m.mount_id for m in mounts}) == len({m.path for m in mounts}) == len(mounts), "duplicate mount")
        require(len({e.endpoint_id for e in self.rdma_endpoints}) == len(self.rdma_endpoints), "duplicate endpoint")
        require(len({m.tier_id for m in self.tier_metrics}) == len(self.tier_metrics), "duplicate tier metrics")

    @classmethod
    def from_host_topology(cls, host_topo: tiering.HostTopology, *, available_bytes_fn=_available_bytes,
                           classify_fn=classify_mount_storage, **options):
        """Use measured decimal MB/s and median latency. An exact tier ID takes precedence over a family metric."""
        h = host_topo
        metrics = {m.tier_id: m for m in h.tier_metrics}

        def measured(key, bandwidth="bandwidth_gb_s", latency="latency_us"):
            m = metrics.get(key) or metrics.get(key.partition(":")[0])
            return {} if m is None else {bandwidth: m.gather_32k_mbps / 1000, latency: m.gather_16_p50_us}

        def mount(i, path, nvme):
            try:
                storage = classify_fn(path)
                free = 0 if storage.read_only else available_bytes_fn(path)
            except OSError:
                storage, free = None, 0
            if nvme:
                return NvmeMount(str(i), path, free, verified_nvme=storage is not None and storage.kind == "nvme",
                                 **measured(f"nvme:{i}"))
            return SlowMount(f"nfs{i}", path, "nfs", free, **measured(f"nfs:{i}"))

        rdma, ep = (), h.rdma_store
        if ep is not None:
            rate = dict(bandwidth_gb_s=ep.bandwidth_gbps * LINK_EFFICIENCY / 8, latency_us=ep.rtt_us)
            rdma = (RdmaTierEndpoint(ep.name, ep.uri, ep.ramdisk_free_bytes, reachable=ep.reachable,
                                     transport_kind="rdma_mount" if ep.mount_root is not None else "ib_verbs",
                                     mount_root=ep.mount_root, expected_file_sha256=ep.expected_file_sha256,
                                     **(rate | measured(f"rdma:{ep.name}"))),)
        options.update(measured("device", "device_bandwidth_gb_s", "device_latency_us"))
        options.update(measured("pinned_host", "host_pcie_bandwidth_gb_s", "host_latency_us"))
        return cls(h.is_uma, h.device_free_bytes, h.device_total_bytes, host_free_bytes=h.host_free_bytes,
                   rdma_endpoints=rdma, tier_metrics=h.tier_metrics,
                   nvme_mounts=tuple(mount(i, p, True) for i, p in enumerate(h.nvme_roots)),
                   slow_mounts=tuple(mount(i, p, False) for i, p in enumerate(h.nfs_roots)), **options)


def detect_hardware_topology(*, nvme_roots=None, nfs_roots=(), probe_rdma=None, tier_metrics=(),
                             device=None, cuda_props_fn=None, cuda_mem_fn=None, is_mps_fn=None,
                             meminfo_path="/proc/meminfo", host_probe=tiering.detect_host_topology,
                             classify_fn=classify_mount_storage, **options) -> HardwareTopology:
    """Probe only configured stores. The backend probe imports torch on demand."""
    if nvme_roots is None:
        root = os.environ.get(tiering.NVME_ROOT_ENV)
        nvme_roots = (root,) if root else ()
    host = host_probe(device=device, cuda_props_fn=cuda_props_fn, cuda_mem_fn=cuda_mem_fn, is_mps_fn=is_mps_fn,
                      meminfo_path=meminfo_path, probe_rdma=probe_rdma, tier_metrics=tier_metrics,
                      nvme_roots=nvme_roots, nfs_roots=nfs_roots)
    ep = host.rdma_store
    if ep and ep.reachable and ep.mount_root is not None:
        try:
            storage = classify_fn(ep.mount_root)
            ep = replace(ep, reachable=storage.kind == "rdma",
                         ramdisk_free_bytes=0 if storage.read_only else ep.ramdisk_free_bytes)
        except OSError:
            ep = replace(ep, reachable=False)
        host = replace(host, rdma_store=ep)
    return HardwareTopology.from_host_topology(host, classify_fn=classify_fn, **options)


@dataclass(frozen=True)
class TableInventoryItem:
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

    def __post_init__(self):
        require(_name(self.name) and self.kind in ("embed_tokens", "ngram_embedding", "engram", "other"),
                "invalid table name or kind")
        _counts(self.rows, self.row_bytes, self.table_bytes, minimum=1)
        require(self.table_bytes >= self.rows * self.row_bytes, "table is smaller than its rows")
        _rate(self.rows_per_step, 0)
        _rate(self.access_frequency, 0)
        _flags(self.is_ring_embedding, self.tied_word_embeddings)
        require(self.explicit_tier is None or _name(self.explicit_tier), "invalid explicit tier")
        if self.staging_bytes is not None:
            _counts(self.staging_bytes)

    @property
    def bytes_per_step(self):
        return self.rows_per_step * self.row_bytes * self.access_frequency

    @property
    def _traffic(self):
        return Fraction(str(self.rows_per_step)) * self.row_bytes * Fraction(str(self.access_frequency))

    def pinned_slab_bytes(self, power_of_two=True):
        return tiering._pinned_alloc_bytes(self.table_bytes) if power_of_two else self.table_bytes


def _embed(rows, width, tp, include):
    _counts(tp, minimum=1)
    _flags(include)
    if not include:
        return ()
    require(rows % tp == 0, "uneven vocabulary shard")
    return (TableInventoryItem("embed_tokens", "embed_tokens", rows // tp, width, rows // tp * width, 1.0),)


def dsv41_table_inventory(*, engram_k: int | None = None, tp_size: int = 1, include_embed: bool = True
                          ) -> tuple[TableInventoryItem, ...]:
    embed = _embed(129_280, 10_240, tp_size, include_embed)
    require(24 % tp_size == 0, "uneven Engram head shard")
    require(engram_k is None or type(engram_k) is int and 1 <= engram_k <= 8, "invalid Engram rate")
    width = 264 if engram_k is None else 2 * (1 + 256 * engram_k // 16)
    return embed + tuple(TableInventoryItem(f"layers.{layer}.engram.embed_tokens", "engram", rows, width,
                                            rows * width, 24 / tp_size)
                         for layer, rows in ((1, 384_006_168), (14, 384_016_682)))


def qwen4_table_inventory(*, ple_k: int = 4, tp_size: int = 1, include_embed: bool = True
                         ) -> tuple[TableInventoryItem, ...]:
    embed = _embed(248_320, 4096, tp_size, include_embed)
    require(type(ple_k) is int and ple_k in (4, 8), "invalid PLE rate")
    rows, width = 160_003_584, 2 * (1 + 128 * ple_k // 16)
    return embed + (TableInventoryItem("model.language_model.ngram_embedding", "ngram_embedding",
                                        rows, width, rows * width, 16.0),)


@dataclass(frozen=True)
class PlacementConstraints:
    body_bytes: int = 0
    kv_bytes: int = 0
    device_safety_margin_bytes: int = 1 << 30
    host_safety_margin_bytes: int = 1 << 30
    cudagraph_mode: Literal["full", "breakable_piecewise", "eager"] = "breakable_piecewise"
    uma_bounce_budget_bytes: int = 16 << 20
    discrete_staging_bytes_per_table: int = 16 << 20
    allow_slow_storage: bool = False
    pinned_power_of_two: bool = True

    def __post_init__(self):
        _counts(self.body_bytes, self.kv_bytes, self.device_safety_margin_bytes, self.host_safety_margin_bytes,
                self.uma_bounce_budget_bytes, self.discrete_staging_bytes_per_table)
        _flags(self.allow_slow_storage, self.pinned_power_of_two)
        require(self.cudagraph_mode in ("full", "breakable_piecewise", "eager"), "invalid graph mode")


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


@dataclass(frozen=True)
class ExcludedTier:
    tier_id: str
    reason_code: str
    reason: str


def _tiers(h):
    yield TierCandidate("device", "device", "resident_device", h.device_bandwidth_gb_s, h.device_latency_us,
                        h.device_free_bytes)
    yield TierCandidate("pinned_host", "pinned_host", "uva_zero_copy" if h.uva_supported else "staged_host",
                        h.host_pcie_bandwidth_gb_s, h.host_latency_us, h.host_free_bytes if h.is_uma is False else 0)
    for e in h.rdma_endpoints:
        yield TierCandidate(f"rdma:{e.endpoint_id}", "rdma", "staged_rdma", e.bandwidth_gb_s, e.latency_us,
                            e.available_bytes, e.uri, e.transport_kind, tuple(sorted(e.existing_tables)))
    for m in h.nvme_mounts + h.slow_mounts:
        verified = isinstance(m, NvmeMount) and m.verified_nvme
        kind = "nvme" if verified else "slow"
        source = m.kind if isinstance(m, SlowMount) else ("nvme" if verified else "unverified_nvme")
        yield TierCandidate(f"{kind}:{m.mount_id}", kind, f"staged_{kind}", m.bandwidth_gb_s, m.latency_us,
                            m.available_bytes, str(m.path), source, tuple(sorted(m.existing_tables)))


def rank_candidate_tiers(topology: HardwareTopology, constraints=PlacementConstraints()
                         ) -> tuple[tuple[TierCandidate, ...], tuple[ExcludedTier, ...]]:
    """Return the eligible ladder and all exclusions. Capacity for a particular table is a solver constraint."""
    h, c = topology, constraints
    excluded, eligible = [], []
    if not h.rdma_endpoints:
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
    staging_bytes: int
    bytes_per_step: float
    step_transfer_time_us: float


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


def _options(item, ladder, free, shared, c):
    pin = item.explicit_tier
    if item.tied_word_embeddings or item.is_ring_embedding:
        if pin not in (None, "auto", "device"):
            raise PlacementError("TIED_OR_RING_EMBED_OFFLOAD_REFUSED", table=item.name, tier=pin)
        pin = "device"
    if shared and pin == "pinned_host":
        raise PlacementError("UMA_PINNED_HOST_PROHIBITED", table=item.name)
    frequency, traffic = Fraction(str(item.access_frequency)), item._traffic
    options = []
    for t in ladder:
        if pin not in (None, "auto", t.kind, t.tier_id):
            continue
        charge, stage = item.table_bytes, 0
        if t.kind == "pinned_host":
            charge = item.pinned_slab_bytes(c.pinned_power_of_two)
        elif t.kind != "device":
            if item.name in t.existing_tables:
                charge = 0
            stage = item.staging_bytes
            if stage is None:
                stage = 2 * item.row_bytes if shared else c.discrete_staging_bytes_per_table
            if stage < 2 * item.row_bytes:
                continue
            if not shared and c.pinned_power_of_two:
                stage = tiering._pinned_alloc_bytes(stage)
        if charge > free[t.tier_id]:
            continue
        cost = frequency * Fraction(str(t.latency_us)) + traffic / (1000 * Fraction(str(t.bandwidth_gb_s)))
        options.append(_Option(t, cost, charge, stage))
    return sorted(options, key=lambda o: (o.cost, o.tier.tier_id))


def _solve(tables, choices, free, shared, budget):
    # Sum independent minima. A tie in total time can still improve the maximum load or the canonical placement.
    lower = [Fraction(0)] * (len(tables) + 1)
    for i in reversed(range(len(tables))):
        if not choices[i]:
            return None
        lower[i] = lower[i + 1] + choices[i][0].cost
    loads = dict.fromkeys(free, Fraction(0))
    best = solution = None
    states, path = 0, []

    def visit(i, total, peak, offloaded, staging, split):
        nonlocal best, solution, states
        states += 1
        if states > 1_000_000:
            raise PlacementError("SEARCH_STATE_LIMIT_EXCEEDED", states=states)
        if best and (total + lower[i], peak, offloaded) > best[:3]:
            return
        if i == len(tables):
            key = total, peak, offloaded, tuple(o.tier.tier_id for o in path)
            if best is None or key < best:
                best, solution = key, tuple(path)
            return
        for opt in choices[i]:
            key = opt.tier.tier_id
            if opt.charge > free[key]:
                continue
            stage = staging + opt.staging
            divide = split or (opt.staging > 0 and tables[i].staging_bytes is None)
            free[key] -= opt.charge
            if shared:
                fits = stage <= budget and (budget if divide else stage) <= free["device"]
            else:
                fits = stage <= free["pinned_host"]
            if fits:
                path.append(opt)
                loads[key] += opt.cost
                visit(i + 1, total + opt.cost, max(peak, loads[key]),
                      offloaded + (0 if key == "device" else tables[i].table_bytes), stage, divide)
                loads[key] -= opt.cost
                path.pop()
            free[key] += opt.charge

    visit(0, Fraction(0), Fraction(0), 0, 0, False)
    return None if best is None else (solution, best, states)


def _split_staging(tables, solution, budget):
    """Split by traffic after fixed overrides. Satisfy the largest two-row minimum per unit of traffic first."""
    amounts = [o.staging for o in solution]
    weights = {i: t._traffic for i, t in enumerate(tables) if amounts[i] and t.staging_bytes is None}
    left = budget - sum(size for i, size in enumerate(amounts) if i not in weights)
    total = sum(weights.values())
    for i in sorted(weights, key=lambda j: amounts[j] / weights[j], reverse=True):
        amounts[i] = max(amounts[i], left * weights[i] // total)
        left, total = left - amounts[i], total - weights[i]
    return amounts


def plan_table_placement(topology: HardwareTopology, tables: tuple[TableInventoryItem, ...],
                         constraints: PlacementConstraints = PlacementConstraints()) -> PlacementPlan:
    """Minimize total time, peak tier time, off-device bytes, then tier IDs in inventory order."""
    h, c, tables = topology, constraints, tuple(tables)
    if len(tables) > MAX_TABLES:
        raise PlacementError("TABLE_COUNT_EXCEEDS_EXACT_SOLVER_LIMIT", count=len(tables), limit=MAX_TABLES)
    if len({t.name for t in tables}) != len(tables):
        raise PlacementError("DUPLICATE_TABLE_NAME", tables=[t.name for t in tables])
    shared = h.is_uma is not False
    reserve = c.body_bytes + c.kv_bytes + c.device_safety_margin_bytes
    reserved = {"device": reserve, "pinned_host": 0 if shared else c.host_safety_margin_bytes}
    free = {t.tier_id: t.capacity_bytes for t in _tiers(h)}
    for key, required in reserved.items():
        if required > free[key]:
            raise PlacementError("INSUFFICIENT_CAPACITY", pool=key, required=required, available=free[key])
        free[key] -= required
    ladder, excluded = rank_candidate_tiers(h, c)

    def solve(tiers):
        choices = [_options(t, tiers, free, shared, c) for t in tables]
        return _solve(tables, choices, free, shared, c.uma_bounce_budget_bytes)

    result = solve(ladder)
    if result is None:
        pins = {t.name: t.explicit_tier for t in tables if t.explicit_tier not in (None, "auto")}
        reason = "EXPLICIT_TIER_INFEASIBLE" if pins else "INSUFFICIENT_CAPACITY"
        if c.cudagraph_mode == "full":
            reason = "CUDAGRAPH_FULL_INFEASIBLE"
        elif any(e.reason_code == "slow_storage_refused" for e in excluded):
            relaxed, _ = rank_candidate_tiers(h, replace(c, allow_slow_storage=True))
            if solve(relaxed):
                reason = "SLOW_STORAGE_REFUSED"
        raise PlacementError(reason, pins=pins, free_bytes=free, table_bytes={t.name: t.table_bytes for t in tables},
                             exclusions={e.tier_id: e.reason_code for e in excluded})
    solution, (total, peak, offloaded, _), states = result
    stages = _split_staging(tables, solution, c.uma_bounce_budget_bytes) if shared else [o.staging for o in solution]
    assignments = tuple(TablePlacement(t.name, t.kind, o.tier.tier_id, o.tier.kind, o.tier.gather_mode, t.explicit_tier,
                                       t.table_bytes, o.charge, stage, t.bytes_per_step, float(o.cost))
                        for t, o, stage in zip(tables, solution, stages, strict=True))
    pools = {}
    for key, available in free.items():
        base = reserved.get(key, 0)
        charge = sum(a.pool_charge_bytes for a in assignments if a.tier_id == key)
        stage = sum(stages) if key == ("device" if shared else "pinned_host") else 0
        pools[key] = PoolUsage(available + base, base, charge, stage, base + charge + stage, available - charge - stage)
    usage = PoolUsageSummary(pools.pop("device"), pools.pop("pinned_host"), pools)
    # Traffic-weighted harmonic mean of link rates. Latency is in the two time estimates.
    transfer = sum(t.bytes_per_step / o.tier.bandwidth_gb_s for t, o in zip(tables, solution))
    return PlacementPlan(assignments, ladder, excluded, usage, h.is_uma, c, c.cudagraph_mode,
                         all(a.gather_mode in GRAPH_SAFE for a in assignments),
                         any(a.tier_kind == "slow" for a in assignments), float(total), float(peak), offloaded,
                         sum(t.bytes_per_step for t in tables) / transfer if transfer else 0.0, states)
