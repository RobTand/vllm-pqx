"""CPU contracts for per-rank placement. RowTable tests allocate CPU slabs only."""

import json
import os
import random
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_pqx import spec_ext, tier_planner, tiering
from vllm_pqx.tier_planner import (
    HardwareTopology, NvmeMount, PlacementConstraints, PlacementError, RdmaTierEndpoint, SlowMount,
    TableInventoryItem, classify_mount_storage, detect_hardware_topology, dsv41_table_inventory,
    plan_table_placement, qwen4_table_inventory, rank_candidate_tiers, route_status_for, row_table_inverse_bytes,
    row_table_staging_bytes,
)

GIB = 1 << 30
MIB = 1 << 20
IB = RdmaTierEndpoint("ram", "rdma://ramdisk-host:18515", 240 * GIB)
DRIVES = (NvmeMount("0", Path("/nvme0"), 240 * GIB), NvmeMount("1", Path("/nvme1"), 240 * GIB))
SMALL = PlacementConstraints(0, 0, device_safety_margin_bytes=0, host_safety_margin_bytes=0, pinned_power_of_two=False,
                             uma_bounce_budget_bytes=512, discrete_staging_bytes_per_table=512)
COLD = TableInventoryItem("cold", "other", 64, 64, 4096, 1.0)
HOT = replace(COLD, name="hot", rows_per_step=32)


def ids(plan):
    return tuple(a.tier_id for a in plan.assignments)


def refused(reason, topology, tables, constraints=SMALL):
    with pytest.raises(PlacementError) as exc:
        plan_table_placement(topology, tables, constraints)
    assert exc.value.reason_code == reason
    assert json.loads(json.dumps(exc.value.context))
    return exc.value.context


def test_cold_import():
    code = """
import sys
blocked = {'torch', 'vllm', 'pqx_ext', 'numpy', 'jsonschema', 'zstandard', 'safetensors'}
class Block:
    def find_spec(self, name, *args):
        assert name.split('.')[0] not in blocked, name
sys.meta_path.insert(0, Block())
from vllm_pqx.tier_planner import *
plan = plan_table_placement(HardwareTopology(None, 32 << 30), qwen4_table_inventory(), PlacementConstraints(0, 0))
assert plan.all_tables_cudagraph_full_safe
assert blocked.isdisjoint(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-S", "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})


@pytest.mark.parametrize("bad", [True, False, 1.0, -1, "1"])
def test_integer_byte_counts(bad):
    for obj, fields in (
        (HardwareTopology(False, 1), ("device_free_bytes", "device_total_bytes", "host_free_bytes")),
        (DRIVES[0], ("available_bytes",)), (IB, ("available_bytes",)),
        (SlowMount("s", Path("/data"), "disk", 10), ("available_bytes",)),
        (COLD, ("rows", "row_bytes", "table_bytes", "staging_bytes", "max_inverse_rows", "inverse_slabs")),
        (SMALL, ("body_bytes", "kv_bytes", "device_safety_margin_bytes", "host_safety_margin_bytes",
                 "uma_bounce_budget_bytes", "discrete_staging_bytes_per_table")),
    ):
        for field in fields:
            with pytest.raises(ValueError):
                replace(obj, **{field: bad})


@pytest.mark.parametrize("bad", [0, -1, True, float("nan"), float("inf"), -float("inf")])
def test_rates_and_latencies(bad):
    h = HardwareTopology(False, 1)
    for obj, fields in ((h, ("device_bandwidth_gb_s", "host_pcie_bandwidth_gb_s")),
                        (IB, ("bandwidth_gb_s",)), (DRIVES[0], ("bandwidth_gb_s",)),
                        (COLD, ("rows_per_step", "access_frequency"))):
        for field in fields:
            with pytest.raises(ValueError):
                replace(obj, **{field: bad})
    if bad != 0:
        with pytest.raises(ValueError):
            replace(h, device_latency_us=bad)
        with pytest.raises(ValueError):
            replace(IB, latency_us=bad)


def test_invalid_snapshot_and_inventory():
    h = HardwareTopology(False, 8, nvme_mounts=DRIVES)
    for change in (dict(is_uma=0), dict(uva_supported=1), dict(device_total_bytes=7),
                   dict(rdma_endpoints=(IB, IB)), dict(nvme_mounts=(DRIVES[0], replace(DRIVES[1], mount_id="0"))),
                   dict(slow_mounts=(SlowMount("0", Path("/store"), "nfs", 4),))):
        with pytest.raises(ValueError):
            replace(h, **change)
    for change in (dict(table_bytes=4095), dict(rows=0), dict(kind="unknown"), dict(name=""), dict(is_ring_embedding=1)):
        with pytest.raises(ValueError):
            replace(COLD, **change)
    with pytest.raises(ValueError):
        replace(SMALL, cudagraph_mode="partial")
    with pytest.raises(ValueError):
        replace(IB, transport_kind="tcp")
    refused("DUPLICATE_TABLE_NAME", h, (COLD, COLD))
    refused("TABLE_COUNT_EXCEEDS_EXACT_SOLVER_LIMIT", h, tuple(replace(COLD, name=str(i)) for i in range(17)))
    for opts in (dict(tp_size=True), dict(tp_size=5, include_embed=False), dict(engram_k=9), dict(engram_k=True)):
        with pytest.raises(ValueError):
            dsv41_table_inventory(**opts)
    for opts in (dict(tp_size=0), dict(tp_size=3), dict(ple_k=5)):
        with pytest.raises(ValueError):
            qwen4_table_inventory(**opts)


def test_mount_requires_real_block_devices_for_all_members(tmp_path, monkeypatch):
    table, blocks = tmp_path / "mountinfo", tmp_path / "class/block"
    for name in ("nvme0n1p1", "nvme1n1", "dm-3", "sdb1", "nvme", "nvme-models"):
        (blocks / name).mkdir(parents=True)
    slaves = blocks / "dm-3/slaves"
    slaves.mkdir()
    (slaves / "nvme0n1p1").symlink_to(blocks / "nvme0n1p1")
    monkeypatch.setattr(tiering, "mount_id", lambda fd: 42)

    def kind(source, fs="ext4", opts="rw"):
        table.write_text("41 1 0:1 / /data rw - tmpfs tmpfs rw\n"
                         f"42 1 0:2 / /data ro - {fs} {source} {opts}\n")
        found = classify_mount_storage(tmp_path, mountinfo=table, sysfs=tmp_path)
        assert (found.mount, found.read_only, found.source) == ("/data", True, source)
        return found.kind

    assert kind("/dev/nvme0n1p1") == kind("/dev/dm-3") == "nvme"
    (slaves / "sdb1").symlink_to(blocks / "sdb1")
    assert kind("/dev/dm-3") == "disk"
    pool = tmp_path / "fs/btrfs/a/devices"
    pool.mkdir(parents=True)
    for name in ("nvme0n1p1", "nvme1n1"):
        (pool / name).symlink_to(blocks / name)
    assert kind("/dev/nvme1n1", "btrfs") == "nvme"
    (pool / "sdb1").symlink_to(blocks / "sdb1")
    assert kind("/dev/nvme1n1", "btrfs") == "disk"
    (blocks / "nvme9n1").touch()
    for source, fs in (("tank/nvme", "zfs"), ("nvme-models", "virtiofs"), ("host:/srv/nvme", "fuse.sshfs"),
                       ("tank/nvme1n1", "zfs"), ("/dev/nvme8n1", "ext4"), ("/dev/nvme9n1", "ext4")):
        assert kind(source, fs) == "disk"
    assert kind("host:/store", "nfs4") == "nfs"
    assert kind("host:/store", "nfs4", "ro,proto=rdma") == "rdma"
    assert kind("tmpfs", "tmpfs") == "ram"


def test_nvme_evidence_is_required_independently(tmp_path, monkeypatch):
    blocks = tmp_path / "class/block"
    for name in ("dm-3", "nvme0n1", "nvme-models"):
        (blocks / name).mkdir(parents=True)

    def kind(source, *names):
        mount = tiering.Storage("nvme", "/data", "ext4", source, False)
        monkeypatch.setattr(tiering, "storage_of", lambda *a, **kw: mount)
        monkeypatch.setattr(tiering, "_physical_devices", lambda *a: [blocks / n for n in names])
        return classify_mount_storage("/data", sysfs=tmp_path).kind

    assert kind("/dev/dm-3", "nvme0n1") == "nvme"
    assert kind("pool/dm-3", "nvme0n1") == "disk"
    assert kind("/dev/dm-8", "nvme0n1") == "disk"
    assert kind("/dev/dm-3") == "disk"
    assert kind("/dev/dm-3", "nvme0n1", "nvme1n1") == "disk"
    assert kind("/dev/dm-3", "nvme0n1", "nvme-models") == "disk"


def test_topology_bridge_preserves_transport_and_per_mount_metrics():
    ep = tiering.RdmaEndpoint("ram", IB.uri, 777, mount_root=Path("/store/rdma"), expected_file_sha256="a" * 64)
    paths = (Path("/nvme0"), Path("/nvme1"), Path("/data/models"))
    host = tiering.HostTopology(False, 111, 222, ep, paths[:2], paths[2:], device_total_bytes=333)

    def convert(h):
        return HardwareTopology.from_host_topology(
            h, available_bytes_fn=dict(zip(paths, (100, 200, 300))).__getitem__,
            stat_dev_fn=lambda p: p.name, classify_fn=lambda p: tiering.Storage(
                "rdma" if p == ep.mount_root else "nfs" if p == paths[2] else "nvme", str(p), "", "", False))

    h = convert(host)
    assert (h.is_uma, h.device_free_bytes, h.host_free_bytes, h.device_total_bytes) == (False, 111, 222, 333)
    endpoint, = h.rdma_endpoints
    assert (endpoint.transport_kind, endpoint.rate_source, endpoint.mount_root, endpoint.available_bytes,
            endpoint.expected_file_sha256) == ("rdma_mount", "unmeasured", ep.mount_root, 777, "a" * 64)
    assert ("rdma:ram", "rdma_unmeasured") in {(x.tier_id, x.reason_code) for x in rank_candidate_tiers(h)[1]}
    assert [m.available_bytes for m in h.nvme_mounts] == [100, 200]
    assert h.slow_mounts == (SlowMount("nfs0", paths[2], "nfs", 300, pool_key="dev:models"),)
    metrics = tuple(tiering.TierMetrics(k, i, 90, i * 1250) for i, k in enumerate(
        ("nvme:1", "nvme", "nfs:0", "rdma:ram", "pinned_host", "device"), 1))
    h = convert(replace(host, tier_metrics=metrics))
    assert h.tier_metrics == metrics
    eligible, excluded = rank_candidate_tiers(h, replace(SMALL, allow_slow_storage=True))
    assert not excluded and all(t.rate_source == "measured" for t in eligible)
    assert [(t.tier_id, t.bandwidth_gb_s, t.latency_us) for t in eligible] == [
        ("device", 7.5, 6), ("pinned_host", 6.25, 5), ("rdma:ram", 5, 4),
        ("slow:nfs0", 3.75, 3), ("nvme:0", 2.5, 2), ("nvme:1", 1.25, 1)]


@pytest.mark.parametrize("flag,free", [(True, 65536), (False, 8192), (None, 8192)])
def test_dynamic_probes(tmp_path, monkeypatch, flag, free):
    info = tmp_path / "meminfo"
    info.write_text("MemAvailable: 64 kB\n")
    monkeypatch.setenv(tiering.NVME_ROOT_ENV, "/nvme0")
    ep = tiering.RdmaEndpoint("store", IB.uri, 121, mount_root=Path("/store/rdma"))
    probes = dict(device="cuda:0", cuda_mem_fn=lambda d: (8192, 65536),
                  cuda_props_fn=lambda d: SimpleNamespace(is_integrated=flag), meminfo_path=info,
                  probe_rdma=lambda: ep, available_bytes_fn=lambda p: 99, stat_dev_fn=lambda p: p.name)
    h = detect_hardware_topology(**probes, classify_fn=lambda p: tiering.Storage(
        "rdma" if p == ep.mount_root else "nvme", str(p), "", "", False))
    assert h.is_uma is flag and (h.host_free_bytes, h.device_free_bytes) == (65536, free)
    assert h.nvme_mounts == (NvmeMount("0", Path("/nvme0"), 99, pool_key="dev:nvme0"),)
    assert h.rdma_endpoints[0].reachable
    wrong = detect_hardware_topology(**probes, classify_fn=lambda p: tiering.Storage("disk", str(p), "", "", False))
    assert not wrong.nvme_mounts and wrong.slow_mounts[0].kind == "disk" and not wrong.rdma_endpoints[0].reachable
    mirror = detect_hardware_topology(**probes, classify_fn=lambda p: tiering.Storage(
        "rdma" if p == ep.mount_root else "nvme", str(p), "", "", True))
    assert mirror.nvme_mounts[0].available_bytes == mirror.rdma_endpoints[0].available_bytes == 0
    assert mirror.rdma_endpoints[0].reachable


@pytest.mark.parametrize("uma,code", [(True, "uma_anti_spill_prohibited"), (None, "unknown_uma_anti_spill_prohibited")])
def test_shared_pool_cannot_spill_to_host(uma, code):
    h = HardwareTopology(uma, 512, host_free_bytes=128 * GIB, nvme_mounts=DRIVES)
    plan = plan_table_placement(h, (COLD, HOT), SMALL)
    assert ids(plan) == ("nvme:0", "nvme:1")
    assert {e.tier_id: e.reason_code for e in plan.excluded_tiers} == {"pinned_host": code, "rdma": "rdma_absent"}
    assert plan.pool_usage.pinned_host.used_bytes == 0
    assert plan.pool_usage.device.staging_bytes == 512 and plan.pool_usage.device.headroom_bytes == 0
    cold, hot = plan.assignments
    assert (cold.staging_bytes, hot.staging_bytes) == (128, 384)
    proportional = plan_table_placement(h, (COLD, replace(HOT, rows_per_step=1, access_frequency=3)), SMALL)
    assert [a.staging_bytes for a in proportional.assignments] == [128, 384]
    refused("UMA_PINNED_HOST_PROHIBITED", h, (replace(COLD, explicit_tier="pinned_host"),))
    refused("INSUFFICIENT_CAPACITY", replace(h, device_free_bytes=511), (COLD, HOT))
    refused("INVALID_STAGING_BUDGET", h, (COLD, HOT), replace(SMALL, uma_bounce_budget_bytes=255))
    refused("INSUFFICIENT_CAPACITY", replace(h, nvme_mounts=()), (HOT,))
    exact = plan_table_placement(h, (replace(COLD, staging_bytes=384), HOT), SMALL)
    assert [a.staging_bytes for a in exact.assignments] == [384, 128]
    refused("INSUFFICIENT_CAPACITY", h, (replace(COLD, staging_bytes=512), HOT))


def test_ranking_respects_bandwidth_latency_kind_and_id():
    h = HardwareTopology(False, 1, host_free_bytes=100, rdma_endpoints=(IB,), nvme_mounts=DRIVES[::-1])
    def ladder(topology):
        return [t.tier_id for t in rank_candidate_tiers(topology, SMALL)[0]]

    assert ladder(h) == ["device", "pinned_host", "rdma:ram", "nvme:0", "nvme:1"]
    assert ladder(replace(h, is_uma=True)) == ["device", "rdma:ram", "nvme:0", "nvme:1"]
    assert ladder(replace(h, device_bandwidth_gb_s=1))[-1] == "device"
    assert ladder(replace(h, host_pcie_bandwidth_gb_s=3.5))[1:3] == ["rdma:ram", "pinned_host"]
    tie = replace(h, host_pcie_bandwidth_gb_s=11, host_latency_us=4)
    assert ladder(tie)[1:3] == ["pinned_host", "rdma:ram"]
    assert ladder(replace(tie, host_latency_us=5))[1:3] == ["rdma:ram", "pinned_host"]
    assert ladder(replace(h, nvme_mounts=(replace(DRIVES[0], bandwidth_gb_s=12),)))[2] == "nvme:0"


def test_narrow_pcie_loses_large_gathers_but_wins_small_reads_on_latency():
    h = HardwareTopology(False, 0, host_free_bytes=GIB, rdma_endpoints=(IB,), nvme_mounts=DRIVES)
    large = replace(COLD, name="large", rows=1024, table_bytes=65536, rows_per_step=512)
    assert ids(plan_table_placement(h, (COLD, large), SMALL)) == ("pinned_host", "pinned_host")
    plan = plan_table_placement(replace(h, host_pcie_bandwidth_gb_s=3.5), (COLD, large), SMALL)
    assert ids(plan) == ("pinned_host", "rdma:ram")
    assert plan.by_name["large"].step_transfer_time_us == pytest.approx(4 + 32768 / 11000)
    assert plan.weighted_effective_bandwidth_gb_s == pytest.approx(32832 / (64 / 3.5 + 32768 / 11))


@pytest.mark.parametrize("k,width,l1,l14", [(None, 264, 101_377_628_352, 101_380_404_048),
                                            (4, 130, 49_920_801_840, 49_922_168_660)])
def test_single_spark_engram_balance_and_capacity(k, width, l1, l14):
    tables = dsv41_table_inventory(engram_k=k)
    assert [(t.name, t.rows, t.row_bytes, t.table_bytes, t.rows_per_step) for t in tables] == [
        ("embed_tokens", 129_280, 10_240, 1_323_827_200, 1),
        ("layers.1.engram.embed_tokens", 384_006_168, width, l1, 24),
        ("layers.14.engram.embed_tokens", 384_016_682, width, l14, 24)]
    h = HardwareTopology(True, 128_000_000_000, host_free_bytes=128_000_000_000, nvme_mounts=DRIVES)
    c = PlacementConstraints(body_bytes=73_871_279_808, kv_bytes=8 * GIB)
    plan = plan_table_placement(h, tables, c)
    assert ids(plan) == ("device", "nvme:0", "nvme:1")
    assert [a.gather_mode for a in plan.assignments] == ["resident_device", "staged_nvme", "staged_nvme"]
    per_table = 4_325_376 if k is None else 8 * MIB
    assert plan.pool_usage.device.used_bytes == 73_871_279_808 + 9 * GIB + 1_323_827_200 + 2 * per_table
    assert plan.pool_usage.pinned_host.used_bytes == 0
    assert plan.pool_usage.storage["nvme:0"].used_bytes == l1
    assert plan.pool_usage.storage["nvme:1"].used_bytes == l14
    assert plan.offloaded_bytes == l1 + l14 and not plan.all_tables_cudagraph_full_safe
    assert [a.staging_bytes for a in plan.assignments] == [0, per_table, per_table]
    single = plan_table_placement(replace(h, nvme_mounts=DRIVES[:1]), tables, c)
    assert single.total_step_transfer_time_us == plan.total_step_transfer_time_us
    assert single.max_shared_tier_time_us == 2 * plan.max_shared_tier_time_us
    assert plan.max_shared_tier_time_us == pytest.approx(120 + 24 * width / 1200)
    tight = replace(h, device_free_bytes=c.body_bytes + 9 * GIB + 16 * MIB)
    assert {a.tier_kind for a in plan_table_placement(tight, tables, c).assignments} == {"nvme"}
    refused("CUDAGRAPH_FULL_INFEASIBLE", h, tables, replace(c, cudagraph_mode="full"))
    # The smaller drive cannot take L14. The canonical ID order must yield to capacity.
    mounts = (replace(DRIVES[0], available_bytes=l14), replace(DRIVES[1], available_bytes=l1))
    assert ids(plan_table_placement(replace(h, nvme_mounts=mounts), tables, c)) == ("device", "nvme:1", "nvme:0")
    short = replace(h, nvme_mounts=tuple(replace(m, available_bytes=l1) for m in mounts))
    refused("INSUFFICIENT_CAPACITY", short, tables, c)


@pytest.mark.parametrize("k,width", [(None, 264), (4, 130)])
def test_two_sparks_each_rank_uses_remote_ram_before_nvme(k, width):
    tables = dsv41_table_inventory(engram_k=k, tp_size=2)
    assert tables[0].table_bytes == 661_913_600
    assert [t.rows_per_step for t in tables] == [1, 12, 12]
    assert tables[1:] == dsv41_table_inventory(engram_k=k, tp_size=2, include_embed=False)
    h = HardwareTopology(True, 128_000_000_000, rdma_endpoints=(IB,), nvme_mounts=DRIVES[:1])
    c = PlacementConstraints(body_bytes=71_585_399_232, kv_bytes=8 * GIB)
    plan = plan_table_placement(h, tables, c)
    assert ids(plan) == ("device", "rdma:ram", "rdma:ram")
    assert [a.gather_mode for a in plan.assignments] == ["resident_device", "staged_rdma", "staged_rdma"]
    assert plan.pool_usage.pinned_host.used_bytes == 0
    assert plan.pool_usage.device.staging_bytes == (8_650_752 if k is None else 16 * MIB)
    assert plan.max_shared_tier_time_us == pytest.approx(2 * (4 + 12 * width / 11000))
    assert plan.total_step_transfer_time_us == pytest.approx(0.5 + 10240 / 273000 + plan.max_shared_tier_time_us)
    assert plan.eligible_tier_ladder[1].location == IB.uri
    for endpoints, code in (((), "rdma_absent"), ((replace(IB, reachable=False),), "rdma_unreachable")):
        local = plan_table_placement(replace(h, rdma_endpoints=endpoints), tables, c)
        assert ids(local) == ("device", "nvme:0", "nvme:0")
        assert code in {x.reason_code for x in local.excluded_tiers}
    second = replace(IB, endpoint_id="aux", uri="rdma://second-store")
    balanced = plan_table_placement(replace(h, rdma_endpoints=(IB, second)), tables, c)
    assert ids(balanced) == ("device", "rdma:aux", "rdma:ram")
    assert balanced.max_shared_tier_time_us == plan.max_shared_tier_time_us / 2


@pytest.mark.parametrize("k,ple_bytes,slab", [(4, 10_560_236_544, 16 * GIB), (8, 20_800_465_920, 32 * GIB)])
def test_qwen4_discrete_uva_and_host_slab_limits(k, ple_bytes, slab):
    embed, ple = qwen4_table_inventory(ple_k=k)
    assert (embed.rows, embed.row_bytes, embed.table_bytes) == (248_320, 4096, 1_017_118_720)
    with pytest.raises(ValueError, match="Qwen4 PLE requires TP=1"):
        qwen4_table_inventory(tp_size=2)
    assert (ple.name, ple.rows, ple.rows_per_step) == (spec_ext.PLE_SIDECAR_OWNER, 160_003_584, 16)
    assert ple.table_bytes == ple_bytes and ple.pinned_slab_bytes() == slab
    assert ple.pinned_slab_bytes(False) == ple_bytes
    h = HardwareTopology(False, 16 * GIB, host_free_bytes=64 * GIB, rdma_endpoints=(IB,), nvme_mounts=DRIVES)
    c = PlacementConstraints(body_bytes=14 * GIB, kv_bytes=GIB, cudagraph_mode="full")
    plan = plan_table_placement(h, (embed, ple), c)
    assert ids(plan) == ("pinned_host", "pinned_host")
    assert {a.gather_mode for a in plan.assignments} == {"uva_zero_copy"}
    assert plan.pool_usage.device.table_bytes == plan.pool_usage.device.staging_bytes == 0
    assert plan.pool_usage.pinned_host.used_bytes == slab + 2 * GIB
    assert plan.pool_usage.pinned_host.headroom_bytes == 62 * GIB - slab
    assert plan.all_tables_cudagraph_full_safe
    assert {x.reason_code for x in plan.excluded_tiers} == {"cudagraph_full_incompatible"}
    no_uva = replace(h, uva_supported=False)
    refused("CUDAGRAPH_FULL_INFEASIBLE", no_uva, (embed, ple), c)
    eager = replace(c, cudagraph_mode="eager")
    staged = plan_table_placement(no_uva, (embed, ple), eager)
    assert {a.gather_mode for a in staged.assignments} == {"staged_host"} and not staged.all_tables_cudagraph_full_safe
    small = replace(h, host_free_bytes=26 * GIB)
    fit = plan_table_placement(small, (ple,), eager)
    assert ids(fit) == (("pinned_host",) if k == 4 else ("rdma:ram",))
    if k == 8:
        refused("EXPLICIT_TIER_INFEASIBLE", small, (replace(ple, explicit_tier="pinned_host"),), eager)
        unrounded = plan_table_placement(small, (ple,), replace(eager, pinned_power_of_two=False))
        assert unrounded.pool_usage.pinned_host.table_bytes == ple_bytes


@pytest.mark.parametrize("k", [None, 4])
@pytest.mark.parametrize("endpoints,tier", [((IB,), "rdma:ram"), ((), "nvme:0")])
def test_discrete_24_gib_engram_spill(k, endpoints, tier):
    h = HardwareTopology(False, 24 * GIB, host_free_bytes=60 * GIB, rdma_endpoints=endpoints, nvme_mounts=DRIVES[:1])
    c = PlacementConstraints(body_bytes=12 * GIB, kv_bytes=2 * GIB)
    tables = dsv41_table_inventory(engram_k=k)
    assert [t.pinned_slab_bytes() for t in tables] == [2 * GIB] + [128 * GIB if k is None else 64 * GIB] * 2
    stage = 34_603_008 if k is None else 32 * MIB
    for free in (60 * GIB, 64 * GIB):
        plan = plan_table_placement(replace(h, host_free_bytes=free), tables, c)
        assert ids(plan) == ("device", tier, tier)
        assert plan.pool_usage.pinned_host.used_bytes == GIB + stage
    tight = plan_table_placement(h, tables, replace(c, kv_bytes=11 * GIB))
    assert ids(tight) == ("pinned_host", tier, tier)
    assert tight.assignments[0].gather_mode == "uva_zero_copy"
    assert tight.pool_usage.pinned_host.used_bytes == 3 * GIB + stage
    refused("EXPLICIT_TIER_INFEASIBLE", h, (replace(tables[1], explicit_tier="pinned_host"),), c)


def test_host_staging_and_resident_slabs_compete_for_the_same_bytes():
    h = HardwareTopology(False, 0, host_free_bytes=12_292, nvme_mounts=DRIVES)
    c = replace(SMALL, host_safety_margin_bytes=4, pinned_power_of_two=True)
    tables = (replace(COLD, explicit_tier="pinned_host"), replace(HOT, explicit_tier="nvme:1", staging_bytes=4097))
    plan = plan_table_placement(h, tables, c)
    assert ids(plan) == ("pinned_host", "nvme:1")
    pool = plan.pool_usage.pinned_host
    assert (pool.reserved_bytes, pool.table_bytes, pool.staging_bytes, pool.headroom_bytes) == (4, 4096, 8192, 0)
    refused("EXPLICIT_TIER_INFEASIBLE", replace(h, host_free_bytes=12_291), tables, c)
    refused("INSUFFICIENT_CAPACITY", replace(h, host_free_bytes=4095), (COLD,), c)
    raw = plan_table_placement(h, tables, replace(c, pinned_power_of_two=False))
    assert raw.pool_usage.pinned_host.used_bytes == 8196
    context = refused("INSUFFICIENT_CAPACITY", replace(h, host_free_bytes=3), (), c)
    assert context == {"pool": "pinned_host", "required": 4, "available": 3}


@pytest.mark.parametrize("store", [SlowMount("s", Path("/data"), "disk", 4096),
                                   SlowMount("s", Path("/store"), "nfs", 4096)])
def test_slow_storage_requires_consent_and_cannot_meet_nvme_pin(store):
    h = HardwareTopology(True, 512, slow_mounts=(store,))
    refused("SLOW_STORAGE_REFUSED", h, (HOT,))
    allowed = replace(SMALL, allow_slow_storage=True)
    pinned = replace(HOT, explicit_tier="nvme")
    ctx = refused("COMBINED_CONSTRAINTS_INFEASIBLE", h, (pinned,))
    assert ctx["required_relaxations"] == ["allow_slow_storage", "explicit_tier"]
    refused("EXPLICIT_TIER_INFEASIBLE", h, (pinned,), allowed)
    plan = plan_table_placement(h, (HOT,), allowed)
    assert plan.slow_storage_used and ids(plan) == ("slow:s",)
    assert plan.assignments[0].gather_mode == "staged_slow"
    assert plan.pool_usage.storage["slow:s"].headroom_bytes == 0
    refused("INSUFFICIENT_CAPACITY", h, (HOT, COLD), allowed)


@pytest.mark.parametrize("kind", ["rdma", "nvme", "slow"])
def test_only_preexisting_tables_get_free_storage(kind):
    existing = frozenset({"hot"})
    mounts = {
        "rdma": dict(rdma_endpoints=(replace(IB, available_bytes=4096, existing_tables=existing),)),
        "nvme": dict(nvme_mounts=(replace(DRIVES[0], available_bytes=4096, existing_tables=existing),)),
        "slow": dict(slow_mounts=(SlowMount("s", Path("/store"), "nfs", 4096, existing_tables=existing),)),
    }
    h = HardwareTopology(None, 512, **mounts[kind])
    c = replace(SMALL, allow_slow_storage=True)
    plan = plan_table_placement(h, (COLD, HOT), c)
    assert [a.pool_charge_bytes for a in plan.assignments] == [4096, 0]
    assert plan.offloaded_bytes == 8192 and plan.pool_usage.device.staging_bytes == 512
    assert plan.pool_usage.storage[ids(plan)[0]].headroom_bytes == 0
    refused("INSUFFICIENT_CAPACITY", h, (COLD, replace(HOT, name="another")), c)
    receipt = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
    assert receipt == plan.to_dict()
    assert receipt["schema"] == "vllm_pqx.tier_placement_plan.v1"
    assert receipt["solver_method"] == "exact_branch_and_bound" and receipt["states_evaluated"] > 0
    assert receipt["assignments"][1]["name"] == "hot" and receipt["assignments"][1]["pool_charge_bytes"] == 0


def test_body_kv_and_margin_must_fit_even_if_tables_spill():
    h = HardwareTopology(True, 1000, rdma_endpoints=(IB,))
    c = replace(SMALL, body_bytes=601, kv_bytes=300, device_safety_margin_bytes=100)
    context = refused("INSUFFICIENT_CAPACITY", h, (), c)
    assert context == {"pool": "device", "required": 1001, "available": 1000}
    refused("INSUFFICIENT_CAPACITY", h, (HOT,), replace(c, body_bytes=600))
    empty = plan_table_placement(h, (), replace(c, body_bytes=600))
    assert empty.assignments == () and empty.pool_usage.device.headroom_bytes == 0


@pytest.mark.parametrize("pin", ["device", "pinned_host", "rdma", "rdma:absent", "nvme:absent", "bad"])
def test_explicit_pin_never_degrades(pin):
    h = HardwareTopology(False, 1, host_free_bytes=4096, nvme_mounts=DRIVES, rdma_endpoints=(replace(IB, reachable=False),))
    item = replace(HOT, table_bytes=8192, explicit_tier=pin)
    context = refused("EXPLICIT_TIER_INFEASIBLE", h, (item,))
    assert context["pins"] == {"hot": pin}
    assert ids(plan_table_placement(h, (replace(item, explicit_tier="auto"),), SMALL)) == ("nvme:0",)


def test_specific_endpoint_beats_a_faster_eligible_alternative_only_when_pinned():
    other = RdmaTierEndpoint("other", "rdma://other-store", 8192, bandwidth_gb_s=1)
    h = HardwareTopology(True, GIB, rdma_endpoints=(IB, other))
    plan = plan_table_placement(h, (replace(HOT, explicit_tier="rdma:other"), replace(COLD, explicit_tier="rdma")), SMALL)
    assert ids(plan) == ("rdma:other", "rdma:ram")
    assert plan.pool_usage.storage["rdma:other"].headroom_bytes == 4096
    assert plan.pool_usage.storage["rdma:ram"].headroom_bytes == 240 * GIB - 4096
    assert plan.pool_usage.device.table_bytes == 0


@pytest.mark.parametrize("flag", ["tied_word_embeddings", "is_ring_embedding"])
def test_embedding_must_stay_resident(flag):
    item = replace(COLD, kind="embed_tokens", **{flag: True})
    h = HardwareTopology(False, 4096, host_free_bytes=8192, nvme_mounts=DRIVES)
    assert ids(plan_table_placement(h, (item, HOT), SMALL)) == ("device", "pinned_host")
    refused("TIED_OR_RING_EMBED_OFFLOAD_REFUSED", h, (replace(item, explicit_tier="nvme"),))
    refused("INSUFFICIENT_CAPACITY", replace(h, device_free_bytes=4095), (item,))


def test_high_traffic_takes_the_only_fast_slot_in_either_order():
    device = HardwareTopology(True, 4608, nvme_mounts=DRIVES)
    host = HardwareTopology(False, 0, host_free_bytes=12288, nvme_mounts=DRIVES)
    # One rounded staging slab. Use a larger resident charge so that two host copies cannot fit.
    for h, faster, size in ((device, "device", 4096), (host, "pinned_host", 8192)):
        for hot in (HOT, replace(HOT, rows_per_step=1, access_frequency=2)):
            pair = tuple(replace(t, table_bytes=size) for t in (COLD, hot))
            for tables in (pair, pair[::-1]):
                plan = plan_table_placement(h, tables, SMALL)
                assert plan.by_name["hot"].tier_id == faster and plan.by_name["cold"].tier_id == "nvme:0"


def test_equal_cost_then_peak_then_offloaded_bytes_then_input_order():
    h = HardwareTopology(False, 8192, device_bandwidth_gb_s=24, device_latency_us=2, host_free_bytes=16384)
    large = replace(COLD, name="large", table_bytes=8192)
    assert ids(plan_table_placement(h, (COLD, large), SMALL)) == ("pinned_host", "device")
    equal = replace(large, table_bytes=4096)
    assert ids(plan_table_placement(h, (COLD, equal), SMALL)) == ("device", "pinned_host")
    # A float sum would hide the small table's gain behind the fixed request.
    fixed = replace(HOT, explicit_tier="device", access_frequency=1e20)
    faster = replace(h, host_pcie_bandwidth_gb_s=25)
    assert ids(plan_table_placement(faster, (fixed, COLD), SMALL)) == ("device", "pinned_host")


ROOT = Path("/nvme0")
MIRROR = Path("/store/rdma")
EP = tiering.RdmaEndpoint("ram", IB.uri, 240 * GIB, mount_root=MIRROR)
HOST = tiering.HostTopology(True, 512, 0, EP, (ROOT,), (Path("/store/slow"),))


def storage(path):
    kind = {ROOT: "nvme", MIRROR: "rdma"}.get(path, "nfs")
    return tiering.Storage(kind, str(path), "", path.name, False)


def bridge(host=HOST, **kwargs):
    probes = dict(available_bytes_fn=lambda p: 120 * 10**9, classify_fn=storage, stat_dev_fn=lambda p: p.name)
    return HardwareTopology.from_host_topology(host, **(probes | kwargs))


def test_duplicate_filesystems_across_lists_and_direct_snapshots(tmp_path):
    other = tmp_path / "second"
    other.mkdir()
    host = replace(HOST, rdma_store=None, nvme_roots=(tmp_path, other), nfs_roots=())
    # Two different mount descriptors can refer to the same device.
    with pytest.raises(PlacementError, match="DUPLICATE_STORAGE_POOL"):
        HardwareTopology.from_host_topology(host, classify_fn=storage, available_bytes_fn=lambda p: 120 * 10**9)
    for duplicate in (replace(HOST, nvme_roots=(ROOT, ROOT)), HOST, replace(HOST, nfs_roots=())):
        with pytest.raises(PlacementError, match="DUPLICATE_STORAGE_POOL"):
            bridge(duplicate, stat_dev_fn=lambda p: 7)
    with pytest.raises(PlacementError, match="DUPLICATE_STORAGE_POOL"):
        bridge(classify_fn=lambda p: replace(storage(p), mount="/data", source="one"))
    with pytest.raises(PlacementError, match="DUPLICATE_STORAGE_POOL"):
        HardwareTopology(True, 0, nvme_mounts=(DRIVES[0], replace(DRIVES[1], path=ROOT)))
    h = bridge()
    for overrides in (dict(slow_mounts=(replace(h.slow_mounts[0], pool_key=h.nvme_mounts[0].pool_key),)),
                      dict(rdma_endpoints=(replace(h.rdma_endpoints[0], pool_key=h.slow_mounts[0].pool_key),))):
        with pytest.raises(PlacementError, match="DUPLICATE_STORAGE_POOL"):
            replace(h, **overrides)


@pytest.mark.parametrize("kind,fstype,first,shared,other,tiers", [
    ("nvme", "btrfs", "/dev/nvme0n1p1", ("/dev/nvme0n1p1", "/dev/disk/by-id/models"),
     "/dev/nvme1n1p1", {"nvme:0", "nvme:1"}),
    ("disk", "zfs", "tank/a", ("tank/b",), "backup/b", {"slow:0", "slow:1"}),
])
def test_separate_mounts_cannot_share_free_space(monkeypatch, kind, fstype, first, shared, other, tiers):
    host = tiering.HostTopology(True, 512, 0, nvme_roots=(ROOT, Path("/nvme1")))
    links = {"/dev/disk/by-id/models": "/dev/nvme0n1p1"}

    def topology(second):
        def classify(path):
            return tiering.Storage(kind, str(path), fstype, first if path == ROOT else second, False)

        with monkeypatch.context() as patch:
            patch.setattr(os.path, "realpath", lambda path: links.get(path, path))
            return bridge(host, classify_fn=classify, stat_dev_fn=host.nvme_roots.index, available_bytes_fn=lambda p: 4096)

    constraints = replace(SMALL, allow_slow_storage=True)
    for source in shared:
        with pytest.raises(PlacementError, match="DUPLICATE_STORAGE_POOL"):
            topology(source)
    assert set(ids(plan_table_placement(topology(other), (COLD, HOT), constraints))) == tiers


@pytest.mark.parametrize("uma", [True, False, None])
def test_ram_roots_never_supply_storage(uma):
    h = bridge(replace(HOST, is_uma=uma), classify_fn=lambda p: replace(storage(p), kind="ram"))
    c = replace(SMALL, allow_slow_storage=True)
    assert not (h.nvme_mounts or h.slow_mounts or h.rdma_endpoints)
    assert {e.tier_id for e in rank_candidate_tiers(h, c)[1] if e.reason_code == "ram_mount_prohibited"} == {
        "nvme:0", "slow:nfs0", "rdma:ram"}
    refused("INSUFFICIENT_CAPACITY", h, (HOT,), c)


@pytest.mark.parametrize("error", [OSError, ValueError, AttributeError])
def test_mount_probe_errors_are_exclusions(error):
    def fail(path):
        raise error("unavailable")

    direct = bridge(classify_fn=fail)
    assert detect_hardware_topology(host_probe=lambda **kw: HOST, classify_fn=fail) == direct
    assert {(e.tier_id, e.reason_code) for e in direct.probe_exclusions} == {
        (key, "mount_probe_failed") for key in ("nvme:0", "slow:nfs0", "rdma:ram")}
    assert {e.tier_id for e in bridge(available_bytes_fn=fail).probe_exclusions} == {"nvme:0", "slow:nfs0"}
    if error is OSError:
        assert bridge(stat_dev_fn=fail).nvme_mounts[0].pool_key.startswith("mount:")
        with pytest.raises(PlacementError, match="DUPLICATE_STORAGE_POOL"):
            bridge(stat_dev_fn=fail, classify_fn=lambda p: storage(ROOT))
    else:
        assert bridge(stat_dev_fn=fail).probe_exclusions == direct.probe_exclusions


@pytest.mark.parametrize("kind", ["disk", "nfs"])
def test_downgrade_uses_only_exact_slow_metrics(kind):
    def convert(*keys):
        metrics = tuple(tiering.TierMetrics(k, 5, 6, 750) for k in keys)
        return bridge(replace(HOST, tier_metrics=metrics, nfs_roots=()),
                      classify_fn=lambda p: replace(storage(p), kind=kind) if p == ROOT else storage(p))

    h = convert("nvme", "nvme:0", kind, "slow")
    assert not h.nvme_mounts
    assert h.slow_mounts == (SlowMount("0", ROOT, kind, 120 * 10**9, pool_key="dev:nvme0"),)
    for key in ("slow:0", f"{kind}:0"):
        m, = convert(key).slow_mounts
        assert (m.bandwidth_gb_s, m.latency_us, m.rate_source) == (0.75, 5, "measured")


def test_rdma_mount_needs_measured_rate_and_verified_transport():
    def plan(ep, *metrics):
        h = bridge(replace(HOST, rdma_store=ep, tier_metrics=metrics))
        return plan_table_placement(h, (COLD,), SMALL).to_dict()

    local = tiering.TierMetrics("nvme", 10, 12, 2000)
    for metrics in ((), (local,)):
        receipt = plan(EP, *metrics)
        assert receipt["assignments"][0]["tier_id"] == "nvme:0"
        assert any(e["reason_code"] == "rdma_unmeasured" for e in receipt["excluded_tiers"])
    offline = plan(replace(EP, reachable=False))
    assert [e["reason_code"] for e in offline["excluded_tiers"] if e["tier_id"] == "rdma:ram"] == ["rdma_unreachable"]
    fast = tiering.TierMetrics("rdma", 1, 2, 3000)
    slow = tiering.TierMetrics("rdma:ram", 11, 15, 1000)
    for metrics, first in (((fast,), "rdma:ram"), ((fast, slow), "nvme:0")):
        receipt = plan(EP, local, *metrics)
        chosen = receipt["assignments"][0]
        assert chosen["tier_id"] == receipt["eligible_tier_ladder"][1]["tier_id"] == first
        assert (chosen["rate_source"], chosen["route_status"]) == ("measured", "supported")
    verbs = plan(replace(EP, mount_root=None, bandwidth_gbps=50, rtt_us=7))
    link = verbs["eligible_tier_ladder"][1]
    assert (link["rate_source"], link["bandwidth_gb_s"], link["latency_us"]) == ("estimated", 5.5, 7)
    assert verbs["assignments"][0]["route_status"] == "planned_phase2"
    bad = bridge(classify_fn=lambda p: replace(storage(p), kind="disk"))
    assert not bad.rdma_endpoints[0].reachable


def test_release_root_and_read_only_copies(monkeypatch):
    monkeypatch.delenv(tiering.NVME_ROOT_ENV, raising=False)
    ple, = qwen4_table_inventory(include_embed=False)

    def detect(**kwargs):
        def host_probe(nvme_roots, **kw):
            return replace(HOST, nvme_roots=nvme_roots, tier_metrics=(tiering.TierMetrics("rdma", 1, 2, 6000),))
        return detect_hardware_topology(host_probe=host_probe, classify_fn=lambda p: replace(storage(p), read_only=True),
                                        stat_dev_fn=lambda p: p.name, existing_tables_by_root={str(ROOT): [ple.name],
                                        HOST.nfs_roots[0]: ["cold"]}, rdma_existing_tables=iter([ple.name]), **kwargs)

    assert not detect().nvme_mounts
    monkeypatch.setenv(tiering.NVME_ROOT_ENV, str(ROOT))
    assert not detect(nvme_roots=()).nvme_mounts
    h = detect(release_root="/ignored")
    monkeypatch.delenv(tiering.NVME_ROOT_ENV)
    assert h == detect(release_root=ROOT)
    assert h.slow_mounts[0].existing_tables == {"cold"}
    for key in ("nvme:0", "rdma:ram"):
        plan = plan_table_placement(h, (replace(ple, explicit_tier=key),), replace(SMALL, cudagraph_mode="eager"))
        assert plan.pool_usage.storage[key].capacity_bytes == plan.assignments[0].pool_charge_bytes == 0
        assert plan.by_name[spec_ext.PLE_SIDECAR_OWNER].staging_bytes == 396
        assert plan.total_step_transfer_time_us > 0 and plan.all_routes_runtime_supported


def test_missing_configured_rdma_root_is_a_probe_failure(monkeypatch, tmp_path):
    monkeypatch.setenv(tiering.RDMA_ROOT_ENV, str(tmp_path / "missing"))
    h = detect_hardware_topology(device="cpu", nvme_roots=(), meminfo_path=tmp_path / "meminfo")
    assert [(e.tier_id, e.reason_code) for e in h.probe_exclusions] == [("rdma:configured_rdma", "mount_probe_failed")]


def test_required_reservations_measurement_overrides_and_overflow():
    for kwargs in (dict(body_bytes=0), dict(kv_bytes=0)):
        with pytest.raises(TypeError):
            PlacementConstraints(**kwargs)
    with pytest.raises(TypeError):
        plan_table_placement(bridge(), (COLD,))
    metrics = tuple(tiering.TierMetrics(k, 2, 3, 4200) for k in ("device", "pinned_host"))
    h = bridge(replace(HOST, tier_metrics=metrics), device_bandwidth_gb_s=200, host_pcie_bandwidth_gb_s=9,
               device_latency_us=1, host_latency_us=8)
    assert (h.device_bandwidth_gb_s, h.host_pcie_bandwidth_gb_s, h.device_latency_us, h.host_latency_us) == (200, 9, 1, 8)
    refused("NUMERIC_OVERFLOW", HardwareTopology(True, GIB), (replace(COLD, rows_per_step=1e308, access_frequency=1e10),))


@pytest.mark.parametrize("location", ["virtual", "nvme-fabrics", "controller", "class", "device"])
def test_fabrics_namespaces_are_not_local(tmp_path, monkeypatch, location):
    parent = tmp_path / "devices" / location / "nvme5"
    leaf, block = parent / "nvme5n1", tmp_path / "class/block/nvme5n1"
    leaf.mkdir(parents=True)
    block.parent.mkdir(parents=True)
    block.symlink_to(leaf)
    mount = tmp_path / "mountinfo"
    mount.write_text("42 1 0:2 / /data rw - ext4 /dev/nvme5n1 rw\n")
    monkeypatch.setattr(tiering, "mount_id", lambda fd: 42)

    def kind():
        return classify_mount_storage(tmp_path, mountinfo=mount, sysfs=tmp_path).kind

    if location not in ("virtual", "nvme-fabrics"):
        controller = {"controller": parent, "class": tmp_path / "class/nvme/nvme5", "device": leaf / "device"}[location]
        controller.mkdir(parents=True, exist_ok=True)
        (controller / "transport").write_text("pcie\n")
        assert kind() == "nvme"
        (controller / "transport").write_text("tcp\n")
    assert kind() == "disk"


def actual_staging(monkeypatch, spec, budget, rows=0, slabs=2, pinned=True):
    """Use real CPU allocations. Simulate only the pinned allocator and its query."""
    import torch
    from vllm_pqx.row_tables import RowTable

    source = SimpleNamespace(spec=spec, close=lambda: None, companions={"head_bias": bytes(2 * spec.heads * spec.dim)})
    table = RowTable(source, budget_bytes=budget)
    empty = torch.empty
    try:
        with monkeypatch.context() as scope:
            scope.setattr(torch, "empty", lambda *a, pin_memory, **kw: empty(*a, **kw))
            if rows:
                for i in range(slabs):
                    table._io.stage_inverse(i, torch.arange(rows))
            buffers = [p for slab in table._io.slabs for p in slab] + [b for b in table._io.inverses if b is not None]
            for buf in buffers:
                scope.setattr(buf, "is_pinned", lambda: pinned)
            assert table.staging_bytes == sum(tiering._pinned_alloc_bytes(b.nbytes) if pinned else b.nbytes for b in buffers)
            return table.staging_bytes
    finally:
        table.close()


@pytest.mark.parametrize("k", [None, 4])
@pytest.mark.parametrize("shared", [True, False])
def test_staging_matches_real_row_table_slabs(monkeypatch, k, shared):
    from vllm_pqx.dsv41_tables import table_specs

    specs = table_specs(dict(vocab_size=129280, hidden_size=5120, engram_max_ngram_size=4, engram_n_heads=8,
                             engram_vocab_size=16_000_000, engram_compressed_vocab_size=98304, engram_head_dim=256,
                             engram_layer_ids=[1, 14], engram_num_embeddings=[384_006_168, 384_016_682]), engram_k=k)
    tables = dsv41_table_inventory(engram_k=k)
    c = PlacementConstraints(0, 0, device_safety_margin_bytes=0, host_safety_margin_bytes=0)
    h = HardwareTopology(shared, 16 * MIB if shared else 0, nvme_mounts=DRIVES,
                         host_free_bytes=0 if shared else 4 * GIB, uva_supported=False)
    plan = plan_table_placement(h, tables, c)
    assert plan.assignments[0].gather_mode == ("staged_nvme" if shared else "staged_host")
    actual = 0
    for item, a, name in zip(tables, plan.assignments, ("embed", "L1", "L14"), strict=True):
        spec = specs[name]
        assert item.effective_plane_widths == tuple(w for _, _, _, w in spec.planes())
        size = actual_staging(monkeypatch, spec, a.staging_budget_bytes)
        assert a.staging_bytes == size
        actual += size
    pool = plan.pool_usage.device if shared else plan.pool_usage.pinned_host
    assert pool.staging_bytes == actual and pool.headroom_bytes == pool.capacity_bytes - pool.table_bytes - actual >= 0
    if shared:
        assert actual <= 16 * MIB
    else:
        assert pool.table_bytes == 2 * GIB
        assert [a.staging_bytes for a in plan.assignments] == [16 * MIB] + [17_301_504 if k is None else 16 * MIB] * 2


@pytest.mark.parametrize("rows,unit", [(0, 0), (1, 4096), (40, 4096), (240, 4096), (512, 4096),
                                       (513, 8192), (2048, 16384), (12288, 131072), (49152, 524288)])
@pytest.mark.parametrize("slabs", [0, 1, 2])
def test_inverse_staging_matches_allocations(monkeypatch, rows, unit, slabs):
    from vllm_pqx.row_tables import TableSpec

    assert row_table_inverse_bytes(rows, inverse_slabs=slabs) == unit * slabs
    for codec in ("bf16", "mul1_ring", "e4m3_ue8m0"):
        spec = TableSpec("table", 65536, 256, codec, k=4)
        widths = tuple(w for *_, w in spec.planes())
        for budget, pinned in ((2 * spec.row_bytes, True), (256 << 10, False), (8 << 20, True)):
            price = row_table_staging_bytes(widths, budget, max_inverse_rows=rows, inverse_slabs=slabs,
                                            pinned_power_of_two=pinned)
            assert price == actual_staging(monkeypatch, spec, budget, rows, slabs, pinned)


@pytest.mark.parametrize("rows,slabs", [(-1, 0), (0, -1), (0, 3), (True, 2), (1, False)])
def test_invalid_inverse_counts(rows, slabs):
    with pytest.raises(ValueError):
        replace(COLD, max_inverse_rows=rows, inverse_slabs=slabs)
    with pytest.raises(ValueError):
        row_table_staging_bytes((64,), 128, max_inverse_rows=rows, inverse_slabs=slabs)


@pytest.mark.parametrize("mode", ["uma", "staged_nvme", "staged_host"])
def test_inverse_staging_at_capacity(monkeypatch, mode):
    from vllm_pqx.row_tables import TableSpec

    shared, host = mode == "uma", mode == "staged_host"
    spec = TableSpec("raw", 65536, 256, "e4m3_ue8m0")
    first = TableInventoryItem("first", "other", spec.rows, 264, spec.rows * 264, 1, plane_widths=(256, 8),
                               max_inverse_rows=49152)
    tables = (first, replace(first, name="second", inverse_slabs=1))
    stages = (MIB + 16384, MIB // 2 + 16384)
    resident = 64 * MIB if host else 0
    capacity = resident + sum(stages)
    h = HardwareTopology(shared, capacity if shared else 0, host_free_bytes=0 if shared else capacity,
                         uva_supported=False, nvme_mounts=() if host else DRIVES)
    c = replace(SMALL, pinned_power_of_two=True, uma_bounce_budget_bytes=sum(stages), discrete_staging_bytes_per_table=528)
    plan = plan_table_placement(h, tables, c)
    for t, a, expected in zip(tables, plan.assignments, stages, strict=True):
        assert a.gather_mode == ("staged_host" if host else "staged_nvme")
        assert a.staging_bytes == expected == actual_staging(monkeypatch, spec, a.staging_budget_bytes,
                                                            t.max_inverse_rows, t.inverse_slabs)
    pool = plan.pool_usage.device if shared else plan.pool_usage.pinned_host
    assert (pool.table_bytes, pool.staging_bytes, pool.used_bytes, pool.headroom_bytes) == (resident, sum(stages), capacity, 0)
    short = replace(h, device_free_bytes=capacity - 1) if shared else replace(h, host_free_bytes=capacity - 1)
    refused("INSUFFICIENT_CAPACITY", short, tables, c)
    field = "uma_bounce_budget_bytes" if shared else "discrete_staging_bytes_per_table"
    refused("INVALID_STAGING_BUDGET", h, tables, replace(c, **{field: getattr(c, field) - 1}))


def test_nominal_and_rounded_overrides_compete_with_the_host_slab():
    for planes in ((64, 1), (0, 64), (True, 63), (64.0,), [64]):
        with pytest.raises(ValueError):
            replace(COLD, plane_widths=planes)
    with pytest.raises(PlacementError, match="INVALID_STAGING_BUDGET"):
        row_table_staging_bytes((256, 8), 527)
    assert row_table_staging_bytes((256, 8), 528) == 16384
    h = HardwareTopology(False, 0, host_free_bytes=20480, uva_supported=False)
    c = replace(SMALL, pinned_power_of_two=True)
    item = replace(COLD, staging_bytes=8321)
    a, = plan_table_placement(h, (item,), c).assignments
    assert (a.staging_budget_bytes, a.staging_bytes, a.pool_charge_bytes) == (8321, 16384, 4096)
    refused("INSUFFICIENT_CAPACITY", replace(h, host_free_bytes=20479), (item,), c)
    assert plan_table_placement(replace(h, uva_supported=True), (item,), c).assignments[0].staging_budget_bytes == 0


@pytest.mark.parametrize("frequency", [0.25, 1])
def test_minimum_per_unit_of_traffic_precedes_proportional_split(frequency):
    wide = TableInventoryItem("wide", "other", 8, 1024, 8192, frequency)
    narrow = replace(COLD, rows_per_step=8)
    fixed = replace(HOT, staging_bytes=257)
    h = HardwareTopology(True, 2560, nvme_mounts=DRIVES)
    c = replace(SMALL, uma_bounce_budget_bytes=2560)
    plan = plan_table_placement(h, (fixed, narrow, wide), c)
    assert [a.staging_budget_bytes for a in plan.assignments] == [257, 256, 2048]
    assert [a.staging_bytes for a in plan.assignments] == [256, 256, 2048]
    assert plan.pool_usage.device.headroom_bytes == 0
    fixed_only = plan_table_placement(replace(h, device_free_bytes=256), (fixed,), c)
    assert fixed_only.assignments[0].staging_budget_bytes == 257
    assert fixed_only.pool_usage.device.used_bytes == 256


def test_staging_refusals_require_a_feasible_larger_budget():
    h = HardwareTopology(True, 512, nvme_mounts=DRIVES)
    for amount in (0, 64, 127):
        refused("INVALID_STAGING_BUDGET", HardwareTopology(True, GIB), (replace(HOT, staging_bytes=amount),))
    refused("INVALID_STAGING_BUDGET", h, (COLD,), replace(SMALL, uma_bounce_budget_bytes=127))
    h = HardwareTopology(False, 0, host_free_bytes=128, nvme_mounts=DRIVES)
    c = replace(SMALL, discrete_staging_bytes_per_table=127)
    refused("INVALID_STAGING_BUDGET", h, (COLD,), c)
    refused("INSUFFICIENT_CAPACITY", replace(h, host_free_bytes=127), (COLD,), c)
    assert plan_table_placement(h, (COLD,), replace(c, discrete_staging_bytes_per_table=128)).assignments[0].staging_bytes == 128


@pytest.mark.parametrize("family,kind,memory,files", [
    ("dsv41", "embed_tokens", True, 2), ("dsv41", "engram", False, 2),
    ("qwen4", "embed_tokens", True, 0), ("qwen4", "ngram_embedding", True, 1),
    ("generic", "embed_tokens", True, 2), ("generic", "other", True, 2),
    ("generic", "engram", False, 2), ("generic", "ngram_embedding", True, 1),
])
def test_runtime_matrix(family, kind, memory, files):
    item = replace(COLD, model_family=family, kind=kind)
    for i, mode in enumerate(("eager", "breakable_piecewise", "full")):
        for gather, transport, supported in (("resident_device", None, memory), ("uva_zero_copy", None, memory),
                                             ("staged_nvme", "nvme", i < files), ("staged_rdma", "rdma_mount", i < files),
                                             ("staged_rdma", "ib_verbs", False), ("staged_rdma", None, False),
                                             ("staged_host", None, False), ("staged_slow", "disk", False)):
            assert route_status_for(item, gather, mode, transport_kind=transport) == (
                "supported" if supported else "planned_phase2")


def test_strict_route_filter_and_full_graph_receipt():
    c = replace(SMALL, require_runtime_supported_routes=True, uma_bounce_budget_bytes=16 * MIB)
    eng = dsv41_table_inventory()[1]
    h = HardwareTopology(True, 128 * GIB, nvme_mounts=DRIVES, rdma_endpoints=(IB,))
    plan = plan_table_placement(h, (eng,), SMALL)
    assert not plan.all_tables_cudagraph_full_safe and not plan.all_routes_runtime_supported
    assert plan.to_dict()["assignments"][0]["route_status"] == "planned_phase2"
    assert ids(plan_table_placement(h, (eng,), c)) == ("nvme:0",)
    refused("RUNTIME_ROUTE_UNSUPPORTED", replace(h, nvme_mounts=()), (eng,), c)
    token, ple = qwen4_table_inventory()
    h = replace(h, device_free_bytes=16 * MIB)
    refused("RUNTIME_ROUTE_UNSUPPORTED", h, (token,), c)
    ctx = refused("CUDAGRAPH_MODE_INFEASIBLE", h, (ple,), c)
    assert ctx["relaxations_that_succeed"] == ["cudagraph_mode", "require_runtime_supported_routes"]
    eager = plan_table_placement(h, (ple,), replace(c, cudagraph_mode="eager"))
    assert eager.all_routes_runtime_supported and ids(eager) == ("nvme:0",)


def test_refusal_does_not_blame_an_irrelevant_constraint():
    slow = SlowMount("s", Path("/data"), "disk", 4096)
    h = HardwareTopology(True, 512, slow_mounts=(slow,))
    full = replace(SMALL, cudagraph_mode="full")
    missing = replace(HOT, explicit_tier="nvme:absent")
    refused("INSUFFICIENT_CAPACITY", h, (missing, COLD), full)
    ctx = refused("COMBINED_CONSTRAINTS_INFEASIBLE", h, (missing,), full)
    assert ctx["required_relaxations"] == ["cudagraph_mode", "allow_slow_storage", "explicit_tier"]
    strict = replace(full, require_runtime_supported_routes=True, uma_bounce_budget_bytes=1)
    ctx = refused("COMBINED_CONSTRAINTS_INFEASIBLE", h, (missing,), strict)
    assert ctx["required_relaxations"] == ["cudagraph_mode", "allow_slow_storage", "explicit_tier",
                                          "require_runtime_supported_routes", "uma_bounce_budget_bytes"]
    h = replace(h, device_free_bytes=4096)
    ctx = refused("SLOW_STORAGE_REFUSED", h, (replace(HOT, explicit_tier="slow:s"),))
    assert ctx["relaxations_that_succeed"] == ["allow_slow_storage", "explicit_tier"]
    refused("EXPLICIT_TIER_INFEASIBLE", h, (missing,), full)
    refused("INSUFFICIENT_CAPACITY", h, (replace(HOT, explicit_tier="device"), replace(COLD, table_bytes=8192)), full)


def test_future_pin_or_existing_copy_breaks_drive_symmetry():
    mounts = tuple(replace(m, available_bytes=4096) for m in DRIVES)
    h = HardwareTopology(True, 512, nvme_mounts=mounts)
    assert ids(plan_table_placement(h, (COLD, replace(HOT, explicit_tier="nvme:0")), SMALL)) == ("nvme:1", "nvme:0")
    h = replace(h, nvme_mounts=(replace(mounts[0], existing_tables=frozenset({"hot"})), mounts[1]))
    # Only drive 0 has the larger table. Place the first table on drive 1 to minimize peak load.
    assert ids(plan_table_placement(h, (COLD, replace(HOT, table_bytes=8192)), SMALL)) == ("nvme:1", "nvme:0")


def test_later_equal_score_replaces_first_solution_and_limit_is_fatal(monkeypatch):
    mounts = tuple(NvmeMount(str(i), Path(f"/nvme{i}"), 4096, i) for i in (9, 1))
    h = HardwareTopology(True, 512, nvme_mounts=mounts)
    tables = (COLD, replace(COLD, name="second"))
    assert ids(plan_table_placement(h, tables, SMALL)) == ("nvme:1", "nvme:9")
    monkeypatch.setattr(tier_planner, "MAX_SEARCH_STATES", 3)
    refused("SEARCH_STATE_LIMIT_EXCEEDED", h, tables)


@pytest.mark.parametrize("drives", [3, 4, 8])
def test_equal_drives_reach_the_exact_limit(drives):
    mounts = tuple(NvmeMount(str(i), Path(f"/nvme{i}"), GIB) for i in range(drives))
    h = HardwareTopology(True, 16 * MIB, nvme_mounts=mounts)
    c = replace(SMALL, pinned_power_of_two=True, uma_bounce_budget_bytes=16 * MIB)
    tables = tuple(replace(COLD, name=str(i), table_bytes=32 * MIB) for i in range(16))
    plan = plan_table_placement(h, tables, c)
    cap = (16 + drives - 1) // drives
    assert ids(plan) == tuple(f"nvme:{i // cap}" for i in range(16))
    assert plan.states_evaluated < tier_planner.MAX_SEARCH_STATES
    if drives == 4:
        small = tuple(replace(m, available_bytes=96 * MIB) for m in mounts)
        refused("INSUFFICIENT_CAPACITY", replace(h, nvme_mounts=small), tables[:13], c)


def brute_force(h, tables, c):
    """Score complete assignments and record the policy changes each one needs."""
    shared = h.is_uma is not False
    rates = {"device": (h.device_bandwidth_gb_s, h.device_latency_us)}
    if not shared:
        rates["pinned_host"] = (h.host_pcie_bandwidth_gb_s, h.host_latency_us)
    stores = {f"nvme:{m.mount_id}": m for m in h.nvme_mounts}
    stores.update({f"rdma:{e.endpoint_id}": e for e in h.rdma_endpoints if e.reachable})
    stores.update({f"slow:{m.mount_id}": m for m in h.slow_mounts})
    rates.update({key: (m.bandwidth_gb_s, m.latency_us) for key, m in stores.items()})

    def slab(size):
        if not c.pinned_power_of_two:
            return size
        capacity = 4096
        while capacity < size:
            capacity *= 2
        return capacity

    best, repairs = None, set()
    for assignment in product(rates, repeat=len(tables)):
        pairs = list(zip(tables, assignment))
        if any(sum(t.table_bytes for t, tier in pairs if tier == key and t.name not in s.existing_tables)
               > s.available_bytes for key, s in stores.items()):
            continue
        device = c.body_bytes + sum(t.table_bytes for t, key in pairs if key == "device")
        host = sum(slab(t.table_bytes) for t, key in pairs if key == "pinned_host")
        staged = [t for t, k in pairs if k in stores or k == "pinned_host" and not h.uva_supported]
        auto = [t for t in staged if t.staging_bytes is None]
        changes = set()
        default = c.discrete_staging_bytes_per_table
        if not shared and auto and max(t.row_bytes for t in auto) * 2 > default:
            default = max(t.row_bytes for t in auto) * 2
            changes.add("discrete_staging_bytes_per_table")
        stage = 0
        for t in staged:
            rows = t.staging_bytes or (2 * t.row_bytes if shared else default)
            count = rows // (2 * t.row_bytes)
            stage += sum(2 * slab(count * w) for w in t.plane_widths or (t.row_bytes,))
            if t.max_inverse_rows:
                capacity = 512
                while capacity < t.max_inverse_rows:
                    capacity *= 2
                stage += t.inverse_slabs * capacity * 8
        if shared:
            if stage > c.uma_bounce_budget_bytes:
                changes.add("uma_bounce_budget_bytes")
            device += max(stage, c.uma_bounce_budget_bytes) if auto else stage
        else:
            host += stage
        if device > h.device_free_bytes or host > h.host_free_bytes:
            continue
        if staged and c.cudagraph_mode == "full":
            changes.add("cudagraph_mode")
        if not c.allow_slow_storage and any(k.startswith("slow:") for k in assignment):
            changes.add("allow_slow_storage")
        if any(t.explicit_tier not in (None, key, key.split(":")[0]) for t, key in pairs):
            changes.add("explicit_tier")
        if c.require_runtime_supported_routes and any(k.startswith(("slow:", "rdma:"))
                                                      or k == "pinned_host" and not h.uva_supported for k in assignment):
            changes.add("require_runtime_supported_routes")
        if changes:
            repairs.add(frozenset(changes))
            continue
        loads = dict.fromkeys(rates, 0)
        for t, key in pairs:
            bandwidth, latency = rates[key]
            loads[key] += t.access_frequency * (latency + Fraction(t.rows_per_step * t.row_bytes, 1000 * bandwidth))
        score = (sum(loads.values()), max(loads.values()), sum(t.table_bytes for t, k in pairs if k != "device"),
                 assignment)
        best = score if best is None else min(best, score)
    return best, repairs


@pytest.mark.parametrize("inverse", [False, True])
def test_exact_solver_matches_exhaustive_grid(inverse):
    rng = random.Random(21041)
    codes = dict(cudagraph_mode="CUDAGRAPH_FULL_INFEASIBLE", allow_slow_storage="SLOW_STORAGE_REFUSED",
                 explicit_tier="EXPLICIT_TIER_INFEASIBLE", require_runtime_supported_routes="RUNTIME_ROUTE_UNSUPPORTED",
                 discrete_staging_bytes_per_table="INVALID_STAGING_BUDGET", uma_bounce_budget_bytes="INVALID_STAGING_BUDGET")
    for _ in range(500):
        tables = []
        for i in range(rng.randint(1, 4)):
            planes = rng.choice(((64,), (130,), (256, 8), (32, 32)))
            w = sum(planes)
            tables.append(TableInventoryItem(str(i), "other", 4, w, rng.choice((2048, 4096, 6144, 16384)),
                                             rng.randint(1, 32), rng.randint(1, 3), plane_widths=planes,
                                             staging_bytes=rng.choice((None, None, 2 * w, 9307)),
                                             explicit_tier=rng.choice((None, None, None, "device", "nvme:1", "slow"))))
        mounts = tuple(replace(m, bandwidth_gb_s=rng.choice((1, 3, 11)), latency_us=rng.choice((2, 4)),
                               available_bytes=rng.randrange(6) * 2048,
                               existing_tables=rng.choice((frozenset(), frozenset({"1"})))) for m in DRIVES)
        ep = replace(IB, reachable=rng.choice((True, False)), bandwidth_gb_s=11, latency_us=4,
                     available_bytes=rng.randrange(6) * 2048, existing_tables=frozenset({"0"}))
        slow = SlowMount("s", Path("/data"), "disk", rng.randrange(5) * 4096, 1, 500)
        h = HardwareTopology(rng.choice((True, False, None)), rng.randrange(9) * 4096,
                             device_bandwidth_gb_s=32, device_latency_us=1, host_free_bytes=rng.randrange(10) * 4096,
                             host_pcie_bandwidth_gb_s=rng.choice((3, 11, 24)), host_latency_us=2,
                             uva_supported=rng.choice((True, False)), slow_mounts=(slow,),
                             rdma_endpoints=(ep,), nvme_mounts=mounts)
        c = replace(SMALL, body_bytes=rng.randrange(3) * 512, uma_bounce_budget_bytes=rng.choice((512, 8192, 24576)),
                    discrete_staging_bytes_per_table=rng.choice((256, 1024, 16384)), pinned_power_of_two=rng.choice((True, False)),
                    require_runtime_supported_routes=rng.choice((True, False)), allow_slow_storage=rng.choice((True, False)),
                    cudagraph_mode=rng.choice(("full", "breakable_piecewise", "eager")))
        if inverse:
            tables = [replace(t, max_inverse_rows=513 if i else 40, inverse_slabs=i % 3 or 2) for i, t in enumerate(tables)]
        best, repairs = brute_force(h, tables, c)
        if best:
            plan = plan_table_placement(h, tables, c)
            assert (plan.total_step_transfer_time_us, plan.max_shared_tier_time_us, plan.offloaded_bytes, ids(plan)) == (
                float(best[0]), float(best[1]), best[2], best[3])
        elif not repairs:
            refused("INSUFFICIENT_CAPACITY", h, tables, c)
        elif min(map(len, repairs)) > 1:
            ctx = refused("COMBINED_CONSTRAINTS_INFEASIBLE", h, tables, c)
            assert frozenset(ctx["required_relaxations"]) in repairs
            assert len(ctx["required_relaxations"]) == min(map(len, repairs))
        else:
            singles = [key for key in codes if frozenset([key]) in repairs]
            ctx = refused(codes[singles[0]], h, tables, c)
            assert ctx["relaxations_that_succeed"] == singles
