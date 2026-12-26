"""CPU contracts for per-rank placement. No tensor or table allocation is needed."""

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

from vllm_pqx import tiering
from vllm_pqx.tier_planner import (
    HardwareTopology, NvmeMount, PlacementConstraints, PlacementError, RdmaTierEndpoint, SlowMount,
    TableInventoryItem, classify_mount_storage, detect_hardware_topology, dsv41_table_inventory,
    plan_table_placement, qwen4_table_inventory, rank_candidate_tiers,
)

GIB = 1 << 30
MIB = 1 << 20
IB = RdmaTierEndpoint("ram", "rdma://ramdisk-host:18515", 240 * GIB)
DRIVES = (NvmeMount("0", Path("/nvme0"), 240 * GIB), NvmeMount("1", Path("/nvme1"), 240 * GIB))
SMALL = PlacementConstraints(device_safety_margin_bytes=0, host_safety_margin_bytes=0,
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
plan = plan_table_placement(HardwareTopology(None, 32 << 30), qwen4_table_inventory())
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
        (COLD, ("rows", "row_bytes", "table_bytes", "staging_bytes")),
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


def test_topology_bridge_preserves_transport_and_per_mount_metrics():
    ep = tiering.RdmaEndpoint("ram", IB.uri, 777, mount_root=Path("/store/rdma"), expected_file_sha256="a" * 64)
    paths = (Path("/nvme0"), Path("/nvme1"), Path("/data/models"))
    host = tiering.HostTopology(False, 111, 222, ep, paths[:2], paths[2:], device_total_bytes=333)

    def convert(h):
        return HardwareTopology.from_host_topology(
            h, available_bytes_fn=dict(zip(paths, (100, 200, 300))).__getitem__,
            classify_fn=lambda p: tiering.Storage("nvme" if p != paths[2] else "nfs", str(p), "", "", False))

    h = convert(host)
    assert (h.is_uma, h.device_free_bytes, h.host_free_bytes, h.device_total_bytes) == (False, 111, 222, 333)
    assert h.rdma_endpoints == (RdmaTierEndpoint("ram", IB.uri, 777, 11.0, 3.0, True, "rdma_mount",
                                                ep.mount_root, expected_file_sha256="a" * 64),)
    assert [m.available_bytes for m in h.nvme_mounts] == [100, 200]
    assert h.slow_mounts == (SlowMount("nfs0", paths[2], "nfs", 300),)
    metrics = tuple(tiering.TierMetrics(k, i, 90, i * 1250) for i, k in enumerate(
        ("nvme:1", "nvme", "nfs:0", "rdma:ram", "pinned_host", "device"), 1))
    h = convert(replace(host, tier_metrics=metrics))
    assert h.tier_metrics == metrics
    eligible, excluded = rank_candidate_tiers(h, replace(SMALL, allow_slow_storage=True))
    assert not excluded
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
                  probe_rdma=lambda: ep, available_bytes_fn=lambda p: 99)
    h = detect_hardware_topology(**probes, classify_fn=lambda p: tiering.Storage(
        "rdma" if p == ep.mount_root else "nvme", str(p), "", "", False))
    assert h.is_uma is flag and (h.host_free_bytes, h.device_free_bytes) == (65536, free)
    assert h.nvme_mounts == (NvmeMount("0", Path("/nvme0"), 99),)
    assert h.rdma_endpoints[0].reachable
    wrong = detect_hardware_topology(**probes, classify_fn=lambda p: tiering.Storage("disk", str(p), "", "", False))
    assert not wrong.nvme_mounts[0].verified_nvme and not wrong.rdma_endpoints[0].reachable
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
    refused("INSUFFICIENT_CAPACITY", h, (COLD, HOT), replace(SMALL, uma_bounce_budget_bytes=255))
    refused("INSUFFICIENT_CAPACITY", replace(h, nvme_mounts=()), (HOT,))
    exact = plan_table_placement(h, (replace(COLD, staging_bytes=384), HOT), SMALL)
    assert [a.staging_bytes for a in exact.assignments] == [384, 128]
    refused("INSUFFICIENT_CAPACITY", h, (replace(COLD, staging_bytes=385), HOT))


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
    assert plan.pool_usage.device.used_bytes == 73_871_279_808 + 9 * GIB + 1_323_827_200 + 16 * MIB
    assert plan.pool_usage.pinned_host.used_bytes == 0
    assert plan.pool_usage.storage["nvme:0"].used_bytes == l1
    assert plan.pool_usage.storage["nvme:1"].used_bytes == l14
    assert plan.offloaded_bytes == l1 + l14 and not plan.all_tables_cudagraph_full_safe
    assert [a.staging_bytes for a in plan.assignments] == [0, 8 * MIB, 8 * MIB]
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
    assert plan.pool_usage.device.staging_bytes == 16 * MIB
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
    assert qwen4_table_inventory(tp_size=2)[0].table_bytes == 508_559_360
    assert (ple.name, ple.rows, ple.rows_per_step) == ("model.language_model.ngram_embedding", 160_003_584, 16)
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
    for free in (60 * GIB, 64 * GIB):
        plan = plan_table_placement(replace(h, host_free_bytes=free), tables, c)
        assert ids(plan) == ("device", tier, tier)
        assert plan.pool_usage.pinned_host.used_bytes == GIB + 32 * MIB
    tight = plan_table_placement(h, tables, replace(c, kv_bytes=11 * GIB))
    assert ids(tight) == ("pinned_host", tier, tier)
    assert tight.assignments[0].gather_mode == "uva_zero_copy"
    assert tight.pool_usage.pinned_host.used_bytes == 3 * GIB + 32 * MIB
    refused("EXPLICIT_TIER_INFEASIBLE", h, (replace(tables[1], explicit_tier="pinned_host"),), c)


def test_host_staging_and_resident_slabs_compete_for_the_same_bytes():
    h = HardwareTopology(False, 0, host_free_bytes=12_292, nvme_mounts=DRIVES)
    c = replace(SMALL, host_safety_margin_bytes=4)
    tables = (replace(COLD, explicit_tier="pinned_host"), replace(HOT, explicit_tier="nvme:1", staging_bytes=4097))
    plan = plan_table_placement(h, tables, c)
    assert ids(plan) == ("pinned_host", "nvme:1")
    pool = plan.pool_usage.pinned_host
    assert (pool.reserved_bytes, pool.table_bytes, pool.staging_bytes, pool.headroom_bytes) == (4, 4096, 8192, 0)
    refused("EXPLICIT_TIER_INFEASIBLE", replace(h, host_free_bytes=12_291), tables, c)
    refused("INSUFFICIENT_CAPACITY", replace(h, host_free_bytes=4095), (COLD,), c)
    raw = plan_table_placement(h, tables, replace(c, pinned_power_of_two=False))
    assert raw.pool_usage.pinned_host.used_bytes == 8197
    context = refused("INSUFFICIENT_CAPACITY", replace(h, host_free_bytes=3), (), c)
    assert context == {"pool": "pinned_host", "required": 4, "available": 3}


@pytest.mark.parametrize("store", [SlowMount("s", Path("/data"), "disk", 4096),
                                   SlowMount("s", Path("/store"), "nfs", 4096),
                                   NvmeMount("s", Path("/data"), 4096, verified_nvme=False)])
def test_slow_storage_requires_consent_and_cannot_meet_nvme_pin(store):
    mounts = {"nvme_mounts" if isinstance(store, NvmeMount) else "slow_mounts": (store,)}
    h = HardwareTopology(True, 512, **mounts)
    refused("SLOW_STORAGE_REFUSED", h, (HOT,))
    allowed = replace(SMALL, allow_slow_storage=True)
    for constraints in (SMALL, allowed):
        refused("EXPLICIT_TIER_INFEASIBLE", h, (replace(HOT, explicit_tier="nvme"),), constraints)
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


def brute_force(h, tables, c):
    """Enumerate complete assignments. Use independent integer pool sums and exact costs for the generated grid."""
    rates = {"device": (h.device_bandwidth_gb_s, h.device_latency_us)}
    if h.is_uma is False:
        rates["pinned_host"] = (h.host_pcie_bandwidth_gb_s, h.host_latency_us)
    stores = {f"nvme:{m.mount_id}": m for m in h.nvme_mounts}
    stores.update({f"rdma:{e.endpoint_id}": e for e in h.rdma_endpoints if e.reachable})
    rates.update({key: (s.bandwidth_gb_s, s.latency_us) for key, s in stores.items()})
    best = None
    for assignment in product(rates, repeat=len(tables)):
        pairs = list(zip(tables, assignment))
        streams = sum(key in stores for _, key in pairs)
        device = sum(t.table_bytes for t, key in pairs if key == "device")
        host = sum({2048: 4096, 4096: 4096, 6144: 8192}[t.table_bytes] for t, key in pairs if key == "pinned_host")
        if h.is_uma is False:
            host += streams * 4096
        elif streams:
            if streams * 128 > c.uma_bounce_budget_bytes:
                continue
            device += c.uma_bounce_budget_bytes
        if device + c.body_bytes > h.device_free_bytes or host > h.host_free_bytes:
            continue
        if any(sum(t.table_bytes for t, tier in pairs if tier == key and t.name not in s.existing_tables)
               > s.available_bytes for key, s in stores.items()):
            continue
        loads = dict.fromkeys(rates, 0)
        for t, key in pairs:
            bandwidth, latency = rates[key]
            loads[key] += t.access_frequency * (latency + Fraction(t.rows_per_step * 64, 1000 * bandwidth))
        score = (sum(loads.values()), max(loads.values()), sum(t.table_bytes for t, k in pairs if k != "device"),
                 assignment)
        best = score if best is None else min(best, score)
    return best


def test_exact_solver_matches_exhaustive_grid():
    rng = random.Random(21041)
    for _ in range(120):
        tables = tuple(TableInventoryItem(str(i), "other", 32, 64, rng.choice((2048, 4096, 6144)),
                                          rng.randint(1, 32), rng.randint(1, 3)) for i in range(rng.randint(1, 4)))
        mounts = tuple(replace(m, bandwidth_gb_s=rng.choice((1, 3, 11)), latency_us=rng.choice((2, 4)),
                               available_bytes=rng.randrange(5) * 2048) for m in DRIVES)
        ep = replace(IB, reachable=rng.choice((True, False)), bandwidth_gb_s=11, latency_us=4,
                     available_bytes=rng.randrange(6) * 2048, existing_tables=frozenset({"0"}))
        h = HardwareTopology(rng.choice((True, False, None)), rng.randrange(9) * 1024,
                             device_bandwidth_gb_s=32, device_latency_us=1, host_free_bytes=rng.randrange(5) * 4096,
                             host_pcie_bandwidth_gb_s=rng.choice((3, 11, 24)), host_latency_us=2,
                             rdma_endpoints=(ep,), nvme_mounts=mounts)
        c = replace(SMALL, body_bytes=rng.randrange(3) * 512, uma_bounce_budget_bytes=rng.choice((256, 512, 1024)))
        best = brute_force(h, tables, c)
        if best is None:
            refused("INSUFFICIENT_CAPACITY", h, tables, c)
        else:
            plan = plan_table_placement(h, tables, c)
            assert (plan.total_step_transfer_time_us, plan.max_shared_tier_time_us, plan.offloaded_bytes, ids(plan)) == (
                float(best[0]), float(best[1]), best[2], best[3])
