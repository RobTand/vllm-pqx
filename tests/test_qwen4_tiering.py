"""CPU unit tests for Qwen4 hardware-aware UMA vs discrete tiering and row sources."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from _qwen4 import SMALL_TEXT_CONFIG, write_ple_sidecar
from vllm_pqx import qwen4_ple, tiering

GB = 1 << 30


def topo(is_uma, device_free, host_free=0, **kwargs):
    return tiering.HostTopology(is_uma=is_uma, device_free_bytes=device_free, host_free_bytes=host_free, **kwargs)


def test_env_parsers_and_refusals():
    assert tiering.parse_ple_mode(None) == "auto"
    assert tiering.parse_ple_source(None) == "auto"
    assert tiering.parse_embed_mode(None) == "auto"
    assert tiering.parse_allow_cudagraph(None) is True
    assert tiering.parse_allow_cudagraph("1") is True
    assert tiering.parse_allow_cudagraph("0") is False
    assert tiering.parse_rdma_sha256(None) is None
    assert tiering.parse_rdma_sha256("A" * 64) == "a" * 64

    for mode in ("auto", "resident", "streaming"):
        assert tiering.parse_ple_mode(mode) == mode
    for source in ("auto", "file", "pinned_ram", "rdma", "device"):
        assert tiering.parse_ple_source(source) == source
    for embed in ("auto", "resident", "host_ram"):
        assert tiering.parse_embed_mode(embed) == embed

    for fn, bad in (
        (tiering.parse_ple_mode, "Resident"),
        (tiering.parse_ple_source, "disk"),
        (tiering.parse_embed_mode, "cpu"),
        (tiering.parse_allow_cudagraph, "true"),
        (tiering.parse_rdma_sha256, "deadbeef"),
        (tiering.parse_rdma_sha256, "g" * 64),
    ):
        with pytest.raises(ValueError):
            fn(bad)

    for mode, src in (("resident", "file"), ("resident", "pinned_ram"), ("resident", "rdma"), ("streaming", "device")):
        with pytest.raises(ValueError):
            tiering.check_ple_source(mode, src)
    for mode, src in (("resident", "auto"), ("resident", "device"), ("streaming", "auto"),
                      ("streaming", "file"), ("streaming", "pinned_ram"), ("streaming", "rdma")):
        tiering.check_ple_source(mode, src)


def test_dataclass_validation():
    tiering.TierMetrics("nvme", 10.0, 20.0, 900.0)
    for bad in ((-1.0, 2.0, 1.0), (1.0, float("inf"), 1.0), (1.0, 2.0, 0.0), (float("nan"), 1.0, 1.0)):
        with pytest.raises(ValueError):
            tiering.TierMetrics("nvme", *bad)
    tiering.RdmaEndpoint("ram", "rdma://store", 0, expected_file_sha256="0" * 64)
    for kw in (dict(name=""), dict(uri=""), dict(ramdisk_free_bytes=-1), dict(bandwidth_gbps=0.0),
               dict(rtt_us=-1.0), dict(expected_file_sha256="A" * 64)):
        with pytest.raises(ValueError):
            tiering.RdmaEndpoint(**(dict(name="ram", uri="rdma://store", ramdisk_free_bytes=1) | kw))
    with pytest.raises(ValueError):
        topo(True, -1)
    with pytest.raises(ValueError):
        topo("yes", 1)


def test_detect_topology_and_rdma_env(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 100 kB\nMemAvailable: 64 kB\n")
    mem = lambda device: (3 * GB, 8 * GB)
    for flag, expected in ((1, True), (0, False), (None, None)):
        props = NS() if flag is None else NS(is_integrated=flag)
        found = tiering.detect_host_topology(device="cuda:0", cuda_props_fn=lambda d: props,
                                             cuda_mem_fn=mem, meminfo_path=meminfo)
        assert found.is_uma is expected
        assert (found.device_free_bytes, found.device_total_bytes, found.host_free_bytes) == (3 * GB, 8 * GB, 65536)

    # On Linux UMA (e.g. GB10 / Strix Halo), cudaMemGetInfo excludes reclaimable page cache;
    # MemAvailable is lifted (clamped to device total) ONLY when is_uma is True.
    uma_meminfo = tmp_path / "uma_meminfo"
    uma_meminfo.write_text(f"MemTotal: {128 * 1024 * 1024} kB\nMemAvailable: {112 * 1024 * 1024} kB\n")
    uma_cuda = lambda device: (46 * GB, 120 * GB)
    uma_found = tiering.detect_host_topology(device="cuda:0", cuda_props_fn=lambda d: NS(is_integrated=1),
                                             cuda_mem_fn=uma_cuda, meminfo_path=uma_meminfo)
    assert uma_found.is_uma is True and uma_found.device_free_bytes == 112 * GB
    clamped = tiering.detect_host_topology(device="cuda:0", cuda_props_fn=lambda d: NS(is_integrated=1),
                                           cuda_mem_fn=lambda d: (46 * GB, 100 * GB), meminfo_path=uma_meminfo)
    assert clamped.device_free_bytes == 100 * GB
    for flag in (0, None):
        props = NS() if flag is None else NS(is_integrated=flag)
        non_uma = tiering.detect_host_topology(device="cuda:0", cuda_props_fn=lambda d: props,
                                               cuda_mem_fn=uma_cuda, meminfo_path=uma_meminfo)
        assert non_uma.device_free_bytes == 46 * GB

    cpu = tiering.detect_host_topology(device="cpu", meminfo_path=tmp_path / "absent")
    assert cpu.is_uma is None and cpu.host_free_bytes == 0 and cpu.device_free_bytes == 0
    assert tiering.detect_host_topology(device="mps", meminfo_path=meminfo).is_uma is True

    rdma_dir = tmp_path / "rdma"
    rdma_dir.mkdir()
    monkeypatch.setenv(tiering.RDMA_ROOT_ENV, str(rdma_dir))
    monkeypatch.setenv(tiering.RDMA_SHA256_ENV, "B" * 64)
    found = tiering.detect_host_topology(device="cpu", meminfo_path=meminfo)
    assert found.rdma_store is not None and found.rdma_store.mount_root == rdma_dir
    assert found.rdma_store.expected_file_sha256 == "b" * 64

    def broken():
        raise ConnectionError("offline")

    assert tiering.detect_host_topology(device="cpu", probe_rdma=broken, meminfo_path=meminfo).rdma_store is None


def test_tier_ranking_default_and_measured():
    rdma = tiering.RdmaEndpoint("ram", "rdma://store", 64 * GB)
    nvme = (Path("/nvme0"), Path("/nvme1"))
    assert tiering.rank_backing_tiers(topo(False, GB, 32 * GB, rdma_store=rdma, nvme_roots=nvme)) == (
        "pinned_host", "nvme", "rdma", "nfs")
    assert tiering.rank_backing_tiers(topo(False, GB, 0, nvme_roots=nvme)) == ("nvme", "nfs")
    for uma in (True, None):
        assert tiering.rank_backing_tiers(topo(uma, GB, 32 * GB, rdma_store=rdma, nvme_roots=nvme)) == (
            "nvme", "rdma", "nfs")

    metrics = (
        tiering.TierMetrics("nvme:0", 90.0, 120.0, 900.0),
        tiering.TierMetrics("pinned_host", 1.0, 2.0, 40000.0),
        tiering.TierMetrics("rdma", 5.0, 9.0, 11000.0),
        tiering.TierMetrics("nvme:1", 90.0, 120.0, 1200.0),
    )
    assert tiering.rank_backing_tiers(
        topo(False, GB, 32 * GB, rdma_store=rdma, nvme_roots=nvme, tier_metrics=metrics)
    ) == ("pinned_host", "rdma", "nvme:1", "nvme:0", "nfs")
    assert tiering.rank_backing_tiers(
        topo(True, GB, 32 * GB, rdma_store=rdma, nvme_roots=nvme, tier_metrics=metrics)
    ) == ("rdma", "nvme:1", "nvme:0", "nfs")


def test_uma_and_discrete_ple_placement(tmp_path):
    ple_bytes = int(10.56e9)
    # 128 GB UMA (GB10 / Strix Halo): all-resident PLE on device.
    uma_ample = topo(True, 100 * GB, 100 * GB, device_total_bytes=128 * GB)
    d = tiering.select_ple_placement(uma_ample, ple_bytes=ple_bytes, body_bytes=14 * GB, kv_bytes=20 * GB)
    assert (d.mode, d.backing_tier, d.active_transport) == ("resident", "device", "device")
    assert not d.use_pinned_host_cache and not d.use_pinned_staging and not d.fadvise_dontneed

    # Tight UMA: streams with hard bounce budget, never pinned_host.
    uma_tight = topo(True, 12 * GB, 12 * GB, device_total_bytes=128 * GB)
    d_tight = tiering.select_ple_placement(uma_tight, ple_bytes=ple_bytes, body_bytes=8 * GB, kv_bytes=2 * GB)
    assert (d_tight.mode, d_tight.backing_tier, d_tight.active_transport) == ("streaming", "nfs", "fd_pread")
    assert not d_tight.use_pinned_host_cache and d_tight.fadvise_dontneed
    assert d_tight.staging_budget_bytes == 16 << 20
    with pytest.raises(ValueError, match="discrete VRAM"):
        tiering.select_ple_placement(uma_tight, ple_bytes=ple_bytes, ple_source="pinned_ram")
    with pytest.raises(ValueError, match="budget"):
        tiering.select_ple_placement(uma_tight, ple_bytes=ple_bytes, mode="streaming",
                                     row_bytes=130, uma_bounce_budget_bytes=259)

    # 16 GB discrete GPU (e.g., RX 9070 XT): streams PLE from pinned_host when host RAM holds its power-of-2 slab.
    rx16 = topo(False, 3 * GB, 42 * GB, device_total_bytes=16 * GB, nvme_roots=(Path("/nvme0"),))
    d16 = tiering.select_ple_placement(rx16, ple_bytes=ple_bytes, kv_bytes=2 * GB)
    assert (d16.mode, d16.backing_tier, d16.active_transport) == ("streaming", "pinned_host", "pinned_host")
    assert d16.use_pinned_host_cache and d16.pinned_host_cache_bytes == ple_bytes and d16.use_pinned_staging

    # Power-of-2 CachingHostAllocator pricing: K4 (9.84 GiB -> 16 GiB slab) vs K8 (19.37 GiB -> 32 GiB slab).
    k4_bytes = 160_003_584 * 66
    k8_bytes = 160_003_584 * 130
    assert tiering._pinned_alloc_bytes(k4_bytes) == 16 * GB
    assert tiering._pinned_alloc_bytes(k8_bytes) == 32 * GB
    assert tiering._pinned_alloc_bytes(16 * GB) == 16 * GB
    assert tiering._pinned_alloc_bytes(100) == 4096
    assert tiering._pinned_alloc_bytes(0) == 0

    # A 26 GiB discrete host (25 GiB free after 1 GiB margin) admits K4 (16 GiB slab) but rejects K8 (32 GiB slab),
    # falling back cleanly to file/nvme streaming in auto mode and refusing explicit pinned_ram fail-closed!
    host_26g = topo(False, 3 * GB, 26 * GB, device_total_bytes=16 * GB, nvme_roots=(Path("/nvme0"),))
    d_k4_26g = tiering.select_ple_placement(host_26g, ple_bytes=k4_bytes, kv_bytes=2 * GB)
    assert d_k4_26g.active_transport == "pinned_host"
    d_k8_26g = tiering.select_ple_placement(host_26g, ple_bytes=k8_bytes, kv_bytes=2 * GB)
    assert d_k8_26g.active_transport == "fd_pread" and d_k8_26g.backing_tier == "nvme"
    assert not d_k8_26g.use_pinned_host_cache and d_k8_26g.pinned_host_cache_bytes == 0
    assert "power-of-2 slab" in d_k8_26g.reason
    with pytest.raises(ValueError, match="power-of-2 slab"):
        tiering.select_ple_placement(host_26g, ple_bytes=k8_bytes, kv_bytes=2 * GB, ple_source="pinned_ram")

    # A 64 GiB discrete host (e.g. celestia with 60 GiB free) cleanly admits BOTH K4 (16 GiB) and K8 (32 GiB).
    host_64g = topo(False, 3 * GB, 60 * GB, device_total_bytes=16 * GB, nvme_roots=(Path("/nvme0"),))
    assert tiering.select_ple_placement(host_64g, ple_bytes=k4_bytes, kv_bytes=2 * GB).active_transport == "pinned_host"
    assert tiering.select_ple_placement(host_64g, ple_bytes=k8_bytes, kv_bytes=2 * GB).active_transport == "pinned_host"

    # Explicit source overrides and fail-closed checks.
    assert tiering.select_ple_placement(rx16, ple_bytes=ple_bytes, ple_source="file").active_transport == "fd_pread"
    with pytest.raises(ValueError, match="cannot hold"):
        tiering.select_ple_placement(topo(False, 3 * GB, 4 * GB), ple_bytes=ple_bytes, ple_source="pinned_ram")
    with pytest.raises(ValueError, match="mount_root"):
        tiering.select_ple_placement(rx16, ple_bytes=ple_bytes, ple_source="rdma")

    rdma = tiering.RdmaEndpoint("ram", "rdma://store", 64 * GB, mount_root=tmp_path)
    rx_rdma = topo(False, 3 * GB, 42 * GB, rdma_store=rdma)
    d_rdma = tiering.select_ple_placement(rx_rdma, ple_bytes=ple_bytes, ple_source="rdma")
    assert (d_rdma.mode, d_rdma.active_transport, d_rdma.requested_source) == ("streaming", "rdma", "rdma")

    # Unknown KV capacity or unknown UMA status streams conservatively.
    assert tiering.select_ple_placement(topo(False, 100 * GB, 100 * GB), ple_bytes=ple_bytes).mode == "streaming"
    assert tiering.select_ple_placement(topo(None, 100 * GB, 100 * GB), ple_bytes=ple_bytes, kv_bytes=GB).mode == "streaming"


def test_embed_placement_uma_vs_discrete():
    embed_bytes = 1 * GB
    # UMA always stays resident and refuses host_ram.
    uma = topo(True, 100 * GB, 100 * GB, device_total_bytes=128 * GB)
    assert tiering.select_embed_placement(uma, embed_bytes=embed_bytes, kv_bytes=2 * GB).mode == "resident"
    with pytest.raises(ValueError, match="discrete VRAM"):
        tiering.select_embed_placement(uma, embed_bytes=embed_bytes, mode="host_ram")

    # Discrete 16 GB tight auto-offloads embed_tokens to host_ram.
    rx16_tight = topo(False, 2 * GB, 32 * GB, device_total_bytes=16 * GB)
    d = tiering.select_embed_placement(rx16_tight, embed_bytes=embed_bytes, kv_bytes=2 * GB, already_resident=True)
    assert (d.mode, d.backing_tier, d.use_pinned_host) == ("host_ram", "pinned_host", True)
    # Explicit resident override respected.
    assert tiering.select_embed_placement(rx16_tight, embed_bytes=embed_bytes, mode="resident").mode == "resident"

    # Roomy discrete 24 GB keeps embed_tokens resident in auto mode.
    gpu24 = topo(False, 10 * GB, 64 * GB, device_total_bytes=24 * GB)
    assert tiering.select_embed_placement(gpu24, embed_bytes=embed_bytes, kv_bytes=2 * GB,
                                          already_resident=True).mode == "resident"
    # Ring token embeddings always stay resident.
    assert tiering.select_embed_placement(rx16_tight, embed_bytes=embed_bytes, is_ring_embedding=True).mode == "resident"
    with pytest.raises(ValueError, match="ring token embeddings"):
        tiering.select_embed_placement(rx16_tight, embed_bytes=embed_bytes, mode="host_ram", is_ring_embedding=True)


def test_row_sources_and_rdma_mount_verification(tmp_path, monkeypatch):
    sidecar = tmp_path / "ngram_embedding.safetensors"
    _, packed, _ = write_ple_sidecar(sidecar, SMALL_TEXT_CONFIG, k=4)
    layout = qwen4_ple.read_and_validate_ple_companions(sidecar, SMALL_TEXT_CONFIG)
    rows = torch.tensor([0, 7, 3, 7], dtype=torch.long)

    # PinnedRamRowSource refuses UMA/unknown and gathers exact rows on discrete.
    for bad_uma in (True, None):
        with pytest.raises(ValueError, match="unified"):
            tiering.PinnedRamRowSource.from_sidecar(sidecar, layout, topo(bad_uma, GB, GB), pin_memory=False)
    pinned = tiering.PinnedRamRowSource.from_sidecar(sidecar, layout, topo(False, GB, GB), pin_memory=False)
    assert pinned.sidecar_identity() == (layout.file_id, layout.data_base_offset, layout.row_bytes, layout.spec.rows)
    dst = torch.empty((len(rows), packed.shape[1]), dtype=torch.int16)
    pinned.wait_gather(pinned.start_gather(rows, dst))
    assert torch.equal(dst, packed[rows])
    pinned.close()

    # FdPreadRowSource scatter + fadvise.
    advice = []
    real_fadvise = os.posix_fadvise
    monkeypatch.setattr(os, "posix_fadvise", lambda *a: advice.append(a) or real_fadvise(*a))
    fd = os.open(sidecar, os.O_RDONLY | os.O_CLOEXEC)
    try:
        src = tiering.FdPreadRowSource(fd, layout.data_base_offset, layout.row_bytes, layout.spec.rows,
                                       fadvise_dontneed=True)
        out = torch.empty_like(dst)
        src.wait_gather(src.start_gather(rows, out))
        assert torch.equal(out, packed[rows])
        assert advice[0][3] == os.POSIX_FADV_RANDOM and advice[-1][3] == os.POSIX_FADV_DONTNEED
        src.close()
        with pytest.raises(RuntimeError, match="closed"):
            src.start_gather(rows, out)
    finally:
        os.close(fd)

    # RdmaRowSource mount verification: distinct mirror requires valid SHA-256 and stays inside mount_root.
    mount = tmp_path / "rdma_mount"
    mount.mkdir()
    mirror = mount / sidecar.name
    raw = sidecar.read_bytes()
    mirror.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()

    ep_no_sha = tiering.RdmaEndpoint("ram", "rdma://store", GB, mount_root=mount)
    with pytest.raises(ValueError, match="tier rdma is required, but the file is served by"):
        tiering.RdmaRowSource.from_mount(ep_no_sha, sidecar, layout)
    proved = []
    monkeypatch.setattr(tiering, "require_tier", lambda fd, tier, label: proved.append((os.fstat(fd).st_ino, tier)))
    with pytest.raises(ValueError, match="expected_file_sha256"):
        tiering.RdmaRowSource.from_mount(ep_no_sha, sidecar, layout)

    ep_bad_sha = tiering.RdmaEndpoint("ram", "rdma://store", GB, mount_root=mount, expected_file_sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        tiering.RdmaRowSource.from_mount(ep_bad_sha, sidecar, layout)

    ep_ok = tiering.RdmaEndpoint("ram", "rdma://store", GB, mount_root=mount, expected_file_sha256=digest)
    rdma_src = tiering.RdmaRowSource.from_mount(ep_ok, sidecar, layout)
    assert rdma_src.available and proved[-1] == (mirror.stat().st_ino, "rdma") and rdma_src._fd is not None
    rdma_out = torch.empty_like(dst)
    rdma_src.wait_gather(rdma_src.start_gather(rows, rdma_out))
    assert torch.equal(rdma_out, packed[rows])
    rdma_src.close()

    # Symlink escaping mount_root is refused.
    escape = mount / "escape.safetensors"
    escape.symlink_to(sidecar)
    with pytest.raises(ValueError, match="escapes mount_root"):
        tiering.RdmaRowSource.from_mount(ep_ok, sidecar, layout, remote_path=escape)
