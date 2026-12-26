"""Storage classification, RDMA transport proof, gather ownership and fabric selection."""

import fcntl
import gc
import os
import socket
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor, thread

import pytest
import torch

from vllm_pqx import tiering

XPRT = "\txprt:\t{} 0 0 1 0 0 5 5 0\n"


def stats(tmp_path, reads, transports=("rdma", "rdma"), mount="/store"):
    text = "device rootfs mounted on / with fstype rootfs\n"
    text += f"device srv:/export mounted on {mount} with fstype nfs4 statvers=1.1\n\topts:\tro,proto=rdma\n"
    text += f"\tbytes:\t10 0 20 0 {reads} 0 3 0\n" + "".join(XPRT.format(t) for t in transports)
    path = tmp_path / "mountstats"
    path.write_text(text)
    return path


def test_storage_kind_comes_from_the_mount_table(tmp_path, monkeypatch):
    sysfs, table = tmp_path / "sys", tmp_path / "mountinfo"
    (sysfs / "class/block").mkdir(parents=True)
    (sysfs / "devices/pci/nvme/nvme0n1/nvme0n1p2").mkdir(parents=True)
    os.symlink("../../devices/pci/nvme/nvme0n1/nvme0n1p2", sysfs / "class/block/nvme0n1p2")
    (sysfs / "devices/pci/nvme/nvme1n1").mkdir(parents=True)
    os.symlink("../../devices/pci/nvme/nvme1n1", sysfs / "class/block/nvme1n1")
    (sysfs / "class/block/dm-3/slaves").mkdir(parents=True)
    os.symlink("../../nvme0n1p2", sysfs / "class/block/dm-3/slaves/nvme0n1p2")

    (sysfs / "devices/pci/ata1/sdz1").mkdir(parents=True)
    os.symlink("../../devices/pci/ata1/sdz1", sysfs / "class/block/sdz1")
    for mapped, slaves in (("dm-4", ("nvme0n1p2", "sdz1")), ("dm-5", ("dm-3",)), ("dm-6", ("dm-4",))):
        (sysfs / f"class/block/{mapped}/slaves").mkdir(parents=True)
        for slave in slaves:
            os.symlink(f"../../{slave}", sysfs / f"class/block/{mapped}/slaves/{slave}")
    for pool, members in (("a", ("nvme0n1p2", "dm-3")), ("b", ("nvme1n1", "sdz1"))):
        (sysfs / f"fs/btrfs/{pool}/devices").mkdir(parents=True)
        for member in members:
            os.symlink(f"../../../../class/block/{member}", sysfs / f"fs/btrfs/{pool}/devices/{member}")
    monkeypatch.setattr(tiering, "mount_id", lambda fd: 36)

    def kind(fstype, opts, ro="rw", source="/dev/sdz1"):
        # Another mount at the same place and a wrong device number: only the mount ID of the open file decides.
        table.write_text(f"136 0 0:77 / /m rw - tmpfs tmpfs rw\n36 35 0:77 / /m {ro},relatime shared:1 - {fstype} {source} {opts}\n"
                         "37 35 0:77 / /m rw - tmpfs tmpfs rw\n")
        return tiering.storage_of(tmp_path, mountinfo=table, sysfs=sysfs)

    assert kind("nfs4", "rw,vers=4.2,proto=rdma,port=20049").kind == "rdma"
    assert kind("nfs4", "rw,vers=4.2,proto=tcp").kind == "nfs"
    assert kind("tmpfs", "rw").kind == "ram"
    assert kind("ext4", "rw").kind == "disk"
    assert kind("ext4", "rw", source="/dev/nvme0n1p2").kind == "nvme"
    assert kind("ext4", "rw", source="/dev/dm-5").kind == "nvme"  # NVMe below two mapped devices.
    assert {kind("ext4", "rw", source=f"/dev/{d}").kind for d in ("dm-4", "dm-6")} == {"disk"}  # One slow member decides.
    assert kind("btrfs", "rw", source="/dev/nvme0n1p2").kind == "nvme"  # Every member of the pool is NVMe.
    assert kind("btrfs", "rw", source="/dev/nvme1n1").kind == "disk"
    for folder in ("fs/btrfs/a/devices", "class/block/dm-3/slaves"):
        missing = sysfs / folder / "nvme9n1"
        missing.symlink_to(sysfs / "class/block/nvme9n1")
        assert kind("btrfs", "rw", source="/dev/nvme0n1p2").kind == "disk"
        missing.unlink()
    assert kind("nfs4", "ro,proto=rdma").read_only and kind("ext4", "rw", ro="ro").read_only
    table.write_text("")
    with pytest.raises(ValueError, match="mount 36 is not in the mount table"):
        tiering.storage_of(tmp_path, mountinfo=table)


@pytest.mark.parametrize("fstype,source", [
    ("zfs", "nvmepool"), ("zfs", "tank/nvme"), ("virtiofs", "nvme-models"),
    ("fuse.sshfs", "host:/srv/nvme"), ("ext4", "/dev/mapper/nvme_vg-models"),
])
def test_nvme_requires_a_block_device(tmp_path, monkeypatch, fstype, source):
    table = tmp_path / "mountinfo"
    table.write_text(f"36 35 0:77 / /m rw - {fstype} {source} rw\n")
    monkeypatch.setattr(tiering, "mount_id", lambda fd: 36)
    classify = tiering.storage_of
    monkeypatch.setattr(tiering, "storage_of", lambda fd: classify(fd, mountinfo=table, sysfs=tmp_path))
    with table.open() as file:
        assert tiering.storage_of(file.fileno()).kind == "disk"
        with pytest.raises(ValueError, match="tier nvme is required, but the file is served by disk"):
            tiering.require_tier(file.fileno(), "nvme", "table")


def test_the_mount_of_an_open_file_is_read_from_the_kernel():
    """procfs is a mount of its own on every Linux host, so its ID must differ from the ID of the test file's mount."""
    with open("/proc/self/stat") as proc, open(__file__) as here:
        assert tiering.storage_of(proc.fileno()).fstype == "proc" and tiering.storage_of(proc.fileno()).mount == "/proc"
        assert tiering.mount_id(proc.fileno()) != tiering.mount_id(here.fileno())


def test_rdma_proof_needs_transport_bytes(tmp_path, monkeypatch):
    assert tiering.rdma_bytes_read("/store", mountstats=stats(tmp_path, 123)) == 123
    for transports in (("tcp",), ("rdma", "tcp"), ()):
        with pytest.raises(ValueError, match="not rdma"):
            tiering.rdma_bytes_read("/store", mountstats=stats(tmp_path, 1, transports))
    with pytest.raises(ValueError, match="0 NFS mounts at /other"):
        tiering.rdma_bytes_read("/other", mountstats=stats(tmp_path, 1))
    twice = stats(tmp_path, 1)
    twice.write_text(twice.read_text() * 2)
    with pytest.raises(ValueError, match="2 NFS mounts at /store"):
        tiering.rdma_bytes_read("/store", mountstats=twice)


def test_rdma_is_proved_on_the_serving_descriptor(tmp_path, monkeypatch):
    """The kernel's direct read and byte counter are simulated; the test checks what the proof accepts."""
    path = tmp_path / "file"
    path.write_bytes(bytes(6000))
    fd = os.open(path, os.O_RDONLY)
    with pytest.raises(ValueError, match="not RDMA"):
        tiering.prove_rdma(fd)
    monkeypatch.setattr(tiering, "storage_of", lambda f: tiering.Storage("rdma", "/store", "nfs4", "srv:/export", True))
    served, reads = {"short": 0, "moved": 6000, "bytes": 100}, []

    def direct(f, buffers, offset):
        reads.append((f, len(buffers[0]), offset, bool(fcntl.fcntl(f, fcntl.F_GETFL) & os.O_DIRECT)))
        served["bytes"] += served["moved"]
        return 6000 - served["short"]

    set_flags = fcntl.fcntl
    monkeypatch.setattr(tiering, "rdma_bytes_read", lambda m: served["bytes"])
    monkeypatch.setattr(os, "preadv", direct)
    state = {"flags": set_flags(fd, fcntl.F_GETFL)}  # A temporary file system may have no O_DIRECT.

    def control(f, command, value=0):
        assert f == fd
        if command == fcntl.F_SETFL:
            state["flags"] = value
        return state["flags"]

    monkeypatch.setattr(fcntl, "fcntl", control)
    before = state["flags"]
    assert tiering.require_tier(fd, "rdma", "x") == {"source": "srv:/export", "mount": "/store", "read_bytes": 6000, "transport_bytes": 6000}
    assert reads == [(fd, 6000, 0, True)] and state["flags"] == before
    for change, match in (({"short": 1}, "short direct read, 5999 B of 6000 B"), ({"moved": 0}, "moved 0 B"), ({"moved": -5}, "moved -5 B")):
        saved = dict(served)
        served.update(change)
        with pytest.raises(ValueError, match=match):
            tiering.prove_rdma(fd)
        served.update({k: saved[k] for k in change})
    assert state["flags"] == before
    with pytest.raises(ValueError, match="x: tier nvme is required, but the file is served by rdma"):
        tiering.require_tier(fd, "nvme", "x")
    os.close(fd)
    empty = tmp_path / "empty"
    empty.touch()
    with open(empty) as file:
        monkeypatch.setattr(fcntl, "fcntl", set_flags)
        with pytest.raises(ValueError, match="empty file"):
            tiering.prove_rdma(file.fileno())


def test_rdma_source_without_transport_can_close_twice():
    source = tiering.RdmaRowSource(tiering.RdmaEndpoint("r", "rdma://r", 0))
    source.close()
    source.close()


def test_unknown_gather_handles_are_refused(tmp_path):
    path = tmp_path / "rows"
    path.write_bytes(bytes(range(240)))
    fd = os.open(path, os.O_RDONLY)
    source = tiering.FdPreadRowSource(fd, 0, 4, 60)
    out = torch.empty((2, 2), dtype=torch.int16)
    handle = source.start_gather(torch.tensor([1, 5]), out)
    with pytest.raises(ValueError, match="unknown, stale"):
        source.wait_gather(object())
    source.wait_gather(handle)
    with pytest.raises(ValueError, match="unknown, stale"):
        source.wait_gather(handle)
    source.close()
    os.close(fd)

    class Transport:
        def read_rows(self, rows, dst):
            return 1

        def wait(self, handle):
            pass

        def close(self):
            pass

    remote = tiering.RdmaRowSource(tiering.RdmaEndpoint("r", "rdma://r", 0), transport=Transport())
    with pytest.raises(ValueError, match="unknown, stale"):
        remote.wait_gather(object())
    remote.wait_gather(remote.start_gather(torch.tensor([1]), out))
    remote.close()
    remote.close()


def test_new_reader_defers_collection_before_its_first_task(monkeypatch):
    submitted, order, worker = threading.Event(), [], thread._worker

    def finalize():
        order.append(pool.defer([job], lambda: order.append("released")))

    def collect_first(*args):
        assert submitted.wait(30)
        owner = threading.Event()
        owner.cycle = owner
        weakref.finalize(owner, finalize)
        del owner
        gc.collect()
        worker(*args)

    monkeypatch.setattr(thread, "_worker", collect_first)
    with tiering._ReaderPool(1, "reader") as pool:
        job = pool.submit(order.append, "read")
        submitted.set()
        job.result(timeout=30)
    assert order == [True, "read", "released"]


def test_reader_gc_takes_a_snapshot_before_unpacking_gathers():
    unpacking, registered, released = threading.Event(), threading.Event(), threading.Event()
    first = Future()

    class Gather:
        def __iter__(self):
            unpacking.set()
            assert registered.wait(30)
            return iter((first, ()))

    source = tiering.FdPreadRowSource(-1, 0, 2, 1, random_access=False)
    source._gathers.live[object()] = Gather()
    source._gathers.live[object()] = [None, ()]  # A launch has not returned its future yet.
    with tiering._ReaderPool(1, "reader") as source._pool:
        deferred = source._pool.submit(tiering._defer_reader_gc, source, released.set)
        assert unpacking.wait(30)
        source._gathers.start(Future)
        registered.set()
        assert deferred.result(timeout=30) and not released.is_set()
        first.set_result(None)
        assert released.is_set()


class Held:
    """A transport and a native extension whose reads end only when the test says so."""

    def __init__(self):
        self.events, self.waiting, self.done, self.refs = [], threading.Event(), threading.Event(), None

    def read_rows(self, rows, dst):
        self.refs = [weakref.ref(rows), weakref.ref(dst)]
        self.events.append("start")
        return 7

    def ngram_gather_start_cpu(self, fd, base, width, rows, first, count, dst):
        self.fd = fd
        return self.read_rows(rows, dst)

    def wait(self, handle):
        assert handle == 7
        self.waiting.set()
        assert self.done.wait(30)
        os.fstat(self.fd) if hasattr(self, "fd") else None  # The descriptor of a read in flight is open.
        self.events.append("landed")

    ngram_gather_wait_cpu = wait

    def close(self):
        self.events.append("transport closed")


class Contended:
    """A lock that reports a caller that has to wait for it."""

    def __init__(self, lock, blocked):
        self.lock, self.blocked = lock, blocked

    def __enter__(self):
        if not self.lock.acquire(blocking=False):
            self.blocked.set()
            self.lock.acquire()

    def __exit__(self, *exc):
        self.lock.release()


@pytest.mark.parametrize("kind", ("transport", "descriptor", "mirror"))
def test_close_waits_for_a_gather_that_another_thread_waits_for(tmp_path, kind):
    held, endpoint = Held(), tiering.RdmaEndpoint("r", "rdma://r", 0)
    path = tmp_path / "rows"
    path.write_bytes(bytes(240))
    fd = os.open(path, os.O_RDONLY)
    if kind == "transport":
        source = tiering.RdmaRowSource(endpoint, transport=held)
    else:
        source = tiering.FdPreadRowSource(fd, 0, 4, 60, ext=held)
        if kind == "mirror":
            inner, source = source, tiering.RdmaRowSource(endpoint)
            source._fd, source._inner = fd, inner
            source._own(fd, inner, None, None)
    handle = source.start_gather(torch.tensor([1, 5]), torch.empty((2, 2), dtype=torch.int16))
    assert all(r() is not None for r in held.refs)  # The source keeps the IDs and the destination.
    waiter = threading.Thread(target=source.wait_gather, args=(handle,))
    waiter.start()
    assert held.waiting.wait(30)
    blocked, gathers = threading.Event(), source._inner._gathers if kind == "mirror" else source._gathers
    gathers.lock = Contended(gathers.lock, blocked)
    closer = threading.Thread(target=lambda: (source.close(), held.events.append("closed")))
    closer.start()
    assert blocked.wait(30)  # The close has found the lock of the waiting thread.
    assert held.events == ["start"] and all(r() is not None for r in held.refs)
    held.done.set()
    waiter.join(30), closer.join(30)
    assert held.events == ["start", "landed", *(["transport closed"] if kind == "transport" else []), "closed"]
    with pytest.raises((RuntimeError, ValueError)):
        source.start_gather(torch.tensor([1]), torch.empty((1, 2), dtype=torch.int16))
    if kind == "mirror":
        with pytest.raises(OSError):
            os.fstat(fd)
    else:
        os.close(fd)


def test_a_lost_source_waits_for_its_gather_before_the_transport_closes(tmp_path):
    held = Held()
    held.done.set()
    source = tiering.RdmaRowSource(tiering.RdmaEndpoint("r", "rdma://r", 0), transport=held)
    source.start_gather(torch.tensor([1]), torch.empty((1, 2), dtype=torch.int16))
    assert all(r() is not None for r in held.refs)
    del source
    gc.collect()
    assert held.events == ["start", "landed", "transport closed"] and all(r() is None for r in held.refs)


def test_a_failed_start_leaves_nothing_behind(tmp_path):
    held = Held()
    held.read_rows = lambda rows, dst: (_ for _ in ()).throw(OSError("refused"))
    source = tiering.RdmaRowSource(tiering.RdmaEndpoint("r", "rdma://r", 0), transport=held)
    with pytest.raises(OSError, match="refused"):
        source.start_gather(torch.tensor([1]), torch.empty((1, 2), dtype=torch.int16))
    source.close()
    assert held.events == ["transport closed"]


def test_an_interrupted_wait_returns_only_after_the_read_ended(monkeypatch):
    pool, release, landed = ThreadPoolExecutor(1), threading.Event(), []
    future, real, calls = pool.submit(lambda: (release.wait(30), landed.append(1))), tiering.futures_wait, []

    def interrupted(futures):
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        release.set()
        return real(futures)

    monkeypatch.setattr(tiering, "futures_wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tiering.settle([future])
    assert landed == [1] and len(calls) == 2
    pool.shutdown()


def test_a_failed_submit_waits_for_the_call_that_it_started(monkeypatch):
    began, release, landed, real = threading.Event(), threading.Event(), [], tiering.futures_wait

    class Pool:
        def submit(self, run):  # A free thread takes the queue entry before the executor finds that it cannot start another.
            threading.Thread(target=run).start()
            assert began.wait(30)
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(tiering, "futures_wait", lambda futures: release.set() or real(futures))
    with pytest.raises(RuntimeError, match="can't start"):
        tiering.submit(Pool(), lambda: (began.set(), release.wait(30), landed.append(1)))
    assert landed == [1]


def test_fabric_is_found_by_route(tmp_path, monkeypatch):
    for name, port, rates in (("eth9", 1, ("40", "200")), ("eth8", 0, ("100",))):
        for number, rate in enumerate(rates, 1):  # The second port of one dual-port function.
            ports = tmp_path / f"class/net/{name}/device/infiniband/rdma_{name}/ports/{number}"
            ports.mkdir(parents=True)
            (ports / "rate").write_text(f"{rate} Gb/sec (4X HDR)\n")
        (tmp_path / f"class/net/{name}/dev_port").write_text(f"{port}\n")
    here = socket.gethostbyname("localhost")
    monkeypatch.setattr(tiering, "_ipv4", lambda n: {"eth9": here}.get(n))
    assert tiering.fabric_to(here, sysfs=tmp_path) == {
        "local": here, "netdev": "eth9", "rdma_device": "rdma_eth9", "port": 2, "gbps": 200.0}
    (tmp_path / "class/net/eth9/device/infiniband/rdma_other").mkdir()
    with pytest.raises(ValueError, match="several RDMA devices"):
        tiering.fabric_to(here, sysfs=tmp_path)
    monkeypatch.setattr(tiering, "_ipv4", lambda n: None)
    assert tiering.fabric_to(here, sysfs=tmp_path)["rdma_device"] is None


def test_cleanup_runs_every_step_and_never_hides_an_interrupt():
    ran = []

    def step(name, error=None):
        def run():
            ran.append(name)
            if error:
                raise error
        return run

    with pytest.raises(OSError, match="first"):
        tiering.run_all([step(1), step(2, OSError("first")), step(3, ValueError("second")), step(4)])
    with pytest.raises(KeyboardInterrupt):
        tiering.run_all([step(5, OSError("first")), step(6, KeyboardInterrupt()), step(7)])
    assert ran == [1, 2, 3, 4, 5, 6, 7]
