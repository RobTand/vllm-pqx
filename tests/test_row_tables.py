"""File-backed row tables: identity, exact reads, stale handles, cancellation, chunking and decode."""

import gc
import hashlib
import json
import os
import struct
import threading
import weakref
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

import _oracle
import _checkpoint
from _dsv41 import ring_dequant
from test_release import load, record_hashes, seal
from vllm_pqx import dsv41_model, dsv41_tables, release, row_tables as rt, tiering

DTYPE = {"BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I16": 2, "F16": 2, "I64": 8}


def write(path, tensors, pad=0, metadata=None, edit=None):
    """tensors: name -> (wire dtype, shape, bytes)."""
    head, at = {"__metadata__": metadata or {"format": "pt"}}, 0
    for name, (dtype, shape, raw) in tensors.items():
        head[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + len(raw)]}
        at += len(raw)
    if edit:
        edit(head)
    raw = json.dumps(head).encode() + b" " * pad
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(t[2] for t in tensors.values()))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_engram(tmp_path, owner="layers.1.engram.embed", rows=97, dim=64, seed=0, name="L1"):
    g = torch.Generator().manual_seed(seed)
    values = torch.randint(0, 127, (rows, dim), dtype=torch.uint8, generator=g)
    scales = torch.randint(100, 140, (rows, dim // 32), dtype=torch.uint8, generator=g)
    path = tmp_path / f"{name}.safetensors"
    sha = write(path, {f"{owner}.weight": ("F8_E4M3", (rows, dim), values.numpy().tobytes()),
                       "other": ("BF16", (3,), b"abcdef"),
                       f"{owner}.scale": ("F8_E8M0", (rows, dim // 32), scales.numpy().tobytes())})
    return path, sha, rt.TableSpec(owner, rows, dim, "e4m3_ue8m0"), values, scales


def bf16(tmp_path, rows=50, dim=16):
    data = torch.randn(rows, dim, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    path = tmp_path / "embed.safetensors"
    sha = write(path, {"embed.weight": ("BF16", (rows, dim), data.view(torch.uint8).numpy().tobytes())}, pad=5)
    return path, sha, rt.TableSpec("embed", rows, dim, "bf16"), data


def here(path):
    """The storage that really holds the test's files."""
    return tiering.storage_of(path).kind


def opened(path, spec, sha, **kwargs):
    return rt.RowTable(rt.OpenTable(path, spec, sha, here(path)), **kwargs)


class Native:
    """pqx_ext's start and wait pair. Reads land only while the gate is open, and a handle is good for one wait."""

    def __init__(self):
        self.jobs, self.fail, self.landed, self.inline, self.gate = {}, set(), [], [], threading.Event()
        self.waited = threading.Event()  # A caller has entered the wait of a read.
        self.gate.set()

    def ngram_gather_start_cpu(self, fd, base, width, ids, first, rows, out, inline_runs=0):
        assert out.device.type == ids.device.type == "cpu"
        assert out.is_contiguous() and out.size(1) * out.element_size() == width and out.size(0) == len(ids)
        if not len(ids):
            return 0
        key, wanted = len(self.jobs) + 1, ids.tolist()
        self.inline.append(len(ids) <= inline_runs)

        def work():
            assert self.gate.wait(30)
            view = memoryview(out.numpy()).cast("B")
            for i, row in enumerate(wanted):
                view[i * width:(i + 1) * width] = os.pread(fd, width, base + row * width)
            self.landed.append(key)

        self.jobs[key] = threading.Thread(target=work)
        self.jobs[key].start()
        return key

    def ngram_gather_wait_cpu(self, key):
        self.waited.set()
        self.jobs.pop(key).join() if key in self.jobs else pytest.fail(f"handle {key} was waited for twice")
        self.jobs[f"done {key}"] = None  # Keeps the numbers unique.
        if key in self.fail:
            raise RuntimeError(f"pread failed {key}")


@pytest.mark.parametrize("ext", (None, "native"))
@pytest.mark.parametrize("budget", (2 * 66, 7 * 2 * 66, 1 << 20))
def test_two_plane_rows_are_exact_in_caller_order(tmp_path, ext, budget):
    path, sha, spec, values, scales = raw_engram(tmp_path)
    table = opened(path, spec, sha, budget_bytes=budget, ext=Native() if ext else None)
    ids = torch.randint(0, spec.rows, (40, 3), generator=torch.Generator().manual_seed(2))
    ids[1] = ids[0]  # duplicates keep their places
    packed = table.finish(table.start(ids))
    flat = ids.reshape(-1)
    assert torch.equal(packed, torch.cat((values[flat], scales[flat]), 1))
    want = [_oracle.engram_row(values[i].tolist(), scales[i].tolist()) for i in flat.tolist()]
    assert table.decode(packed).tolist() == want  # Four significant bits: BF16 is exact.
    assert table.staging_bytes <= budget
    fixed = torch.zeros_like(packed)
    address = fixed.data_ptr()
    table.finish(table.start(ids.flip(0)), out=fixed)
    assert fixed.data_ptr() == address and torch.equal(fixed, packed.view(40, 3, -1).flip(0).reshape(120, -1))
    empty = table.start(ids[:0])
    assert empty.inverse is None and not empty.flights
    assert torch.equal(table.finish(empty), packed[:0])
    table.close()


def test_every_value_and_scale_byte_decodes_as_defined(tmp_path):
    path, sha, spec, *_ = raw_engram(tmp_path)
    table = opened(path, spec, sha)
    codes = torch.tensor([c for c in range(256) if c & 127 != 127] + [0] * 2, dtype=torch.uint8).view(4, 64)
    for scale in (0, 1, 7, 100, 127, 200, 246):  # 448 * 2^119 is the largest product below 2^128.
        packed = torch.cat((codes, torch.full((4, 2), scale, dtype=torch.uint8)), 1)
        want = [_oracle.engram_row(row.tolist(), [scale] * 2) for row in codes]
        assert table.decode(packed, torch.float32).tolist() == want, scale
        assert scale in (1, 7) or table.decode(packed).tolist() == want, scale  # Below 2^-126, BF16 drops bits.
    zero = torch.cat((codes, torch.zeros((4, 2), dtype=torch.uint8)), 1)
    assert not table.decode(zero).any()  # Stock vLLM gives 0 for exponent byte 0, not 2^-127.
    table.close()


@pytest.mark.parametrize("ext", (None, "native"))
def test_a_scale_that_is_not_finite_is_refused_before_publication(tmp_path, ext):
    g = torch.Generator().manual_seed(5)
    values, scales = torch.randint(0, 127, (9, 64), dtype=torch.uint8, generator=g), torch.full((9, 2), 120, dtype=torch.uint8)
    scales[7, 1] = 255
    path = tmp_path / "bad.safetensors"
    sha = write(path, {"t.weight": ("F8_E4M3", (9, 64), values.numpy().tobytes()), "t.scale": ("F8_E8M0", (9, 2), scales.numpy().tobytes())})
    table = opened(path, rt.TableSpec("t", 9, 64, "e4m3_ue8m0"), sha, budget_bytes=2 * 2 * 66, ext=Native() if ext else None)
    out = torch.full((9, 66), 3, dtype=torch.uint8)
    with pytest.raises(ValueError, match="scale that is not finite"):
        table.finish(table.start(torch.arange(9)), out=out)
    assert (out == 3).all()
    assert torch.equal(table.finish(table.start(torch.arange(7)))[:, :64], values[:7])  # The table still works.
    table.close()


def test_payload_change_with_equal_shape_is_refused(tmp_path):
    path, sha, spec, *_ = raw_engram(tmp_path)
    blob = bytearray(path.read_bytes())
    blob[-1] ^= 1
    path.write_bytes(blob)
    with pytest.raises(ValueError, match="sha256 differs"):
        rt.OpenTable(path, spec, sha, here(path))
    with pytest.raises(ValueError, match="trusted sha256 is required"):
        rt.OpenTable(path, spec, None, here(path))


def test_header_is_parsed_from_the_hashed_buffer(tmp_path, monkeypatch):
    """A file swapped between two reads cannot supply a header that the digest does not cover."""
    path, sha, spec, *_ = raw_engram(tmp_path)
    good, reads = path.read_bytes(), []
    real = os.pread

    def pread(fd, n, offset):
        reads.append((offset, n))
        return real(fd, n, offset)

    monkeypatch.setattr(os, "pread", pread)
    table = rt.OpenTable(path, spec, sha, here(path))
    header = 8 + struct.unpack("<Q", good[:8])[0]
    assert [r for r in reads if r[0] < header] == [(0, 8), (8, header - 8)]  # read once, then hashed and parsed
    table.close()


@pytest.mark.parametrize("change, match", (
    ({"rows": 96}, "expected F8_E4M3"), ({"dim": 32}, "expected F8_E4M3"), ({"owner": "layers.14.engram.embed"}, "expected"),
    ({"codec": "bf16"}, "expected BF16"), ({"codec": "x"}, "unknown codec")))
def test_a_table_accepts_only_its_own_declared_layout(tmp_path, change, match):
    path, sha, spec, *_ = raw_engram(tmp_path)
    fields = {f: getattr(spec, f) for f in ("owner", "rows", "dim", "codec")} | change
    with pytest.raises(ValueError, match=match):
        rt.OpenTable(path, rt.TableSpec(**fields), sha, here(path))


def test_stale_foreign_and_repeated_ops_are_refused(tmp_path):
    a = opened(*[(x := raw_engram(tmp_path, name="a"))[i] for i in (0, 2, 1)])
    b = opened(*[(y := raw_engram(tmp_path, name="b", seed=1))[i] for i in (0, 2, 1)])
    ids = torch.arange(5)
    op_a, op_b = a.start(ids), b.start(ids)
    with pytest.raises(ValueError, match="stale, foreign or completed"):
        a.finish(op_b)
    assert torch.equal(a.finish(op_a)[:, :64], x[3][:5]) and torch.equal(b.finish(op_b)[:, :64], y[3][:5])
    for bad in (op_a, None, object()):
        with pytest.raises(ValueError, match="stale, foreign or completed"):
            a.finish(bad)
    late = a.start(ids)
    a.cancel(late)
    with pytest.raises(ValueError, match="stale"):
        a.finish(late)
    with pytest.raises(ValueError, match="out of range"):
        a.start(torch.tensor([97]))
    with pytest.raises(ValueError, match="out of range"):
        a.start(torch.tensor([-1]))
    a.close(), b.close()
    with pytest.raises(ValueError, match="closed"):
        a.start(ids)


def blocked(call, waited):
    """Run call on another thread and show that it waits for the reads. waited is set at the entry of that wait."""
    result = []

    def run():
        try:
            result.append(call())
        except Exception as exc:
            result.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert waited.wait(30) and not result
    return lambda: (thread.join(30), result)[1]


@pytest.mark.parametrize("how", ("cancel", "close", "next step"))
def test_late_reads_end_before_the_slabs_are_used_again(tmp_path, how):
    """A step that failed between start and finish leaves a read in flight."""
    path, sha, spec, values, _ = raw_engram(tmp_path)
    native = Native()
    table = opened(path, spec, sha, budget_bytes=4 * 66 * 2, ext=native)
    native.gate.clear()
    late, fd = table.start(torch.arange(8)), table._io.table.fd
    finish = blocked({"cancel": lambda: table.cancel(late), "close": table.close, "next step": lambda: table.start(torch.arange(20, 28))}[how],
                     native.waited)
    assert native.landed == [] and os.fstat(fd)
    native.gate.set()
    op, = finish()
    assert sorted(native.landed)[:4] == [1, 2, 3, 4]  # Two slabs of two planes.
    if how == "close":
        with pytest.raises(OSError):
            os.fstat(fd)
        return
    with pytest.raises(ValueError, match="stale"):
        table.finish(late)
    assert torch.equal(table.finish(op or table.start(torch.arange(20, 28)))[:, :64], values[20:28])
    table.close()


def test_a_failed_plane_read_raises_after_every_plane_landed(tmp_path):
    path, sha, spec, values, _ = raw_engram(tmp_path)
    native = Native()
    table = opened(path, spec, sha, ext=native)
    op = table.start(torch.arange(4))
    native.fail.add(1)  # The first of the two planes.
    with pytest.raises(RuntimeError, match="pread failed 1"):
        table.finish(op)
    assert sorted(native.landed) == [1, 2] and table._io.op is None
    assert torch.equal(table.finish(table.start(torch.arange(4)))[:, :64], values[:4])
    cancelled = table.start(torch.arange(4))
    native.fail.update(range(1, 100))
    with pytest.raises(RuntimeError, match="pread failed"):  # A drain reports its error and still frees the table.
        table.cancel(cancelled)
    native.fail.clear()
    assert torch.equal(table.finish(table.start(torch.arange(4)))[:, :64], values[:4])
    table.close()


def test_a_launch_that_fails_after_the_first_plane_keeps_no_read(tmp_path):
    path, sha, spec, values, _ = raw_engram(tmp_path)
    native, real = Native(), Native.ngram_gather_start_cpu
    table = opened(path, spec, sha, ext=native)
    native.ngram_gather_start_cpu = lambda *a, **k: real(native, *a, **k) if not native.jobs else (_ for _ in ()).throw(OSError("no memory"))
    with pytest.raises(OSError, match="no memory"):
        table.start(torch.arange(4))
    assert native.landed == [1] and table._io.op is None
    del native.ngram_gather_start_cpu
    assert torch.equal(table.finish(table.start(torch.arange(4)))[:, :64], values[:4])
    table.close()


def test_a_read_that_a_failed_submit_left_in_the_queue_never_runs(tmp_path, monkeypatch, one_pool_thread):
    """The second submit queues its read, then finds no thread. The first read still writes to the slab."""
    path, sha, spec, values, _ = raw_engram(tmp_path)
    table, held, waited, ran = opened(path, spec, sha), threading.Event(), threading.Event(), []
    read, settle = rt._Io._read, rt.settle

    def slow(io, view, rows, k, *args):
        assert held.wait(30)
        read(io, view, rows, k, *args)
        ran.append(k)

    monkeypatch.setattr(rt._Io, "_read", slow)
    monkeypatch.setattr(rt, "settle", lambda futures: waited.set() or settle(futures))
    finish = blocked(lambda: table.start(torch.arange(4)), waited)
    slab = table._io.slabs[0][0]
    held.set()
    error, = finish()
    assert "can't start new thread" in str(error) and ran == [0] and table._io.op is None
    slab.fill_(7)  # The next step owns the slab.
    table._io.pool.submit(int).result(30)  # The one thread has passed the queue entry of the refused read.
    assert ran == [0] and (slab == 7).all()
    one_pool_thread.undo()
    assert torch.equal(table.finish(table.start(torch.arange(4)))[:, :64], values[:4])
    table.close()


@pytest.mark.parametrize("during", ("finish", "close"))
def test_an_interrupted_wait_retires_the_table(tmp_path, during):
    """After an interrupt nobody knows if the last read has ended, so its memory is never used again."""
    path, sha, spec, *_ = raw_engram(tmp_path)
    native = Native()
    table = opened(path, spec, sha, ext=native)
    op, fd = table.start(torch.arange(4)), table._io.table.fd
    native.ngram_gather_wait_cpu = lambda key: (_ for _ in ()).throw(KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        table.finish(op) if during == "finish" else table.close()
    with pytest.raises(ValueError, match="closed"):
        table.start(torch.arange(4))
    assert table._io in rt._RETIRED and table._io.retired_op is op
    table.close()
    os.fstat(fd)  # A late read still finds its own file behind the descriptor.
    for job in native.jobs.values():
        job.join()
    rt._RETIRED.remove(table._io)


def test_pageable_inverse_transfer_blocks(tmp_path, monkeypatch):
    path, sha, spec, data = bf16(tmp_path)
    table = opened(path, spec, sha)
    op = table.start(torch.tensor([3, 1, 3]))
    transfer, calls = op.inverse.to, []

    def copy(device, *, non_blocking=False):
        calls.append((device, non_blocking))
        return transfer(device, non_blocking=non_blocking)

    monkeypatch.setattr(op.inverse, "to", copy)
    assert torch.equal(table.decode(table.finish(op)), data[[3, 1, 3]])
    assert calls == [(table.device, False)]
    table.close()


def test_sync_before_slab_reuse_cpu(tmp_path, monkeypatch):
    path, sha, spec, data = bf16(tmp_path)
    native, trace = Native(), []
    table = opened(path, spec, sha, ext=native, budget_bytes=2 * spec.row_bytes)
    start = native.ngram_gather_start_cpu
    slabs = {plane.data_ptr(): i for i, (plane,) in enumerate(table._io.slabs)}

    def fence(slab, device):
        table._io.events[slab] = NS(synchronize=lambda: trace.append(("sync", slab)))

    def read(fd, base, width, ids, first, rows, out):
        trace.append(("read", slabs[out.data_ptr()]))
        return start(fd, base, width, ids, first, rows, out)

    monkeypatch.setattr(table._io, "fence", fence)
    monkeypatch.setattr(native, "ngram_gather_start_cpu", read)
    assert torch.equal(table.decode(table.finish(table.start(torch.arange(4)))), data[:4])
    assert trace == [("read", 0), ("read", 1), ("sync", 0), ("read", 0), ("sync", 1), ("read", 1)]
    table.close()


def test_a_failed_copy_is_fenced_before_the_slab_is_free(tmp_path, monkeypatch):
    """The second plane cannot be copied, while the copy of the first one may still run on the device."""
    path, sha, spec, *_ = raw_engram(tmp_path)
    table, fenced = opened(path, spec, sha), []
    monkeypatch.setattr(rt._Io, "fence", lambda io, slab, device: fenced.append((slab, io.op is not None)))
    op = table.start(torch.arange(4))
    table._io.slabs[0][1] = NS(size=lambda axis: 2, __getitem__=None)
    monkeypatch.setattr(rt.TableSpec, "check_scales", lambda *a: None)
    with pytest.raises(TypeError):
        table.finish(op)
    assert fenced == [(0, True)] and table._io.op is None


def test_cpu_inverse_needs_no_pinned_memory(tmp_path, monkeypatch):
    path, sha, spec, data = bf16(tmp_path)
    empty, copies = torch.empty, []

    def allocate(*args, **kwargs):
        assert not kwargs.get("pin_memory")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(ValueError, match="inline_rows"):
        opened(path, spec, sha, inline_rows=-1)
    table = opened(path, spec, sha, device="cpu", ext=Native(), budget_bytes=8 * spec.row_bytes)
    ids = torch.tensor([5, 2, 5])
    op = table.start(ids)
    transfer = op.inverse.to

    def copy(device, non_blocking=False):
        copies.append((device, non_blocking))
        return transfer(device, non_blocking=non_blocking)

    monkeypatch.setattr(op.inverse, "to", copy)
    assert torch.equal(table.decode(table.finish(op)), data[ids])
    assert copies == [(torch.device("cpu"), False)]
    assert table._io.inverses == [None, None] and table.staging_bytes == 8 * spec.row_bytes
    table.close()


@pytest.fixture
def cuda(tmp_path, monkeypatch):
    """Use CPU storage for CUDA copies. The trace and the pin registry keep no buffer alive."""
    path, sha, spec, data = bf16(tmp_path)
    target = torch.device("cuda:1")
    empty, tensor, to = torch.empty, torch.tensor, torch.Tensor.to
    trace, planes, pinned = [], [], weakref.WeakValueDictionary()
    stream = NS(trace=trace, data=data, count=0, fail=None)

    def allocate(size, *, device=None, pin_memory=False, **kwargs):
        if pin_memory:
            assert device == "cpu"
            if kwargs["dtype"] == torch.int64:
                trace.append(("allocate", size))
                if stream.fail == "allocate":
                    raise MemoryError
        buf = empty(size, device="cpu" if device == target else device, **kwargs)
        if pin_memory:
            pinned[buf.data_ptr()] = buf
            if buf.dtype == torch.uint8:
                planes.append(buf.data_ptr())
        return buf

    def transfer(src, *args, **kwargs):
        if not args or args[0] != target:
            return to(src, *args, **kwargs)
        assert src.is_pinned() and src.dtype == torch.int64 and kwargs["non_blocking"] is True
        trace.append(("copy", src.data_ptr(), len(src)))
        if stream.fail == "copy":
            raise RuntimeError("inverse copy")
        return src.clone()

    class Reads(Native):
        def ngram_gather_start_cpu(self, fd, base, width, ids, first, rows, out, **kwargs):
            if len(ids):
                trace.append(("read", planes.index(out.data_ptr())))
            return super().ngram_gather_start_cpu(fd, base, width, ids, first, rows, out, **kwargs)

    class Event:
        done = False

        def __init__(self):
            self.number = stream.count
            stream.count += 1
            trace.append(("record", self.number))
            if stream.fail == "record":
                raise KeyboardInterrupt

        def query(self):
            trace.append(("query", self.number))
            return self.done

        def synchronize(self):
            trace.append(("sync", self.number))

    def current_stream(device):
        assert device == target
        return stream

    def open_table(inline_rows=0):
        with monkeypatch.context() as patch:
            patch.setattr(torch, "tensor", lambda *a, device=None, **kw: tensor(*a, device="cpu" if device == target else device, **kw))
            return opened(path, spec, sha, device=target, ext=Reads(), capturing=lambda: False,
                          budget_bytes=8 * spec.row_bytes, inline_rows=inline_rows)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: t.data_ptr() in pinned)
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    stream.record_event, stream.open = Event, open_table
    return stream


def test_sync_before_slab_reuse_cuda(cuda, monkeypatch):
    table = cuda.open()

    def fence(io, slab, device):
        io.events[slab] = NS(synchronize=lambda: cuda.trace.append(("sync", slab)))

    monkeypatch.setattr(rt._Io, "fence", fence)
    ids = torch.arange(16).flip(0)
    assert torch.equal(table.decode(table.finish(table.start(ids))), cuda.data[ids])
    assert cuda.trace[:6] == [("read", 0), ("read", 1), ("sync", 0), ("read", 0), ("sync", 1), ("read", 1)]
    table.close()


def test_inverse_reuses_the_last_slabs_buffer_and_event(cuda):
    table = cuda.open(inline_rows=1)
    io, initial = table._io, table.staging_bytes
    single = torch.tensor([2])
    for ids in (single[:0], single):
        assert torch.equal(table.decode(table.finish(table.start(ids))), cuda.data[ids])
    assert io.inverses == [None, None] and table.staging_bytes == initial
    io.events[0].done = True
    cuda.trace.clear()
    for step, ids in enumerate((torch.tensor([3, 1, 3]), torch.arange(512) % 4, torch.tensor([1, 0]))):
        op = table.start(ids)
        assert io.events[0] is None and not op.inverse.is_pinned()
        out = torch.empty((len(ids), table.spec.row_bytes), dtype=torch.uint8)
        assert table.finish(op, out=out) is out and torch.equal(table.decode(out), cuda.data[ids])
        if not step:
            buf = io.inverses[0]
            assert buf.is_pinned() and buf.numel() == 512
        assert io.inverses[0] is buf and io.inverses[1] is None
        assert table.staging_bytes == initial + tiering._pinned_alloc_bytes(512 * 8)
        assert cuda.trace == [("query", step), ("read", 0)] + ([("allocate", 512)] if not step else []) + [
            ("copy", buf.data_ptr(), len(ids)), ("record", step + 1)]
        io.events[0].done = True
        cuda.trace.clear()
    table.close()


def test_inverse_survives_inference_mode_changes(cuda):
    table = cuda.open()
    initial = table.staging_bytes

    def step(n, capacity):
        ids = torch.arange(n).flip(0) % 4
        assert torch.equal(table.decode(table.finish(table.start(ids))), cuda.data[ids])
        buf, other = table._io.inverses
        assert buf.is_pinned() and not buf.is_inference() and other is None
        assert buf.numel() == capacity and table.staging_bytes == initial + capacity * 8
        return buf

    with torch.inference_mode():
        first = step(40, 512)
    assert step(3, 512) is first
    with torch.inference_mode():
        grown = step(513, 1024)
        assert grown is not first
    assert step(240, 1024) is grown
    with torch.inference_mode():
        assert step(512, 1024) is grown
    table.close()


def test_inverse_growth_waits_for_the_previous_copy(cuda):
    table = cuda.open()
    initial = table.staging_bytes
    table.finish(table.start(torch.arange(10) % 3))
    old = weakref.ref(table._io.inverses[0])
    event = table._io.events[0]
    sync = event.synchronize

    def wait():
        assert old() is not None and old().numel() == 512
        sync()

    event.synchronize = wait
    cuda.trace.clear()
    ids = torch.arange(600) % 4
    assert torch.equal(table.decode(table.finish(table.start(ids))), cuda.data[ids])
    gc.collect()
    buf = table._io.inverses[0]
    assert old() is None and buf.numel() == 1024 and table.staging_bytes == initial + 8192
    assert cuda.trace == [("query", 0), ("sync", 0), ("read", 0), ("allocate", 1024),
                          ("copy", buf.data_ptr(), 600), ("record", 1)]
    table.close()


@pytest.mark.parametrize("fault, error", (("allocate", MemoryError), ("copy", RuntimeError)))
def test_failed_inverse_still_fences_the_slab(cuda, fault, error):
    table = cuda.open()
    ids = torch.tensor([3, 1, 3])
    table.finish(table.start(ids))
    buf = table._io.inverses[0]
    cuda.fail = fault
    with pytest.raises(error):
        table.finish(table.start(ids.repeat(200) if fault == "allocate" else ids))
    assert table._io.op is None and table._io.inverses[0] is buf
    assert cuda.trace[-2][0] == fault and cuda.trace[-1] == ("record", 1)
    cuda.fail = None
    cuda.trace.clear()
    assert torch.equal(table.decode(table.finish(table.start(ids))), cuda.data[ids])
    assert cuda.trace[:3] == [("query", 1), ("sync", 1), ("read", 0)]
    table.close()


@pytest.mark.parametrize("cancel", (True, False))
def test_cancel_or_abandon_leaves_the_other_slab_fenced(cuda, cancel):
    table = cuda.open()
    ids = torch.tensor([7, 4, 3, 4, 2, 1])
    assert torch.equal(table.decode(table.finish(table.start(ids))), cuda.data[ids])
    event = table._io.events[1]
    assert table._io.inverses[0] is None and table._io.inverses[1] is not None
    cuda.trace.clear()
    op = table.start(ids[:2])
    if cancel:
        table.cancel(op)
    assert cuda.trace == [("query", 0), ("sync", 0), ("read", 0)]
    assert table._io.events[1] is event
    cuda.trace.clear()
    assert torch.equal(table.decode(table.finish(table.start(ids))), cuda.data[ids])
    assert cuda.trace == [("read", 0), ("query", 1), ("sync", 1), ("read", 1), ("record", 2),
                          ("copy", table._io.inverses[1].data_ptr(), len(ids)), ("record", 3)]
    table.close()


@pytest.mark.parametrize("explicit", (True, False))
def test_close_or_collection_waits_for_both_slabs(cuda, explicit):
    table = cuda.open()
    initial = table.staging_bytes
    table.finish(table.start(torch.arange(3)))
    table.finish(table.start(torch.arange(6)))
    first, second = (weakref.ref(b, lambda _: cuda.trace.append("free")) for b in table._io.inverses)
    assert first().data_ptr() != second().data_ptr() and table.staging_bytes == initial + 8192
    cuda.trace.clear()
    if explicit:
        table.close()
        assert table._io.events == [None, None]
    del table
    gc.collect()
    assert cuda.trace == [("query", 1), ("sync", 1), ("query", 2), ("sync", 2), "free", "free"]
    assert first() is None and second() is None


@pytest.mark.parametrize("fault, error", (("record", KeyboardInterrupt), ("query", RuntimeError), ("synchronize", KeyboardInterrupt)))
def test_uncertain_inverse_copy_retires_its_owner(cuda, fault, error):
    table = cuda.open()
    owner = weakref.ref(table._io)
    ids = torch.tensor([3, 1, 3])

    def fail():
        raise error

    try:
        if fault == "record":
            cuda.fail = fault
            with pytest.raises(error):
                table.finish(table.start(ids))
            assert cuda.trace[-2][0] == "copy" and table._io.op is None
        else:
            table.finish(table.start(ids))
            event = table._io.events[0]
            setattr(event, fault, fail)
            with pytest.raises(error):
                table._io.stage_inverse(0, torch.zeros(3, dtype=torch.int64))
            assert table._io.inverses[0][:3].tolist() == [1, 0, 1]
            with pytest.raises(error):
                table.close()
            assert table._io.events[0] is event
        buf = weakref.ref(table._io.inverses[0])
        del table
        gc.collect()
        assert owner() in rt._RETIRED and owner().closed
        assert buf() is not None and owner().inverses[0] is buf()
    finally:
        if owner() in rt._RETIRED:
            rt._RETIRED.remove(owner())


def test_small_reads_of_an_unhidden_table_run_inline(tmp_path):
    path, sha, spec, data = bf16(tmp_path)
    native = Native()
    table = opened(path, spec, sha, ext=native, inline_rows=3)
    for ids in ([5], [9, 2, 9, 4], [1, 2, 3, 4], [[7]]):
        flat = torch.tensor(ids).reshape(-1)
        assert torch.equal(table.decode(table.finish(table.start(torch.tensor(ids)))), data[flat])
        out = torch.zeros(len(flat), spec.row_bytes, dtype=torch.uint8)
        table.finish(table.start(torch.tensor(ids)), out=out)
        assert torch.equal(table.decode(out), data[flat])
    assert native.inline == [True] * 4 + [False] * 2 + [True] * 2
    reads, real = [], native.ngram_gather_start_cpu
    native.ngram_gather_start_cpu = lambda fd, base, width, ids, *a, **k: reads.append(ids.tolist()) or real(fd, base, width, ids, *a, **k)
    out = torch.zeros(3, spec.row_bytes, dtype=torch.uint8)
    assert table.finish(table.start(torch.tensor([9, 2, 9])), out=out) is out and torch.equal(table.decode(out), data[[9, 2, 9]])
    assert reads == [[9, 2, 9]]  # A small read keeps the caller's order and needs no sort.
    op = table.start(torch.tensor([1, 5]))
    os.utime(path, ns=(1, 1))
    with pytest.raises(ValueError, match="changed after its digest"):
        table.finish(op, out=out[:2])
    assert torch.equal(table.decode(out), data[[9, 2, 9]])  # Nothing was published.
    table.close()
    old = Native()
    old.ngram_gather_start_cpu = lambda fd, base, width, ids, first, rows, out: 0
    with pytest.raises(ValueError, match="install a newer one"):
        opened(path, spec, sha, ext=old, inline_rows=3)


def test_host_memory_stays_on_the_host_under_another_default_device(tmp_path):
    """vLLM builds a model under the target device."""
    path, sha, spec, data = bf16(tmp_path)
    with torch.device("meta"):
        table = opened(path, spec, sha, ext=Native(), inline_rows=1)
        assert {p.device.type for slab in table._io.slabs for p in slab} == {"cpu"}
    assert torch.equal(table.decode(table.finish(table.start(torch.tensor([3])))), data[[3]])
    table.close()


def test_a_changed_file_is_refused_at_the_next_step(tmp_path):
    path, sha, spec, *_ = raw_engram(tmp_path)
    table = opened(path, spec, sha)
    op = table.start(torch.arange(3))
    os.utime(path, ns=(1, 1))
    with pytest.raises(ValueError, match="changed after its digest"):
        table.finish(op)
    with pytest.raises(ValueError, match="changed after its digest"):
        table.start(torch.arange(3))
    table.close()


def test_garbage_collection_waits_for_reads_in_flight(tmp_path):
    path, sha, spec, *_ = raw_engram(tmp_path)
    native = Native()
    table = opened(path, spec, sha, ext=native)
    fd = table._io.table.fd
    native.gate.clear()
    table.start(torch.arange(3))
    native.waited.set = native.gate.set  # The reads land only after the collector waits for them.
    del table
    gc.collect()
    assert sorted(native.landed) == [1, 2]
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("count", (1, 32))
def test_reader_collects_its_table_without_waiting_for_itself(tmp_path, monkeypatch, count):
    path, sha, spec, data = bf16(tmp_path)
    table = opened(path, spec, sha, ext=None, budget_bytes=32 * spec.row_bytes)
    io = table._io
    fd, close, read = io.table.fd, io.table.close, rt.pread_exact
    collect, collected, closed = threading.Event(), threading.Event(), threading.Event()
    first_done = threading.Event()
    workers = min(count, 8)
    ready = threading.Barrier(workers + 1, timeout=30)
    joined, landed = [], {}

    def pread(f, width, offset):
        nonlocal table
        assert threading.current_thread().name.startswith("row-table_")
        row = (offset - io.table.offsets[0]) // width
        ready.wait()
        if row == 0:
            assert collect.wait(30)
            del table
            gc.collect()
            assert io.closed
            collected.set()
        else:
            assert first_done.wait(30)
        landed[row] = read(f, width, offset)
        return landed[row]

    monkeypatch.setattr(rt, "pread_exact", pread)
    monkeypatch.setattr(threading.Thread, "join", lambda thread, *a, **kw: joined.append(thread))
    io.table.close = lambda: (close(), closed.set())
    table.cycle = table
    op = table.start(torch.arange(count))
    op.flights[0][3][0].add_done_callback(lambda _: first_done.set())
    ready.wait()
    collect.set()
    assert collected.wait(30) and closed.wait(30)
    assert io.op is None and not joined
    for *_, handles in op.flights:
        for job in handles:
            assert job.done() and job.result() is None
    assert landed == {i: data[i].view(torch.uint8).numpy().tobytes() for i in range(workers)}
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("kind", ("table", "source"))
def test_a_close_never_joins_a_thread(tmp_path, monkeypatch, kind):
    """The garbage collector can close a reader on a thread that holds the lock that join needs."""
    path, sha, spec, values, _ = raw_engram(tmp_path)
    if kind == "table":
        reader = opened(path, spec, sha)
        reader.finish(reader.start(torch.arange(4)))
    else:
        fd = os.open(path, os.O_RDONLY)
        reader = tiering.FdPreadRowSource(fd, 0, 4, 60)
        reader.wait_gather(reader.start_gather(torch.tensor([1, 5]), torch.empty((2, 2), dtype=torch.int16)))
    monkeypatch.setattr(threading.Thread, "join", lambda *a, **k: pytest.fail("close joins a thread"))
    reader.close()


def test_capture_refuses_reads_and_allows_decode(tmp_path):
    path, sha, spec, data = bf16(tmp_path)
    state = NS(capturing=False)
    table = opened(path, spec, sha, capturing=lambda: state.capturing)
    op = table.start(torch.tensor([[3, 1]], dtype=torch.int32))
    state.capturing = True
    with pytest.raises(RuntimeError, match="inside a graph capture"):
        table.finish(op)
    with pytest.raises(RuntimeError, match="inside a graph capture"):
        table.start(torch.arange(2))
    state.capturing = False
    packed = table.finish(op)
    state.capturing = True
    assert torch.equal(table.decode(packed), data[[3, 1]])
    table.close()


def test_row_helpers_stay_in_tests():
    assert not hasattr(rt, "start_all")
    assert not hasattr(dsv41_tables, "BLOCKED") and not hasattr(dsv41_tables, "engram_rows")


def start_all(tables, ids):
    """Launch every table's reads together, at the start of a step. If one launch fails, cancel the others."""
    ops = {}
    try:
        for name, rows in ids.items():
            ops[name] = tables[name].start(rows)
    except BaseException:
        tiering.run_all([lambda n=name: tables[n].cancel(ops[n]) for name in ops])
        raise
    return ops


def test_start_all_cancels_the_others_when_one_launch_fails(tmp_path):
    path, sha, spec, data = bf16(tmp_path)
    epath, esha, espec, values, _ = raw_engram(tmp_path)
    tables = {"embed": opened(path, spec, sha), "L1": opened(epath, espec, esha)}
    with pytest.raises(ValueError, match="out of range"):
        start_all(tables, {"embed": torch.arange(4), "L1": torch.tensor([10 ** 6])})
    ops = start_all(tables, {"embed": torch.arange(4), "L1": torch.arange(4)})
    assert torch.equal(tables["L1"].finish(ops["L1"])[:, :64], values[:4])  # any consumption order
    assert torch.equal(tables["embed"].decode(tables["embed"].finish(ops["embed"])), data[:4])
    [t.close() for t in tables.values()]


def small_config():
    vectors = {"engram_max_ngram_size": 4, "engram_n_heads": 2, "engram_vocab_size": 100, "engram_layer_ids": [1, 14],
               "engram_compressed_vocab_size": 50, "engram_head_dim": 32, "vocab_size": 60, "hidden_size": 16}
    primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157]
    return vectors | {"engram_num_embeddings": [sum(primes[:6]), sum(primes[6:])]}


def test_declared_tables_are_independent():
    specs = dsv41_tables.table_specs(small_config(), engram_k=None)
    assert [(k, s.owner, s.codec) for k, s in specs.items()] == [
        ("embed", "embed", "bf16"), ("L1", "layers.1.engram.embed", "e4m3_ue8m0"), ("L14", "layers.14.engram.embed", "e4m3_ue8m0")]
    assert specs["L1"].rows == 660 and specs["L14"].rows == 864 and specs["L1"].row_bytes == 33
    ring = dsv41_tables.table_specs(small_config(), engram_k=4)
    assert ring["L14"].owner == "layers.14.engram.embed_tokens"
    assert ring["L1"].row_bytes == 2 * (1 + 32 * 4 // 16) and ring["L1"].companions != ring["L14"].companions
    bad = small_config() | {"engram_num_embeddings": [660, 865]}
    with pytest.raises(ValueError, match="layer 14"):
        dsv41_tables.table_specs(bad, engram_k=None)


def test_released_geometry_and_row_bytes():
    """The released config: row counts, row bytes and the shared increasing prime sequence."""
    config = {"engram_max_ngram_size": 4, "engram_n_heads": 8, "engram_vocab_size": 16_000_000, "engram_layer_ids": [1, 14],
              "engram_compressed_vocab_size": 99_092, "engram_head_dim": 256, "vocab_size": 129_280, "hidden_size": 5120,
              "engram_num_embeddings": [384_006_168, 384_016_682]}
    raw, ring = (dsv41_tables.table_specs(config, engram_k=k) for k in (None, 4))
    assert (raw["embed"].rows, raw["embed"].row_bytes) == (129_280, 10_240)
    assert [(raw[t].rows, raw[t].row_bytes, ring[t].row_bytes, raw[t].heads) for t in ("L1", "L14")] == [
        (384_006_168, 264, 130, 24), (384_016_682, 264, 130, 24)]
    v = dsv41_tables.engram_vectors(config)
    assert max(v[1][0]) < min(v[14][0]) and all(m % 2 for layer in v.values() for m in layer[2])


BLOCKED = -1  # A position before the sequence, or a masked token. It also blocks every older position.


def engram_rows(window, vectors, pad):
    """Row ids [tokens, heads] of one table. window [tokens, orders] holds compressed ids, newest first; BLOCKED marks a
    missing or masked position. Integer arithmetic wraps at 64 bits as in the reference."""
    sizes, offsets, multipliers = (torch.tensor(v, dtype=torch.long, device=window.device) for v in vectors)
    window = window.long()
    products = window.masked_fill((window == BLOCKED).cumsum(1) > 0, pad) * multipliers
    rolling, per, cols = products[:, 0], len(sizes) // (window.size(1) - 1), []
    for order in range(1, window.size(1)):
        rolling = rolling ^ products[:, order]
        cols.append(rolling.unsqueeze(1) % sizes[(order - 1) * per:order * per])
    return torch.cat(cols, 1) + offsets


def oracle(history, vectors, pad):
    """The published definition in Python integers for one position: history is newest first, -1 blocks."""
    sizes, offsets, mult = vectors
    seen, tokens = False, []
    for t in history:
        seen = seen or t == -1
        tokens.append(pad if seen else t)
    rolling, out, per = tokens[0] * mult[0], [], len(sizes) // (len(mult) - 1)
    for order in range(1, len(mult)):
        rolling ^= tokens[order] * mult[order]
        out += [rolling % sizes[(order - 1) * per + h] + offsets[(order - 1) * per + h] for h in range(per)]
    return out


def test_hash_matches_the_definition_and_keeps_tokens_older_than_a_pad():
    config = small_config()
    pad = 7
    g = torch.Generator().manual_seed(3)
    window = torch.randint(0, 50, (200, 4), generator=g)
    window[::5, 1] = pad  # a real pad token inside the window does not block what is older
    window[::7, 2] = BLOCKED
    window[::11, 0] = BLOCKED  # a masked token itself
    for layer, vectors in dsv41_tables.engram_vectors(config).items():
        got = engram_rows(window, vectors, pad)
        assert got.tolist() == [oracle(row, vectors, pad) for row in window.tolist()], layer
        assert int(got.min()) >= 0 and int(got.max()) < sum(vectors[0])
    vectors = dsv41_tables.engram_vectors(config)[1]
    a, b = torch.tensor([[5, pad, 9, 3]]), torch.tensor([[5, pad, 8, 3]])
    assert not torch.equal(engram_rows(a, vectors, pad), engram_rows(b, vectors, pad))


def ring_tensors(spec, shards=1, change=None):
    """A sidecar with finite scales and random trellis bits: every bit pattern of a trellis is a valid code."""
    g, width, owner = torch.Generator().manual_seed(11), spec.row_bytes // 2, spec.owner
    rows = torch.randint(-32768, 32768, (spec.rows, width), dtype=torch.int16, generator=g)
    rows[:, 0] = (torch.rand(spec.rows, generator=g) * 0.2 + 0.01).half().view(torch.int16)
    if change:
        change(rows)
    per = -(-spec.rows // shards)
    names = [f"{owner}.trellis"] if shards == 1 else [f"{owner}.shard_{i}.trellis" for i in range(shards)]
    tensors = {n: ("I16", tuple(p.shape), p.numpy().tobytes()) for n, p in zip(names, rows.split(per))}
    bias = (torch.randn(spec.heads, spec.dim, generator=g) * 0.1).half()
    tensors[f"{owner}.head_bias"] = ("F16", (spec.heads, spec.dim), bias.numpy().tobytes())
    for name, values in spec.companions.items():
        tensors[f"{owner}.{name}"] = ("I64", (len(values),), struct.pack(f"<{len(values)}q", *values))
    meta = {"format": "pqx_ngram_trellis", "version": "1", "codebook": "mul1", "source": "", "K": str(spec.k), "row_dim": str(spec.dim),
            "rows": str(spec.rows), "shard_rows": str(per)}
    return tensors, meta, rows, bias


def ring_file(tmp_path, spec, shards=1, metadata=None, edit=None, drop=(), change=None):
    tensors, meta, rows, bias = ring_tensors(spec, shards, change)
    path = tmp_path / "ring.safetensors"
    sha = write(path, {k: v for k, v in tensors.items() if k not in drop}, metadata=meta | (metadata or {}), edit=edit)
    return path, sha, rows, bias


def ring_spec(layer="L14", **changes):
    spec = dsv41_tables.table_specs(small_config(), engram_k=4)[layer]
    return rt.TableSpec(**{f: getattr(spec, f) for f in ("owner", "rows", "dim", "codec", "heads", "k", "companions")} | changes)


@pytest.fixture
def rings(tmp_path, monkeypatch):
    root, live = tmp_path / "release", tmp_path / "live"
    (root / "engram").mkdir(parents=True)
    live.symlink_to(root)
    rows, storage, names = {}, {}, []
    for layer in ("L1", "L14"):
        spec = ring_spec(layer)
        tensors, meta, rows[spec.owner], _ = ring_tensors(spec)
        names.append(f"engram/{layer}.safetensors")
        write(root / names[-1], tensors, metadata=meta)
        storage.update(_checkpoint.descriptors(tensors))
        storage[spec.owner]["quant_format"] = "mul1_ring"
    _checkpoint.write(root, index=True, changes={"ngram_sidecars": names}, edit=lambda s: s.update(storage))
    hashed = record_hashes(monkeypatch)
    ck, r = load(live, seal(root))
    monkeypatch.setattr(tiering, "storage_of", lambda fd: NS(kind="nvme"))
    yield NS(checkpoint=ck, release=r, root=root, live=live, rows=rows, hashed=hashed, names=names)
    r.close()


def test_engram_keeps_both_verified_files_across_a_path_swap(rings, tmp_path, monkeypatch):
    other = tmp_path / "other"
    (other / "engram").mkdir(parents=True)
    for name, rows in zip(rings.names, rings.rows.values()):
        raw = (rings.root / name).read_bytes()
        payload = rows.numpy().tobytes()
        (other / name).write_bytes(raw.replace(payload, bytes(len(payload))))
        assert (other / name).read_bytes() != raw
    (tmp_path / "next").symlink_to(other)
    os.replace(tmp_path / "next", rings.live)
    monkeypatch.setattr(rt, "open_fd", lambda *a: pytest.fail("reopened a sidecar"))
    sources = dsv41_model.open_engram(rings, small_config(), [1, 14])
    rings.release.close()
    assert sources.keys() == rings.rows.keys()
    for name, owner in zip(rings.names, rings.rows):
        assert rings.hashed.count((rings.root / name).stat().st_ino) == 1
        table, rows = sources[owner].table, rings.rows[owner]
        fd = table._io.table.fd
        assert torch.equal(table.finish(table.start(torch.arange(len(rows)))).view(torch.int16), rows)
        table.close()
        with pytest.raises(OSError):
            os.fstat(fd)


def test_engram_verifies_a_separate_mirror(rings, tmp_path, monkeypatch):
    mirror = tmp_path / "mirror"
    (mirror / "engram").mkdir(parents=True)
    name = rings.names[0]
    path = mirror / name
    path.write_bytes((rings.root / name).read_bytes())
    monkeypatch.setenv(tiering.NVME_ROOT_ENV, str(mirror))
    source, = dsv41_model.open_engram(rings, small_config(), [1]).values()
    assert rings.hashed.count(path.stat().st_ino) == 1
    assert os.path.samestat(os.fstat(source.table._io.table.fd), path.stat())
    source.table.close()


def test_path_keyword_keeps_the_digest_check(tmp_path):
    path, sha, spec, _ = bf16(tmp_path)
    with pytest.raises(ValueError, match="sha256 differs"):
        rt.OpenTable(path=path, spec=spec, sha256="0" * 64, tier=here(path))
    rt.OpenTable(path=path, spec=spec, sha256=sha, tier=here(path)).close()


def test_raw_engram_still_hashes_the_file(tmp_path, monkeypatch):
    (tmp_path / "engram").mkdir()
    path, _, _, values, scales = raw_engram(tmp_path / "engram", rows=ring_spec("L1").rows, dim=32)
    hashed = record_hashes(monkeypatch)
    ck, r = load(tmp_path, seal(_checkpoint.write(tmp_path)))
    monkeypatch.setattr(tiering, "storage_of", lambda fd: NS(kind="nvme"))
    source, = dsv41_model.open_engram(NS(checkpoint=ck, release=r), small_config(), [1]).values()
    assert hashed.count(path.stat().st_ino) == 1
    table = source.table
    assert torch.equal(table.finish(table.start(torch.arange(len(values)))), torch.cat((values, scales), 1))
    table.close()
    r.close()


@pytest.mark.parametrize("fault", ["digest", "tier", "changed"])
def test_bad_verified_source_closes_its_fd(rings, fault):
    r, name = rings.release, rings.names[0]
    source = r.open_verified(name)
    digest = "0" * 64 if fault == "digest" else r.digest(name)
    if fault == "changed":
        with (rings.root / name).open("ab") as file:
            file.write(b"x")
        with pytest.raises(ValueError, match="changed after"):
            r.open_verified(name)
    match = {"digest": "sha256 differs", "tier": "tier rdma is required", "changed": "changed after"}
    with pytest.raises(ValueError, match=match[fault]):
        rt.OpenTable(source, ring_spec("L1"), digest, "rdma" if fault == "tier" else "nvme")
    with pytest.raises(OSError):
        os.fstat(source.fd)


@pytest.mark.parametrize("fault", ["issue", "open", "budget", "missing"])
def test_partial_engram_failure_closes_all_descriptors(rings, monkeypatch, fault):
    r, issued = rings.release, []
    real = r.open_verified

    def issue(name):
        if issued and fault == "issue":
            raise ValueError("cannot issue")
        issued.append(real(name))
        return issued[-1]

    monkeypatch.setattr(r, "open_verified", issue)
    if fault == "issue":
        with pytest.raises(ValueError, match="cannot issue"):
            dsv41_model.open_engram(rings, small_config(), [1, 14])
    else:
        files = {n: issue(n) for n in rings.names}
        specs = dict(zip(files, (ring_spec("L1"), ring_spec("L14"))))
        digests = {n: r.digest(n) for n in files}
        if fault == "open":
            digests[rings.names[1]] = "0" * 64
        if fault == "missing":
            del digests[rings.names[1]]
        match = {"open": "sha256 differs", "budget": "below two rows", "missing": "L14"}
        with pytest.raises(KeyError if fault == "missing" else ValueError, match=match[fault]):
            dsv41_tables.open_tables(specs, files, digests, tier="nvme", budget_bytes=1 if fault == "budget" else 4096)
    assert len(issued) == (1 if fault == "issue" else 2)
    for source in issued:
        with pytest.raises(OSError):
            os.fstat(source.fd)


def by_oracle(rows, bias, heads, k):
    """[tokens, heads] table rows of each hash head in stream order, from the bytes that went into the file."""
    return torch.from_numpy(np.stack([_oracle.ring_row(rows[r].numpy(), k, bias[h].numpy()) for r, h in heads]))


@pytest.mark.parametrize("shards", (1, 3))
@pytest.mark.parametrize("ranks", (1, 2))
def test_a_ring_sidecar_serves_the_heads_of_each_rank(tmp_path, shards, ranks):
    spec = ring_spec()
    path, sha, rows, bias = ring_file(tmp_path, spec, shards)
    table = opened(path, spec, sha)
    table.ext = NS(ngram_dequant=ring_dequant)
    offsets, sizes = spec.companions["head_offsets"], spec.companions["head_vocab_sizes"]
    g = torch.Generator().manual_seed(4)
    ids = torch.stack([o + torch.randint(0, n, (5,), generator=g) for o, n in zip(offsets, sizes)], 1)
    ids[3] = ids[1]
    source, per = dsv41_tables.FileRowSource(table, 14), spec.heads // ranks
    parts = []
    for rank in range(ranks):
        first = rank * per
        out = torch.empty((5, per, spec.dim), dtype=torch.bfloat16)
        source.finish(source.start(ids[:, first:first + per], first), out)
        parts.append(out)
    want = by_oracle(rows, bias, [(r, h) for row in ids.tolist() for h, r in enumerate(row)], 4).to(torch.bfloat16)
    assert torch.isfinite(want).all() and torch.equal(torch.cat(parts, 1).view(-1, spec.dim), want)
    if ranks == 2:
        with pytest.raises(ValueError, match="do not belong to the hash heads 0:3"):
            source.start(ids[:, 3:])  # Rank 1 without its head offset would get the bias of rank 0.
        with pytest.raises(ValueError, match="no hash heads 4:7"):
            source.start(ids[:, 3:], 4)
    table.close()


def test_the_ring_header_must_declare_this_table(tmp_path):
    spec = ring_spec()
    owner = spec.owner

    def refused(match, spec=spec, **kwargs):
        path, sha, *_ = ring_file(tmp_path, ring_spec(), **kwargs)
        with pytest.raises(ValueError, match=match):
            opened(path, spec, sha)

    for key, value, match in (("format", "other", "PLE format"), ("version", "2", "PLE version"), ("codebook", "none", "PLE codebook"),
                              ("source", "/model", "PLE source"), ("K", "3", "shape"), ("rows", "863", "shape"), ("row_dim", "48", "head dim")):
        refused(match, metadata={key: value})
    refused("shard sequence", shards=3, metadata={"shard_rows": "287"})
    refused("shape", shards=3, metadata={"shard_rows": "289"})
    refused("companion", drop=(f"{owner}.head_bias",))

    def overlap(head):
        head[f"{owner}.head_offsets"]["data_offsets"] = head[f"{owner}.head_vocab_sizes"]["data_offsets"]

    refused("non-contiguous", edit=overlap)
    refused("non-contiguous", edit=lambda head: head[f"{owner}.trellis"].update(data_offsets=[0, 8]))
    refused("declares another table", spec=ring_spec(owner="layers.1.engram.embed_tokens"))
    refused("declares another table", spec=ring_spec(rows=863))
    other = dsv41_tables.table_specs(small_config(), engram_k=4)["L1"]
    refused("config-derived", spec=ring_spec(companions=other.companions))
    refused("layer_multipliers", spec=ring_spec(companions=spec.companions | {"layer_multipliers": (1, 3, 5)}))


@pytest.mark.parametrize("bits", (0x7C00, 0x7E00, 0xFC00))
def test_a_ring_scale_that_is_not_finite_is_refused(tmp_path, bits):
    spec = ring_spec()
    path, sha, rows, _ = ring_file(tmp_path, spec, change=lambda rows: rows[5].__setitem__(0, bits - 65536 if bits >= 32768 else bits))
    table = opened(path, spec, sha)
    with pytest.raises(ValueError, match="scale that is not finite"):
        table.finish(table.start(torch.tensor([4, 5])))
    assert torch.equal(table.finish(table.start(torch.tensor([4, 6]))).view(torch.int16), rows[[4, 6]])
    table.close()


def test_raw_planes_may_not_overlap(tmp_path):
    path, _, spec, values, scales = raw_engram(tmp_path)
    sha = write(path, {f"{spec.owner}.weight": ("F8_E4M3", (97, 64), values.numpy().tobytes()),
                       f"{spec.owner}.scale": ("F8_E8M0", (97, 2), scales.numpy().tobytes())},
                edit=lambda head: head[f"{spec.owner}.scale"].update(data_offsets=[0, 194]))
    with pytest.raises(ValueError, match="non-contiguous"):
        opened(path, spec, sha)


def test_tables_open_together_and_serve_the_vllm_layer(tmp_path):
    (p1, s1, spec1, v1, e1), (p2, s2, spec2, _) = raw_engram(tmp_path), bf16(tmp_path)
    spec1 = rt.TableSpec(spec1.owner, spec1.rows, spec1.dim, spec1.codec, heads=3)
    specs, files, digests = {"L1": spec1, "embed": spec2}, {"L1": p1, "embed": p2}, {"L1": s1, "embed": s2}
    tables = dsv41_tables.open_tables(specs, files, digests, tier=here(p1), budget_bytes=4096)
    assert sum(t.staging_bytes for t in tables.values()) <= 4096
    source = dsv41_tables.FileRowSource(tables["L1"], 1)
    assert (source.owner, source.rows, source.dim) == ("layers.1.engram.embed_tokens", 97, 64)
    ids = torch.randint(0, 97, (5, 3), dtype=torch.int32, generator=torch.Generator().manual_seed(6))
    ids[2] = -1
    out = torch.full((5, 3, 64), 7.0, dtype=torch.bfloat16)
    address = out.data_ptr()
    source.finish(source.start(ids), out)
    want = [[[0.0] * 64 if r < 0 else _oracle.engram_row(v1[r].tolist(), e1[r].tolist()) for r in row] for row in ids.tolist()]
    assert out.tolist() == want and out.data_ptr() == address
    [t.close() for t in tables.values()]


@pytest.mark.parametrize("fault", ("digest", "budget", "tier"))
def test_a_table_that_fails_to_open_leaves_no_descriptor(tmp_path, monkeypatch, fault):
    (p1, s1, spec1, *_), (p2, s2, spec2, _) = raw_engram(tmp_path), bf16(tmp_path)
    fds, real = [], rt.open_fd
    monkeypatch.setattr(rt, "open_fd", lambda *a: fds.append(real(*a)) or fds[-1])
    digests, budget, tier = {"L1": s1, "embed": "0" * 64 if fault == "digest" else s2}, 70 if fault == "budget" else 4096, here(p1)
    match = {"digest": "sha256 differs", "budget": "below two rows", "tier": f"tier rdma is required, but the file is served by {tier}"}[fault]
    with pytest.raises(ValueError, match=match):
        dsv41_tables.open_tables({"L1": spec1, "embed": spec2}, {"L1": p1, "embed": p2}, digests,
                                 tier="rdma" if fault == "tier" else tier, budget_bytes=budget)
    assert len(fds) == 2
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_reads_leave_a_bounded_page_cache(tmp_path, monkeypatch):
    path, sha, spec, values, _ = raw_engram(tmp_path)
    table = opened(path, spec, sha, page_cache_bytes=10 * 4 * 4096)
    drops = []
    monkeypatch.setattr(rt, "fadvise", lambda fd, offset, length, advice: drops.append(advice))
    for _ in range(3):
        assert torch.equal(table.finish(table.start(torch.arange(8)))[:, :64], values[:8])
    assert drops == ["POSIX_FADV_DONTNEED"]  # 8 rows of two planes count 32 pages: the second gather passes 40.
    table.close()
