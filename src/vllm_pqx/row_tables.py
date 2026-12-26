"""Row tables that stay in their files. Each table has its own declared layout, trusted digest, descriptor and slabs.

A step reads rows in three moves: start() launches every gather, finish() waits, copies and restores the caller's row
order, and decode() turns packed rows into values. No call here may run inside a graph capture, except decode().
"""

import io
import os
import struct
import threading
import weakref
from dataclasses import dataclass, field
from os import O_CLOEXEC, O_RDONLY, close, open as open_fd

import torch

from .release import VerifiedFile, hash_fd, identity, pread_exact
from .ring import _decode, validate_ple_sidecar_header
from .spec_ext import MAX_SAFETENSORS_HEADER_BYTES, WIRE_WIDTH, read_header, require
from .tiering import (NVME_ROOT_ENV, RDMA_ROOT_ENV, _ReaderPool, _pinned_alloc_bytes, fadvise, require_tier,
                      run_all, settle, submit)

PAGE = 4096
E8M0_GROUP = 32
# vLLM shifts the scale byte into the exponent of a float32, so byte 0 is 0.0 and not 2^-127. Byte 255 would be infinity
# there and NaN in the format, so no row with it is served.
_E8M0 = (0.0, *(2.0 ** (e - 127) for e in range(1, 255)), float("nan"))
_RETIRED = []  # Buffers that a read or a copy may still use. They are never freed.


@dataclass(frozen=True)
class TableSpec:
    """The declared layout of one table. Two tables never share a spec, even when their numeric layouts are equal.

    codec bf16: owner.weight [rows, dim]. codec e4m3_ue8m0: owner.weight F8_E4M3 [rows, dim] and owner.scale F8_E8M0
    [rows, dim / 32], two planes of the same row. codec mul1_ring: the strict sidecar of ring.validate_ple_sidecar_header
    with this owner, whose companions must equal the values given here."""

    owner: str
    rows: int
    dim: int
    codec: str
    heads: int = 1
    k: int = 0
    companions: dict = field(default_factory=dict, compare=False)  # name -> exact int64 values

    def planes(self):
        """(tensor name, wire dtype, elements per row, bytes per row) of each plane."""
        if self.codec == "bf16":
            return ((f"{self.owner}.weight", "BF16", self.dim, 2 * self.dim),)
        if self.codec == "e4m3_ue8m0":
            require(self.dim % E8M0_GROUP == 0, f"{self.owner}: dim must be a multiple of {E8M0_GROUP}")
            groups = self.dim // E8M0_GROUP
            return ((f"{self.owner}.weight", "F8_E4M3", self.dim, self.dim), (f"{self.owner}.scale", "F8_E8M0", groups, groups))
        require(self.codec == "mul1_ring" and 1 <= self.k <= 8 and self.dim % 16 == 0, f"{self.owner}: unknown codec")
        width = 1 + self.dim * self.k // 16
        return ((f"{self.owner}.trellis", "I16", width, 2 * width),)

    @property
    def row_bytes(self):
        return sum(p[3] for p in self.planes())

    def check_scales(self, planes, count):
        """Refuse a scale that is not finite, before any row of the chunk leaves host memory."""
        if self.codec == "e4m3_ue8m0":
            bad = planes[1][:count] == 255
        elif self.codec == "mul1_ring":  # Each row starts with its FP16 scale.
            bad = planes[0][:count].view(torch.int16)[:, 0].bitwise_and(0x7C00) == 0x7C00
        else:
            return
        require(not bool(bad.any()), f"{self.owner}: a row has a scale that is not finite")


def table_source(release, name, tier):
    """A mirror or a raw table needs its own digest check. Otherwise keep the verified file open."""
    mirror = os.environ.get(RDMA_ROOT_ENV if tier == "rdma" else NVME_ROOT_ENV)
    if not mirror and name in release.verified:
        return release.open_verified(name)
    return os.path.join(mirror or release.root, name)


class OpenTable:
    """One descriptor from verification to last row. Check the storage tier even if the release verified the bytes."""

    def __init__(self, source: str | os.PathLike | VerifiedFile = None, spec: TableSpec = None,
                 sha256: str = None, tier: str = None, *, path=None):
        if source is None:  # Older callers pass the path by keyword.
            source, path = path, None
        verified = type(source) is VerifiedFile
        self.fd = source.take_fd() if verified else open_fd(source, O_RDONLY | O_CLOEXEC)
        try:
            require(path is None, "specify only one table source")
            require(isinstance(sha256, str) and len(sha256) == 64, f"{spec.owner}: a trusted sha256 is required")
            self.spec, self.sha256 = spec, sha256.lower()
            mismatch = f"{spec.owner}: file sha256 differs from the trusted digest"
            if verified:
                require(source.sha256 == self.sha256, mismatch)
            self.transport = require_tier(self.fd, tier, spec.owner)
            self.identity = identity(self.fd)
            if verified:
                require(self.identity == source.identity, f"{spec.owner}: file changed after its digest was verified")
            size, prefix = self.identity[2], pread_exact(self.fd, 8)
            n, = struct.unpack("<Q", prefix)
            require(0 < n <= min(MAX_SAFETENSORS_HEADER_BYTES, size - 8), f"{spec.owner}: invalid header length")
            head = prefix + pread_exact(self.fd, n, 8)
            self.offsets, companions = self._layout(*read_header(io.BytesIO(head), size, WIRE_WIDTH | {"F8_E8M0": 1}))
            if not verified:
                require(hash_fd(self.fd, size, head) == self.sha256, mismatch)
            self.companions = {name: pread_exact(self.fd, length, at) for name, (at, length) in companions.items()}
            fadvise(self.fd, 0, 0, "POSIX_FADV_RANDOM")
            for name, want in spec.companions.items():
                got = struct.unpack(f"<{len(self.companions[name]) // 8}q", self.companions[name])
                require(got == tuple(want), f"{spec.owner}: {name} differs from the config-derived values")
            self.check()
            self.close = weakref.finalize(self, close, self.fd)
        except BaseException:
            close(self.fd)
            raise

    def _layout(self, metadata, tensors, base):
        """The file offset of each plane, and (offset, bytes) of each companion. read_header has proved that the tensors
        fill the file with no gap and no overlap."""
        s, at = self.spec, {}
        for name, desc in tensors.items():
            at[name], base = (base, desc["n_bytes"]), base + desc["n_bytes"]
        if s.codec != "mul1_ring":
            for name, dtype, elements, _ in s.planes():
                desc = tensors.get(name, {})
                require((desc.get("dtype"), desc.get("shape")) == (dtype, [s.rows, elements]), f"{name}: expected {dtype} {[s.rows, elements]}")
            return tuple(at[p[0]][0] for p in s.planes()), {}
        found = validate_ple_sidecar_header(metadata, tensors)
        require((found.prefix, found.k, found.row_dim, found.rows, found.num_heads) == (s.owner, s.k, s.dim, s.rows, s.heads),
                f"{s.owner}: the sidecar declares another table: {found}")
        require({len(v) for n, v in s.companions.items() if n == "layer_multipliers"} == {found.num_layers},
                f"{s.owner}: layer_multipliers count")
        return (at[found.shard_names[0]][0],), {c: at[f"{s.owner}.{c}"] for c in ("head_bias", *s.companions)}

    def check(self):
        require(identity(self.fd) == self.identity, f"{self.spec.owner}: file changed after its digest was verified")


class ReadOp:
    """One launched read: exactly this table's descriptor and slabs, these rows and this many bytes."""

    __slots__ = ("io", "ids", "inverse", "flights", "nbytes", "launched")

    def __init__(self, io, ids, inverse, nbytes):
        self.io, self.ids, self.inverse, self.nbytes = io, ids, inverse, nbytes  # Not the RowTable: it must stay collectable.
        self.flights, self.launched = [], 0  # Outstanding (chunk, slab, row IDs, handles); bytes handed to the transport.


class _Io:
    """Descriptor, slabs and the one read in flight. It outlives its RowTable until every read and copy is done.

    A read owns the slabs until every handle has ended and every copy is fenced. If that cannot be shown, the slabs are
    retired: the table refuses all later work, and the memory is never used again."""

    def __init__(self, table, slabs, ext, inline_rows):
        self.table, self.slabs, self.ext, self.inline, self.pool = table, slabs, ext, inline_rows, None
        self.lock, self.op, self.events, self.closed, self.retired = threading.RLock(), None, [None] * len(slabs), False, False
        self.inverses = [None] * len(slabs)

    def launch(self, op, chunk, slab, ids):
        self.sync(slab)
        handles = []
        op.flights.append((chunk, slab, ids, handles))
        inline = {"inline_runs": self.inline} if len(op.ids) <= self.inline else {}
        for offset, plane, (_, _, _, width) in zip(self.table.offsets, self.slabs[slab], self.table.spec.planes()):
            dst = plane[:len(ids)]
            if self.ext is not None:
                handles.append(self.ext.ngram_gather_start_cpu(self.table.fd, offset, width, ids, 0, self.table.spec.rows, dst, **inline))
            else:
                self.pool = self.pool or _ReaderPool(8, "row-table")
                view, rows = memoryview(dst.numpy()).cast("B"), ids.tolist()
                for k in range(min(8, len(rows))):
                    handles.append(submit(self.pool, self._read, view, rows, k, offset, width))
            op.launched += len(ids) * width

    def _read(self, view, rows, k, offset, width):
        for i in range(k, len(rows), 8):
            if self.closed:
                return
            view[i * width:(i + 1) * width] = pread_exact(self.table.fd, width, offset + rows[i] * width)

    def land(self, op):
        """Wait for the oldest flight. Every plane of a chunk lands before any error is raised."""
        chunk, slab, _, handles = op.flights[0]
        try:
            if self.ext is None:
                settle(handles)
            else:  # A native handle is good for one wait, which raises only after its read has ended.
                run_all([lambda: self.ext.ngram_gather_wait_cpu(handles.pop(0))] * len(handles))
        except Exception:
            raise
        except BaseException:
            self.retire()  # An interrupt can hide whether the last read has ended.
            raise
        return chunk, slab

    def fence(self, slab, device):
        """Mark the end of the copies from a slab on the stream that carries them."""
        if device.type == "cuda":
            try:
                self.events[slab] = torch.cuda.current_stream(device).record_event()
            except BaseException:
                self.retire()
                raise

    def sync(self, slab):
        event = self.events[slab]
        if event is not None:
            query = getattr(event, "query", None)
            if query is None or not query():
                event.synchronize()
            self.events[slab] = None

    def stage_inverse(self, slab, inverse):
        """The last slab owns the pinned row indices until its copy event completes."""
        self.sync(slab)
        n, buf = len(inverse), self.inverses[slab]
        if buf is None or buf.numel() < n:
            cap = max(512, 1 << (n - 1).bit_length())
            buf = torch.empty(cap, dtype=torch.int64, device="cpu", pin_memory=True)
            self.inverses[slab] = buf
        dst = buf[:n]
        dst.copy_(inverse)
        return dst

    def drain(self):
        """End the read in flight. The table stays busy until all of it has ended."""
        errors = []
        while self.op is not None and self.op.flights:
            try:
                self.land(self.op)
            except Exception as exc:  # The reads have ended; only their result is bad.
                errors.append(exc)
            self.op.flights.pop(0)
        self.op = None
        if errors:
            raise errors[0]

    def retire(self):
        if not self.retired:
            # Keep the row IDs with the slabs even after drain clears the active operation.
            self.retired_op, self.retired, self.closed = self.op, True, True
            _RETIRED.append(self)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.pool and self.op:
                jobs = (job for *_, handles in self.op.flights for job in handles)
                if self.pool.defer(jobs, self._release):
                    return
            run_all([self.drain, self._release])

    def _release(self):
        self.op = None
        try:
            run_all([*(lambda s=slab: self.sync(s) for slab in range(len(self.slabs))),
                     lambda: self.pool and self.pool.shutdown(wait=False)])
        finally:
            if any(self.events):
                self.retire()
            elif not self.retired:
                self.table.close()


class RowTable:
    """Double-buffered reads of one table. budget_bytes bounds the row planes in both slabs. CUDA also stages the
    inverse indices for each slab on demand. page_cache_bytes bounds the file
    pages that reads leave behind, because on UMA they are device memory. A drop after each gather would cost more than
    the small gather of a decode step. A read of at most inline_rows rows runs on the calling thread: use it for a table
    whose read no other work hides, because waking the reader pool costs more than such a read."""

    def __init__(self, table: OpenTable, *, device="cpu", budget_bytes=8 << 20, page_cache_bytes=64 << 20, ext=None,
                 inline_rows=0, capturing=None):
        self.spec, self.device = table.spec, torch.device(device)
        require(inline_rows >= 0, f"{self.spec.owner}: inline_rows must be nonnegative")
        self.chunk = budget_bytes // (2 * self.spec.row_bytes)
        require(self.chunk >= 1, f"{self.spec.owner}: budget {budget_bytes} B is below two rows")
        pin = self.device.type == "cuda"
        require(ext is not None or not pin, f"{self.spec.owner}: serving on a GPU needs pqx_ext for the reads")
        # vLLM builds models under the target device, so each host buffer names its device.
        slabs = [[torch.empty((self.chunk, width), dtype=torch.uint8, device="cpu", pin_memory=pin)
                  for _, _, _, width in self.spec.planes()] for _ in range(2)]
        if ext is not None and inline_rows:
            none, width = torch.empty(0, dtype=torch.long, device="cpu"), self.spec.planes()[0][3]
            try:
                ext.ngram_gather_start_cpu(table.fd, 0, width, none, 0, self.spec.rows, slabs[0][0][:0], inline_runs=1)
            except TypeError as exc:
                raise ValueError("this pqx_ext cannot read rows on the calling thread; install a newer one") from exc
        self.ext, self._capturing = ext, capturing or (lambda: pin and torch.cuda.is_current_stream_capturing())
        self._io, self._page_limit, self._pages = _Io(table, slabs, ext, inline_rows), page_cache_bytes, 0
        self._finalizer = weakref.finalize(self, self._io.close)
        if self.spec.codec == "mul1_ring":
            bias = torch.frombuffer(bytearray(table.companions["head_bias"]), dtype=torch.half)
            require(bool(torch.isfinite(bias).all()), f"{self.spec.owner}: non-finite head_bias")
            self.head_bias = bias.view(self.spec.heads, self.spec.dim).to(self.device)
        self._scales = torch.tensor(_E8M0, dtype=torch.float32, device=self.device)

    def refuse_capture(self):
        if self._capturing():
            raise RuntimeError(f"{self.spec.owner}: file reads cannot run inside a graph capture; use breakable graphs or eager mode")

    def start(self, ids) -> ReadOp:
        """Launch the reads of ids (any shape, CPU integers). Duplicate rows are read once, except in a small read on the
        calling thread, which keeps the caller's order. A read that an earlier step started and never finished is drained
        first, so a failed step does not block the table; its handle is then stale."""
        io, s = self._io, self.spec
        self.refuse_capture()
        require(ids.device.type == "cpu" and ids.dtype in (torch.int32, torch.int64), f"{s.owner}: ids must be CPU integers")
        with io.lock:
            require(not io.closed, f"{s.owner}: table is closed")
            try:
                io.drain()
            except Exception:
                pass  # The abandoned read failed. Nobody waits for its rows.
            io.table.check()
            rows = ids.reshape(-1).long()
            rows, inverse = (rows, None) if len(rows) <= min(io.inline, self.chunk) else torch.unique(rows, return_inverse=True)
            require(not len(rows) or (0 <= int(rows.min()) and int(rows.max()) < s.rows), f"{s.owner}: row id out of range")
            op = io.op = ReadOp(io, rows, inverse, len(rows) * s.row_bytes)
            try:
                for chunk in range(min(2, -(-len(rows) // self.chunk))):
                    io.launch(op, chunk, chunk, self._ids(op, chunk))
            except BaseException:
                self._drain_quietly()
                raise
            return op

    def _drain_quietly(self):
        """End the read after an error that is already on its way to the caller."""
        try:
            self._io.drain()
        except Exception:
            pass

    def _ids(self, op, chunk):
        return op.ids[chunk * self.chunk:(chunk + 1) * self.chunk]

    def finish(self, op: ReadOp, out=None):
        """Packed rows [len(ids), row_bytes] on the device in the order of ids, in out if it is given. Only the pending op
        can finish. No byte reaches out before the file was checked after its last read."""
        io, s = self._io, self.spec
        self.refuse_capture()
        with io.lock:
            require(isinstance(op, ReadOp) and op.io is io and io.op is op, f"{s.owner}: stale, foreign or completed read")
            try:
                direct = op.inverse is None and out is not None
                rows = out if direct else torch.empty((len(op.ids), s.row_bytes), dtype=torch.uint8, device=self.device)
                inverse = None
                while op.flights:
                    chunk, slab = io.land(op)
                    last = op.launched == op.nbytes and len(op.flights) == 1
                    if last:
                        io.table.check()
                    part, at = len(self._ids(op, chunk)), 0
                    s.check_scales(io.slabs[slab], part)
                    try:
                        for plane in io.slabs[slab]:
                            width = plane.size(1)
                            rows[chunk * self.chunk:chunk * self.chunk + part, at:at + width].copy_(plane[:part], non_blocking=True)
                            at += width
                        if last and op.inverse is not None and self.device.type == "cuda":
                            if len(op.inverse) == 0:
                                inverse = torch.empty(0, dtype=torch.int64, device=self.device)
                            else:
                                inverse = io.stage_inverse(slab, op.inverse).to(self.device, non_blocking=True)
                    finally:
                        io.fence(slab, self.device)  # Also after a failed copy: an earlier one may still run.
                    op.flights.pop(0)
                    if len(ahead := self._ids(op, chunk + 2)):
                        io.launch(op, chunk + 2, slab, ahead)
                require(op.launched == op.nbytes, f"{s.owner}: moved {op.launched} B of {op.nbytes} B")
            except BaseException:
                self._drain_quietly()
                raise
            io.op = None
            self._pages += len(op.ids) * sum(width // PAGE + 2 for _, _, _, width in s.planes()) * PAGE
            if self._pages > self._page_limit:
                fadvise(io.table.fd, 0, 0, "POSIX_FADV_DONTNEED")
                self._pages = 0
            if op.inverse is None:
                return rows
            if inverse is None:
                inverse = op.inverse.to(self.device)
            return rows.index_select(0, inverse) if out is None else torch.index_select(rows, 0, inverse, out=out)

    def cancel(self, op: ReadOp):
        """Drain a read that nobody will consume, so its slabs are free and its late bytes reach no one."""
        with self._io.lock:
            require(op is not None and self._io.op is op, f"{self.spec.owner}: stale, foreign or completed read")
            self._io.drain()

    def decode(self, packed, dtype=torch.bfloat16, heads=slice(None)):
        """Packed rows to [n, dim]. Fixed shapes and no host read, so a graph can capture it. A ring table needs rows in
        (token, head) order over the hash heads `heads`, because each head has its own bias."""
        s = self.spec
        if s.codec == "bf16":
            return packed.view(torch.bfloat16).to(dtype)
        if s.codec == "e4m3_ue8m0":
            values = packed[:, :s.dim].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
            scales = self._scales[packed[:, s.dim:].long()].repeat_interleave(E8M0_GROUP, 1, output_size=s.dim)
            return (values * scales).to(dtype)
        return _decode(packed.view(torch.int16), s.k, None, self.head_bias[heads], s.dim, False, dtype,
                       None if self.ext is None else self.ext.ngram_dequant)

    @property
    def staging_bytes(self):
        """Host memory for row planes and inverse indices, including pinned allocation rounding."""
        return sum(_pinned_alloc_bytes(b.nbytes) if b.is_pinned() else b.nbytes
                   for buffers in (*self._io.slabs, self._io.inverses) for b in buffers if b is not None)

    def close(self):
        self._finalizer.detach()
        self._io.close()
