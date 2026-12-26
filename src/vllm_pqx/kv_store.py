"""KV cache files on local NVMe or an RDMA-mounted store, through vLLM's own OffloadingConnector. No vLLM patch.

    --load-format pqx --kv-cache-host-pinned --no-swa-bounded-replay --kv-transfer-config '{"kv_connector": "PqxKVConnector",
      "kv_connector_module_path": "vllm_pqx.kv_store", "kv_role": "kv_both", "kv_load_failure_policy": "recompute",
      "kv_connector_extra_config": {"spec_name": "PqxKVStoreSpec", "spec_module_path": "vllm_pqx.kv_store",
      "root_dir": "<dir>", "require_tier": "nvme"}}'

The store is off unless these options are given. vLLM keeps block hashing, scheduling, asynchronous loads and stores, and
group rules. This module adds what its file path lacks: a name space bound to the verified release and to the stored
representation of every layer cache of the whole model, a digest in each file that covers the block's own name and bytes,
proof of the storage tier, and transfers between the file and the KV pages past the page cache.

The engine must run in its own process, as `vllm serve` does. With VLLM_ENABLE_V1_MULTIPROCESSING=0 the engine polls for
the load without a pause and holds the interpreter lock, so the transfer threads almost stop. The connector refuses that.

The store has no eviction; min_free_bytes is its only limit. DeepSeek V4.1 at 1,048,576 tokens takes 1.91 GB without
windows. If vLLM stores every window block that it computes, 256 tokens are 17 files of 466,944 B, or 32.5 GB in all.
"""

import contextlib
import ctypes
import hashlib
import importlib.metadata
import json
import logging
import mmap
import os
import re
import struct
import sys
import threading
import uuid
from concurrent.futures import wait as futures_wait
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.spec import FSOffloadingSpec
from vllm.v1.kv_offload.fs.worker import ThreadPoolFSWorker

from .release import RELEASE_ENV
from .spec_ext import require
from .tiering import require_tier, statx, storage_of, submit

logger = logging.getLogger(__name__)
ALIGN = 4096  # Every page starts at a multiple of this in the file, so any drive accepts the offset and the length.
DRAIN_SECONDS = 60
CONFIG_KEYS = frozenset({"require_tier", "min_free_bytes", "io_threads", "allow_window_replay", "descriptor"})
# DeepSeek V4.1: (state, bytes of one row) -> what the row holds. vLLM fc6955592 selects the row by GPU generation. A size
# that is not here is refused.
RECORDS = {
    ("window", 528): "E4M3[512], UE8M0 scale per 32",
    ("window", 584): "E4M3[448], BF16[64] RoPE tail, UE8M0 scale per 64, pad[1]",
    ("compressed", 288): "E2M1[512], E4M3 scale per 16",
    ("compressed", 528): "E4M3[512], UE8M0 scale per 32",
    ("compressed", 584): "E4M3[448], BF16[64] RoPE tail, UE8M0 scale per 64, pad[1]",
    ("index", 68): "E2M1[128], UE8M0 scale per 32",
    ("index", 132): "E4M3[128], FP32 scale",
}


def _rows(groups):
    """One row for each layer cache in the groups that vLLM offers for hash-addressed stores."""
    for number, group in enumerate(groups):
        if group.enable_kv_transfer and group.prefix_cacheable:
            for name, spec in group.kv_cache_specs.items():
                yield {"group": number, "layer": name, "tokens_per_block": spec.block_size,
                       "tokens_per_row": str(spec.tokens_per_state), "row_bytes": spec.state_content_size_bytes,
                       "page_bytes": spec.page_size_bytes, "dtype": str(getattr(spec, "dtype", None)),
                       "cache_dtype": str(getattr(spec, "cache_dtype_str", None)),
                       "quant_mode": str(getattr(spec, "kv_quant_mode", None))}


def _require_v41_state(text, rows, allow_window_replay):
    """DeepSeek V4.1 state: compressed KV and index keys of every KV source layer at its ratio, and the window of every
    layer. The compressor's open row is not stored, so a block must end at a closed one."""
    found = set()
    for row in rows:
        name, size, ratio = row["layer"], row["row_bytes"], int(row["tokens_per_row"])
        state = "window" if name.endswith("swa_cache") else "index" if name.endswith("k_cache") else "compressed"
        require((state, size) in RECORDS, f"KV store: {name} has an unknown {state} record of {size} B")
        require(row["tokens_per_block"] % ratio == 0, f"KV store: a block of {name} ends inside a compressed row")
        row |= {"state": state, "record": RECORDS[state, size]}
        found.add((state, int(re.search(r"layers\.(\d+)\.", name)[1]), ratio))
    wanted = {(s, n, text["compress_ratios"][n]) for s in ("compressed", "index") for n in text["kv_source_layer_ids"]}
    windows = {("window", n, 1) for n in range(text["num_hidden_layers"])}
    if allow_window_replay and not any(state == "window" for state, *_ in found):
        windows = set()
    require(found == wanted | windows,
            f"KV store: the stored state is not complete. Missing {sorted((wanted | windows) - found)}, unexpected "
            f"{sorted(found - wanted - windows)}. Start vLLM with --no-swa-bounded-replay to store the windows, or accept a "
            f"rebuilt window with allow_window_replay")


def describe(text, kv_cache_config, *, allow_window_replay=False) -> dict:
    """What every process of one engine must agree on: the stored representation of every layer cache of the whole model,
    and the layers of each pipeline stage. A rank holds only the caches of its stage; they must equal the global rows."""
    rows = list(_rows(kv_cache_config.global_kv_cache_groups or kv_cache_config.kv_cache_groups))
    own, stages = list(_rows(kv_cache_config.kv_cache_groups)), [sorted(s.layers) for s in kv_cache_config.pipeline_stages]
    require(all(row in rows for row in own) and {r["layer"] for r in own} in (
        {r["layer"] for r in rows}, *({r["layer"] for r in rows if r["layer"] in stage} for stage in stages)),
        "KV store: the layer caches of this process are not one pipeline stage of the global plan")
    if text.get("kv_source_layer_ids"):
        _require_v41_state(text, rows, allow_window_replay)
    return {"rows": rows, "stages": stages, "window": text.get("sliding_window") if text.get("kv_source_layer_ids") else None}


def _runtime_versions():
    """The scheduler can read package metadata before a worker imports the extension."""
    def version(name):
        if loaded := getattr(sys.modules.get(name), "__version__", None):
            return loaded
        try:
            return importlib.metadata.version(name.replace("_", "-"))
        except importlib.metadata.PackageNotFoundError:
            return None

    return {name: version(name) for name in ("vllm", "pqx_ext")}


class PqxKVConnector(OffloadingConnector):
    """vLLM's connector, plus the descriptor. vLLM gives the KV specs to a connector but not to an offloading spec. The
    config and the pin come from the release that this engine verified and that its loader reads."""

    def __init__(self, vllm_config, role, kv_cache_config):
        require(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1").strip() != "0",
                "KV store: the engine must run in its own process; unset VLLM_ENABLE_V1_MULTIPROCESSING or set it to 1")
        transfer, quant = vllm_config.kv_transfer_config, getattr(vllm_config, "quant_config", None)
        extra, release = transfer.kv_connector_extra_config, getattr(quant, "release", None)
        require(release is not None and set(quant.checkpoint.key_files.values()) <= release.verified,
                f"KV store: serve a PQX release that {RELEASE_ENV} pins, so that the stored state names the weights that ran")
        require(transfer.kv_load_failure_policy == "recompute", "KV store: a lost or damaged block needs kv_load_failure_policy=recompute")
        replay = extra.get("allow_window_replay", False)
        require(type(replay) is bool, f"KV store: allow_window_replay must be true or false, not {replay!r}")
        config = json.loads(release.read("config.json"))
        extra["descriptor"] = {"release": release.pin, "runtime": _runtime_versions()} | describe(
            config.get("text_config", config), kv_cache_config, allow_window_replay=replay)
        super().__init__(vllm_config, role, kv_cache_config)


class RankLocalFiles(FileMapper):
    """Each rank writes to its own disk, and the scheduler sees only the disk of rank 0. A block that another rank lost
    fails its load, and vLLM computes it again."""

    def get_all_rank_file_names(self, key):
        return [self.get_file_name(key)]


class PqxKVStoreSpec(FSOffloadingSpec):
    extra_config_keys = FSOffloadingSpec.extra_config_keys | {"fs_backend", "fs_backend_module_path"} | CONFIG_KEYS

    @classmethod
    def _backend(cls, extra):
        return {**extra, "fs_backend": "PinnedKVWorker", "fs_backend_module_path": __name__}

    @classmethod
    def get_extra_config_keys(cls, extra_config):
        return super().get_extra_config_keys(cls._backend(extra_config))

    @classmethod
    def kv_cache_access(cls, extra_config):
        return super().kv_cache_access(cls._backend(extra_config))

    def __init__(self, config):
        extra = self._backend(config.extra_config)
        descriptor, root, tier = extra.get("descriptor"), extra.get("root_dir"), extra.get("require_tier")
        require(isinstance(descriptor, dict), "KV store: select the kv_connector PqxKVConnector")
        extra["descriptor"] = descriptor = descriptor | {"runtime": _runtime_versions()}
        require(isinstance(root, str) and os.path.isabs(root) and os.path.isdir(root),
                f"KV store: root_dir {root!r} is not an absolute path of an existing directory")
        storage = storage_of(root)
        require(tier in (None, storage.kind), f"KV store: require_tier={tier}, but {root} is served by {storage.kind}")
        require(not storage.read_only, f"KV store: {root} is mounted read-only")
        # Each process names only its own layers here. The names of the whole model give every process the same paths.
        groups = tuple(replace(g, layer_names=tuple(r["layer"] for r in descriptor["rows"] if r["group"] == g.group_id))
                       for g in config.groups)
        for g in groups:
            if descriptor["window"] and any(name.endswith("swa_cache") for name in g.layer_names):
                kept = (g.sliding_window_size_in_chunks or 0) * g.tokens_per_block
                require(kept >= descriptor["window"], f"KV store: group {g.group_id} keeps {kept} of {descriptor['window']} window tokens")
        layout = json.dumps([descriptor, config.model.dtype, config.kv_cache_layout, config.worker_kv_bytes_per_block,
                             config.cache.tokens_per_hash,
                             [[g.group_id, g.tokens_per_block, g.sliding_window_size_in_chunks, g.layer_names] for g in groups]],
                            sort_keys=True)
        extra["root_dir"] = f"{root}/{hashlib.sha256(layout.encode()).hexdigest()}"
        os.makedirs(extra["root_dir"], exist_ok=True)
        temporary = Path(extra["root_dir"], f".layout-{uuid.uuid4().hex}")
        temporary.write_text(layout)
        os.replace(temporary, f"{extra['root_dir']}/layout.json")  # For readers. Its digest names the directory.
        super().__init__(replace(config, extra_config=extra))
        apart = config.parallel.world_size > config.parallel.local_world_size and storage.kind not in ("nfs", "rdma")
        self.file_mapper = (RankLocalFiles if apart else FileMapper).from_offloading_spec(
            root_dir=extra["root_dir"], offloading_spec=SimpleNamespace(config=replace(self.config, groups=groups)),
            blocks_per_file=self.blocks_per_chunk, parallel_agnostic=True)


class PinnedKVWorker(ThreadPoolFSWorker):
    """Moves blocks between files and KV pages that the CPU can address: the --kv-cache-host-pinned cache of an
    integrated GPU. A discrete GPU keeps KV in its own memory; use vLLM's TieringOffloadingSpec there.

    A block is one file: each page at the next multiple of ALIGN, then the digest. The whole pages of 4 KiB move directly
    between the drive and the KV page. Only the rest of a KV page, below 4 KiB, goes through a small buffer."""

    extra_config_keys = CONFIG_KEYS

    def __init__(self, file_mapper, blocks_per_file, device, kv_caches, root_dir, extra_config):
        require(blocks_per_file == 1, "KV store: use the default block_size; one file holds one whole block")
        for ref in kv_caches.tensors:
            require(_host_addressable(ref.tensor), "KV store: KV pages are not host memory; start vLLM with "
                                                   "--kv-cache-host-pinned (integrated GPUs), or use TieringOffloadingSpec")
        os.makedirs(root_dir, exist_ok=True)
        self.root, self.min_free, self._local = root_dir, int(extra_config.get("min_free_bytes", 4 << 30)), threading.local()
        self._probe(extra_config.get("require_tier"))
        super().__init__(file_mapper=file_mapper, blocks_per_file=blocks_per_file, device=device,
                         max_io_threads=int(extra_config.get("io_threads", 16)))

    def _probe(self, tier):
        """Find how the store's file system does direct I/O, and prove the tier, on a file of its own."""
        path = Path(self.root, f".probe-{uuid.uuid4().hex}")
        try:
            path.write_bytes(os.urandom(4 << 20))
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            try:
                kind = storage_of(fd).kind
                self.transport = require_tier(fd, tier, "KV store") if tier else None
                self.direct, self.memory_align = _direct_io(fd, path, kind)
            finally:
                os.close(fd)
        finally:
            path.unlink(missing_ok=True)
        require(self.direct or not tier, f"KV store: {self.root} has no direct I/O, so blocks would fill the page cache")
        logger.info("KV store %s: %s, direct I/O %s, buffer alignment %d B", self.root, kind, bool(self.direct), self.memory_align)

    def _digest(self, file_path, pages):
        # The path names the release and representation, the rank, the group and the block hash.
        name = os.path.relpath(file_path, os.path.dirname(self.root)).encode()
        digest = hashlib.sha256(struct.pack(f"<{len(pages) + 1}Q", len(name), *map(len, pages)) + name)
        for page in pages:
            digest.update(page)
        return digest.digest()

    def _plan(self, ops):
        """(pages, transfer list, [(rest of a page, its place in the buffer)], place of the digest, file bytes). vLLM's own
        file_offset is page index times page size, which overlaps when the pages of one group have different sizes."""
        pages = [memoryview((ctypes.c_ubyte * op.size_bytes).from_address(op.device_ptr)).cast("B") for op in ops]
        whole = [0 if op.device_ptr % self.memory_align else op.size_bytes // ALIGN * ALIGN for op in ops]
        rests = [-(-(op.size_bytes - n) // ALIGN) * ALIGN for op, n in zip(ops, whole)]
        need = sum(rests) + ALIGN
        if len(getattr(self._local, "buffer", b"")) < need:
            self._local.buffer = mmap.mmap(-1, need)
        buffer, at, moves, copies = memoryview(self._local.buffer), 0, [], []
        for page, n, room in zip(pages, whole, rests):
            place, at = buffer[at:at + room], at + room
            moves += [page[:n], place]
            copies.append((page[n:], place))
        return pages, [*moves, buffer[at:at + ALIGN]], copies, buffer[at:at + 32], sum(whole) + need

    def write_block(self, file_path, ops):
        pages, moves, copies, trailer, total = self._plan(ops)
        try:
            if os.stat(file_path).st_size == total:
                return  # The name is a content hash inside this release's name space.
        except FileNotFoundError:
            pass
        st = os.statvfs(self.root)
        if st.f_bavail * st.f_frsize < self.min_free + total:
            raise OSError(28, "KV store is at its free-space limit; the block is not stored")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        for rest, place in copies:
            place[:len(rest)], place[len(rest):] = rest, bytes(len(place) - len(rest))
        moves[-1][:] = bytes(ALIGN)
        trailer[:] = self._digest(file_path, pages)
        temporary = f"{file_path}.{uuid.uuid4().hex}.tmp"
        try:
            fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC | self.direct, 0o600)
            try:
                _all(os.pwritev, fd, moves, total)
                self._drop_cache(fd)
            finally:
                os.close(fd)
            os.replace(temporary, file_path)  # No fsync: after a crash, a torn file fails its digest.
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def read_block(self, file_path, ops):
        """vLLM lets a request use these pages only after this call returns, so a failed digest publishes nothing. A file
        that ends early or fails its digest is removed; otherwise the next store would keep it."""
        pages, moves, copies, trailer, total = self._plan(ops)
        fd = os.open(file_path, os.O_RDONLY | os.O_CLOEXEC | self.direct)
        try:
            try:
                _all(os.preadv, fd, moves, total)
                for rest, place in copies:
                    rest[:] = place[:len(rest)]
                if trailer != self._digest(file_path, pages):
                    raise OSError(5, f"{file_path}: digest mismatch")
            except OSError:
                self._discard(file_path, fd)
                raise
            self._drop_cache(fd)
        finally:
            os.close(fd)

    _load_block = read_block  # vLLM's wrapper removes short files by its own offsets, which this file format does not use.

    def _drop_cache(self, fd):
        if not self.direct:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)

    @staticmethod
    def _discard(file_path, fd):
        """Remove the file that was read. A writer can replace it at any time, so nothing is deleted under its name: the
        rename takes the file that has the name now, and only then can the identity check and the removal see one file. A
        newer file gets its name back, unless a still newer one has it."""
        taken = f"{file_path}.{uuid.uuid4().hex}.bad"
        try:
            os.rename(file_path, taken)
        except FileNotFoundError:
            return
        bad, now = os.fstat(fd), os.stat(taken)
        if (now.st_dev, now.st_ino) != (bad.st_dev, bad.st_ino):
            with contextlib.suppress(FileExistsError):
                os.link(taken, file_path)
        os.unlink(taken)

    def submit_io(self, file_ops, is_store, ready_event):
        """Every file of a job, or none: vLLM registers a job only after all of its files are submitted, so a file that is
        already in flight when a later submit fails must end here."""
        move = self.write_block if is_store else self._load_block

        def transfer(path, ops):
            ready_event.synchronize()
            move(path, ops)

        started = []
        try:
            for path, ops in file_ops:
                started.append(submit(self._pool, transfer, path, ops))
        except BaseException:
            self._end(started)
            raise
        return started

    @staticmethod
    def _settle(completions):
        """Wait until no I/O thread uses the KV pages any more. vLLM's own wait stops at the first failed file, while the
        other files of the job still write to their pages."""
        late = futures_wait(completions, timeout=DRAIN_SECONDS).not_done
        if late:
            raise RuntimeError(f"KV store: {len(late)} transfers did not end in {DRAIN_SECONDS} s and may still write to KV pages")

    def wait(self, job_ids):
        completions = list(self._completions(job_ids))
        self._settle(completions)
        for completion in completions:
            completion.result()

    @staticmethod
    def _end(completions):
        """Cancel what has not started and wait for the rest, however long it takes: the caller frees the KV pages next."""
        started = [c for c in completions if not c.cancel()]
        while late := futures_wait(started, timeout=DRAIN_SECONDS).not_done:
            logger.error("KV store: %d transfers still use KV pages after %s s; waiting for them", len(late), DRAIN_SECONDS)
        return started

    def shutdown(self):
        """get_finished reports a failed job. A stop only ends the I/O, so it does not raise that error again."""
        started = self._end([c for t in self._transfers.values() for c in t.completions])
        self._transfers.clear()
        self._pool.shutdown(wait=True)
        if failed := sum(c.exception() is not None for c in started):
            logger.warning("KV store: %d transfers had failed when the worker stopped", failed)
        self.shutdown_backend()


def _all(call, fd, views, total):
    """preadv or pwritev until every byte moved. One call takes at most IOV_MAX (1024) buffers."""
    done, views = 0, [v for v in views if len(v)]
    while views:
        n = call(fd, views[:1024], done)
        if n <= 0:
            raise OSError(5, f"short KV store transfer: {done} B of {total} B")
        done += n
        while views and n >= len(views[0]):
            n -= len(views.pop(0))
        if n:
            views[0] = views[0][n:]
    require(done == total, "KV store transfer size")


def _direct_io(fd, path, kind):
    """(O_DIRECT or 0, required alignment of a buffer address). The kernel reports the alignment of local file systems. NFS
    has no such rule and reports nothing."""
    raw, want = statx(fd, 0x2000), 0x2000  # STATX_DIOALIGN
    memory, offset = struct.unpack_from("<II", raw, 152) if struct.unpack_from("<I", raw)[0] & want else (
        (1, 1) if kind in ("nfs", "rdma") else (512, ALIGN))
    try:
        os.close(os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECT))
    except OSError as exc:
        if exc.errno != 22:
            raise
        memory = 0
    return (os.O_DIRECT, memory) if memory and offset <= ALIGN else (0, 1)


def _host_addressable(tensor):
    """True for CPU memory and for a CUDA view of host-registered memory, which has the same address on both sides."""
    if tensor.device.type == "cpu":
        return True
    kind = ctypes.c_uint()
    cuda = ctypes.CDLL("libcuda.so.1")
    memory_type, host = 2, 1  # CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_MEMORYTYPE_HOST
    rc = cuda.cuPointerGetAttribute(ctypes.byref(kind), memory_type, ctypes.c_uint64(tensor.data_ptr()))
    pointer = ctypes.c_uint64()
    rc |= cuda.cuPointerGetAttribute(ctypes.byref(pointer), 4, ctypes.c_uint64(tensor.data_ptr()))  # HOST_POINTER
    return rc == 0 and kind.value == host and pointer.value == tensor.data_ptr()


if torch.version.hip is not None:  # vLLM allows a host-pinned KV cache only on integrated CUDA GPUs.
    raise ImportError("vllm_pqx.kv_store needs CUDA; use vLLM's TieringOffloadingSpec on ROCm")
