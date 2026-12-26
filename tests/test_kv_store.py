"""KV store files: name space, digest over name and bytes, atomic writes, refusals. vLLM's bases are minimal doubles that
keep its call order; a container job runs the same checks on the real classes."""

import errno
import hashlib
import json
import mmap
import os
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm_pqx import tiering

PAGE = 4096


@dataclass(frozen=True)
class Group:
    group_id: int
    tokens_per_block: int
    layer_names: tuple
    sliding_window_size_in_chunks: int | None = None


@dataclass(frozen=True)
class Config:
    model: NS
    groups: tuple
    extra_config: dict = field(default_factory=dict)
    kv_cache_layout: str = "blnhc"
    worker_kv_bytes_per_block: int = 100
    cache: NS = field(default_factory=lambda: NS(tokens_per_hash=256))
    parallel: NS = field(default_factory=lambda: NS(world_size=1, local_world_size=1, rank=0, pp_size=1))


@pytest.fixture
def kv(monkeypatch):
    class FileMapper:
        """vLLM's rule: the folder is a digest of the group layout, and the rank is outside of it."""

        def __init__(self, root, groups, rank, ranks):
            text = json.dumps([[g.tokens_per_block, list(g.layer_names)] for g in groups])
            self.base, self.rank, self.ranks = f"{root}/{hashlib.sha256(text.encode()).hexdigest()[:12]}", rank, ranks

        @classmethod
        def from_offloading_spec(cls, root_dir, offloading_spec, blocks_per_file=1, parallel_agnostic=False):
            c = offloading_spec.config
            assert blocks_per_file == 1 and parallel_agnostic is True
            return cls(root_dir, c.groups, c.parallel.rank, c.parallel.pp_size)

        def get_file_name(self, key):
            return f"{self.base}_r{self.rank}/{key}.bin"

        def get_all_rank_file_names(self, key):
            return [f"{self.base}_r{r}/{key}.bin" for r in range(self.ranks)]

    class Spec:
        extra_config_keys, blocks_per_chunk = frozenset({"root_dir"}), 1

        @classmethod
        def get_extra_config_keys(cls, extra):
            assert extra["fs_backend_module_path"] == "vllm_pqx.kv_store"
            return cls.extra_config_keys

        def __init__(self, config):
            self.config = config

    class Worker:
        """vLLM's job table and thread pool."""

        def __init__(self, file_mapper, blocks_per_file, device, max_io_threads):
            self.threads, self._transfers, self._pool = max_io_threads, {}, ThreadPoolExecutor(max_io_threads)

        def submit(self, job, calls):
            self._transfers[job] = NS(completions=[self._pool.submit(*call) for call in calls])

        def _completions(self, jobs):
            for job in jobs:
                yield from self._transfers[job].completions if job in self._transfers else ()

        def get_finished(self):
            done = {j: all(c.exception() is None for c in t.completions) for j, t in self._transfers.items()
                    if all(c.done() for c in t.completions)}
            for job in done:
                del self._transfers[job]
            return done

        def shutdown_backend(self):
            self.stopped = True

    class Connector:
        def __init__(self, vllm_config, role, kv_cache_config):
            self.extra = vllm_config.kv_transfer_config.kv_connector_extra_config

    for name, attrs in (("vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector", {"OffloadingConnector": Connector}),
                        ("vllm.v1.kv_offload.file_mapper", {"FileMapper": FileMapper}),
                        ("vllm.v1.kv_offload.fs.spec", {"FSOffloadingSpec": Spec}),
                        ("vllm.v1.kv_offload.fs.worker", {"ThreadPoolFSWorker": Worker})):
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            if (prefix := ".".join(parts[:i])) not in sys.modules:
                monkeypatch.setitem(sys.modules, prefix, ModuleType(prefix))
        vars(sys.modules[name]).update(attrs)
    from vllm_pqx import kv_store
    yield kv_store
    sys.modules.pop("vllm_pqx.kv_store", None)  # It is bound to the doubles above.
    vars(sys.modules["vllm_pqx"]).pop("kv_store", None)


def random_pages(rows, size, seed=0):
    """Page-aligned memory with fixed content."""
    data = np.random.default_rng(seed).integers(0, 256, rows * size, dtype=np.uint8)
    memory = mmap.mmap(-1, rows * size)
    memory[:] = data.tobytes()
    return torch.frombuffer(memory, dtype=torch.uint8).view(rows, size)


def worker(kv, root, pages, direct=False, **extra):
    """The file system of the test may restrict direct I/O, so the tests of the format read and write without it."""
    caches = NS(tensors=[NS(tensor=pages, page_size_bytes=pages.size(1))])
    w = kv.PinnedKVWorker(NS(), 1, torch.device("cpu"), caches, str(root), {"min_free_bytes": 0, **extra})
    if not direct:
        w.direct, w.memory_align = 0, 1
    return w


def ops(pages, *rows):
    size = pages.size(1)
    return [NS(device_ptr=pages.data_ptr() + r * size, size_bytes=size, file_offset=i * size) for i, r in enumerate(rows)]


def file_bytes(root, path, *payloads):
    """The file format, from its description: each page at the next multiple of 4 KiB, then the digest of name and pages."""
    body = b"".join(p + bytes(-len(p) % PAGE) for p in payloads)
    name = os.path.relpath(path, os.path.dirname(root)).encode()
    head = b"".join(n.to_bytes(8, "little") for n in (len(name), *map(len, payloads)))
    return body + hashlib.sha256(head + name + b"".join(payloads)).digest() + bytes(PAGE - 32)


@pytest.mark.parametrize("size", (1, 4064, 4096, 36864 + 512, 4224, 37440))
def test_round_trip_is_exact_and_detects_every_substitution(kv, tmp_path, size):
    pages = random_pages(6, size)
    want, w = pages.clone(), worker(kv, tmp_path, pages)
    path, other = f"{tmp_path}/ab/cd_g0/x.bin", f"{tmp_path}/ab/cd_g1/x.bin"
    w.write_block(path, ops(pages, 0, 1, 2))
    raw = open(path, "rb").read()
    assert raw == file_bytes(tmp_path, path, *(want[i].numpy().tobytes() for i in range(3)))
    assert os.listdir(f"{tmp_path}/ab/cd_g0") == ["x.bin"]
    w.read_block(path, ops(pages, 5, 4, 3))
    assert torch.equal(pages[[5, 4, 3]], want[[0, 1, 2]]) and torch.equal(pages[:3], want[:3])
    inode = os.stat(path).st_ino
    w.write_block(path, ops(pages, 3, 3, 3))  # The name is a content hash: an existing block stays.
    assert os.stat(path).st_ino == inode and open(path, "rb").read() == raw
    os.makedirs(os.path.dirname(other))
    os.link(path, other)  # Valid bytes under the name of another group.
    with pytest.raises(OSError, match="digest mismatch"):
        w.read_block(other, ops(pages, 5, 4, 3))
    assert not os.path.exists(other) and os.path.exists(path)
    for at in (0, len(raw) - PAGE):  # A page byte and a digest byte.
        damaged = bytearray(raw)
        damaged[at] ^= 1
        open(path, "wb").write(damaged)
        with pytest.raises(OSError, match="digest mismatch"):
            w.read_block(path, ops(pages, 5, 4, 3))
        assert not os.path.exists(path)


def test_a_short_file_is_removed_and_written_again(kv, tmp_path):
    """A file that lost only its digest still holds every page, so a check of the page bytes would keep it for ever."""
    pages = random_pages(4, 5000)
    w, path = worker(kv, tmp_path, pages), f"{tmp_path}/x.bin"
    w.write_block(path, ops(pages, 0, 1))
    raw = open(path, "rb").read()
    for keep in (len(raw) - PAGE, len(raw) - PAGE + 16, 100, 0):
        open(path, "wb").write(raw[:keep])
        with pytest.raises(OSError, match="short KV store transfer|digest mismatch"):
            w.read_block(path, ops(pages, 2, 3))
        assert not os.path.exists(path)
        open(path, "wb").write(raw[:keep])
        w.write_block(path, ops(pages, 0, 1))  # A store also replaces it without a load in between.
        assert open(path, "rb").read() == raw


def test_the_repair_keeps_a_newer_file(kv, tmp_path, monkeypatch):
    pages = random_pages(4, PAGE)
    w, path = worker(kv, tmp_path, pages), f"{tmp_path}/x.bin"
    w.write_block(path, ops(pages, 0))
    good = open(path, "rb").read()
    open(path, "wb").write(bytes(len(good)))
    real = w._digest

    def replaced_meanwhile(*args):  # Another rank stores the block between the read and the repair.
        open(path + ".new", "wb").write(good)
        os.replace(path + ".new", path)
        return real(*args)

    monkeypatch.setattr(w, "_digest", replaced_meanwhile)
    with pytest.raises(OSError, match="digest mismatch"):
        w.read_block(path, ops(pages, 1))
    monkeypatch.setattr(w, "_digest", real)
    w.read_block(path, ops(pages, 1))
    assert torch.equal(pages[1], pages[0])


@pytest.mark.parametrize("call", ("rename", "stat", "link", "unlink"))
def test_the_cleanup_never_deletes_a_file_that_a_writer_has_replaced(kv, tmp_path, monkeypatch, call):
    """The writer publishes a repaired block right before each system call of the cleanup, so also between check and removal."""
    pages = random_pages(4, PAGE)
    w, path, published = worker(kv, tmp_path, pages), f"{tmp_path}/x.bin", []
    w.write_block(path, ops(pages, 0))
    good, real = open(path, "rb").read(), getattr(os, call)
    open(path, "wb").write(bytes(len(good)))

    def replaced(*args, **kwargs):
        published.append(1)
        open(path + ".new", "wb").write(good)
        os.replace(path + ".new", path)
        return real(*args, **kwargs)

    if call == "link":  # Only a cleanup that has taken a newer file comes here, and then a still newer one appears.
        rename = os.rename
        monkeypatch.setattr(os, "rename", lambda *a: (open(path + ".n", "wb").write(good), os.replace(path + ".n", path), rename(*a))[2])
    monkeypatch.setattr(os, call, replaced)
    with pytest.raises(OSError, match="digest mismatch"):
        w.read_block(path, ops(pages, 1))
    monkeypatch.undo()
    assert published and os.listdir(tmp_path) == ["x.bin"]
    w.read_block(path, ops(pages, 1))
    assert torch.equal(pages[1], pages[0])


def test_refusals_leave_no_file(kv, tmp_path, monkeypatch):
    pages = random_pages(3, PAGE)
    path = f"{tmp_path}/b.bin"
    full = worker(kv, tmp_path, pages, min_free_bytes=1 << 60)
    with pytest.raises(OSError, match="free-space limit"):
        full.write_block(path, ops(pages, 0))
    w = worker(kv, tmp_path, pages, io_threads=3)
    assert w.threads == 3
    monkeypatch.setattr(os, "pwritev", lambda *a: (_ for _ in ()).throw(OSError(errno.EIO, "drive error")))
    with pytest.raises(OSError, match="drive error"):
        w.write_block(path, ops(pages, 0))
    assert os.listdir(tmp_path) == []
    with pytest.raises(ValueError, match="default block_size"):
        kv.PinnedKVWorker(NS(), 2, torch.device("cpu"), NS(tensors=[]), str(tmp_path), {})
    monkeypatch.setattr(kv, "_host_addressable", lambda t: False)
    with pytest.raises(ValueError, match="kv-cache-host-pinned"):
        worker(kv, tmp_path, pages)


def test_transfers_split_at_the_buffer_limit(kv, tmp_path):
    pages = random_pages(2600, 7)
    want, w = pages.clone(), worker(kv, tmp_path, pages)
    w.write_block(f"{tmp_path}/n.bin", ops(pages, *range(1300)))
    w.read_block(f"{tmp_path}/n.bin", ops(pages, *range(1300, 2600)))
    assert torch.equal(pages[1300:], want[:1300])


RATIOS = [0, 0, *[2] * 18, *[1] * 20, 0, 0, 0]
TEXT = {"sliding_window": 128, "kv_source_layer_ids": [2, 8, 14, 20], "num_hidden_layers": 40, "compress_ratios": RATIOS}


def cache(size, ratio, block=256):
    return NS(block_size=block, tokens_per_state=ratio, state_content_size_bytes=size, page_size_bytes=size * block // ratio,
              dtype="torch.uint8", cache_dtype_str="fp8_ds_mla", kv_quant_mode="none")


def plan(window=584, compressed=584, index=132, sources=(2, 8, 14, 20), index_sources=None, windows=range(40), ratios=RATIOS,
         stage=None, cut=20, block=256):
    """vLLM's plan for DeepSeek V4.1: one group of compressed KV and index keys, four groups of windows. stage 0 or 1 is
    the config of a rank of that pipeline stage; None is the scheduler, or a single stage."""
    full = {f"model.layers.{i}.self_attn.attn": cache(compressed, ratios[i], block) for i in sources}
    full |= {f"model.layers.{i}.self_attn.attn.indexer.k_cache": cache(index, ratios[i], block) for i in index_sources or sources}
    swa = [{f"model.layers.{i}.self_attn.attn.swa_cache": cache(window, 1, 64) for i in windows if i % 4 == g} for g in range(4)]
    groups = [g for g in (full, *swa) if g]
    layers = [{n for g in groups for n in g if (int(n.split(".")[2]) >= cut) == s} for s in (False, True)]

    def view(keep):
        return tuple(NS(enable_kv_transfer=True, prefix_cacheable=True, kv_cache_specs={n: s for n, s in g.items() if keep(n)}) for g in groups)

    return NS(global_kv_cache_groups=view(lambda n: True), kv_cache_groups=view(lambda n: stage is None or n in layers[stage]),
              pipeline_stages=tuple(NS(layers=frozenset(x)) for x in layers) if stage is not None or cut != 20 else (NS(layers=frozenset(layers[0] | layers[1])),))


def test_the_descriptor_names_every_stored_representation(kv):
    fp8, fp4 = kv.describe(TEXT, plan()), kv.describe(TEXT, plan(528, 288, 68))
    assert len(fp8["rows"]) == len(fp4["rows"]) == 48 and fp8 != fp4 and fp8["window"] == 128
    row = next(r for r in fp8["rows"] if r["layer"].endswith("layers.8.self_attn.attn"))
    assert (row["group"], row["state"], row["row_bytes"], row["page_bytes"], row["tokens_per_row"]) == (0, "compressed", 584, 74752, "2")
    assert row["record"] == "E4M3[448], BF16[64] RoPE tail, UE8M0 scale per 64, pad[1]"
    assert {r["record"] for r in fp4["rows"]} == {"E4M3[512], UE8M0 scale per 32", "E2M1[512], E4M3 scale per 16", "E2M1[128], UE8M0 scale per 32"}


@pytest.mark.parametrize("change, match", (
    ({"window": 576}, "unknown window record of 576 B"), ({"index": 68, "compressed": 132}, "unknown compressed record of 132 B"),
    ({"sources": (2, 8, 14)}, r"Missing \[\('compressed', 20, 1\), \('index', 20, 1\)\]"),
    ({"index_sources": (2, 8, 14)}, r"Missing \[\('index', 20, 1\)\]"),
    ({"sources": (2, 8, 14, 20, 24)}, r"unexpected \[\('compressed', 24, 1\)"),
    ({"ratios": [1] * 43}, r"Missing \[\('compressed', 2, 2\)"),
    ({"windows": range(39)}, r"Missing \[\('window', 39, 1\)\]"), ({"windows": ()}, "no-swa-bounded-replay"),
    ({"block": 255}, "ends inside a compressed row")))
def test_incomplete_or_unknown_state_is_refused(kv, change, match):
    with pytest.raises(ValueError, match=match):
        kv.describe(TEXT, plan(**change))
    replay = kv.describe(TEXT, plan(windows=()), allow_window_replay=True)
    assert len(replay["rows"]) == 8
    with pytest.raises(ValueError, match="Missing"):
        kv.describe(TEXT, plan(windows=range(3)), allow_window_replay=True)  # Some windows are not a choice.


def test_other_models_keep_their_own_state(kv):
    rows = NS(enable_kv_transfer=True, prefix_cacheable=True, kv_cache_specs={"model.layers.0.attn": cache(64, 1, 16)})
    private = NS(enable_kv_transfer=True, prefix_cacheable=False, kv_cache_specs={"draft": cache(64, 1, 16)})
    got = kv.describe({}, NS(global_kv_cache_groups=(), kv_cache_groups=(private, rows), pipeline_stages=()))
    assert [(r["group"], r["layer"]) for r in got["rows"]] == [(1, "model.layers.0.attn")] and "record" not in got["rows"][0]
    assert got["window"] is None


def engine(verified=("a.safetensors",), **extra):
    text = json.dumps({"text_config": TEXT}).encode()
    release = NS(pin="p" * 64, verified=set(verified), read=lambda name: {"config.json": text}[name])
    return NS(quant_config=NS(release=release, checkpoint=NS(key_files={"w": "a.safetensors"})),
              kv_transfer_config=NS(kv_load_failure_policy="recompute", kv_connector_extra_config=extra))


def test_the_connector_takes_model_and_config_from_the_verified_release(kv, monkeypatch):
    made = kv.PqxKVConnector(engine(), "worker", plan())
    assert made.extra["descriptor"] == {"release": "p" * 64} | kv.describe(TEXT, plan())
    for change, match in ((lambda e: setattr(e, "quant_config", None), "serve a PQX release"),
                          (lambda e: setattr(e.quant_config, "release", None), "serve a PQX release"),
                          (lambda e: e.quant_config.release.verified.clear(), "serve a PQX release"),
                          (lambda e: setattr(e.kv_transfer_config, "kv_load_failure_policy", "fail"), "recompute")):
        bad = engine()
        change(bad)
        with pytest.raises(ValueError, match=match):
            kv.PqxKVConnector(bad, "worker", plan())
    with monkeypatch.context() as patch:
        patch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        with pytest.raises(ValueError, match="unset VLLM_ENABLE_V1_MULTIPROCESSING"):
            kv.PqxKVConnector(engine(), "worker", plan())
        patch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
        kv.PqxKVConnector(engine(), "worker", plan())
    for value in ("false", "true", 0, 1, None):
        with pytest.raises(ValueError, match="must be true or false"):
            kv.PqxKVConnector(engine(allow_window_replay=value), "worker", plan(windows=()))
    kv.PqxKVConnector(engine(allow_window_replay=True), "worker", plan(windows=()))
    with pytest.raises(ValueError, match="no-swa-bounded-replay"):
        kv.PqxKVConnector(engine(allow_window_replay=False), "worker", plan(windows=()))


def config(kv, store, kv_config, rank=0, pp=1, hosts=1, **extra):
    """What vLLM gives the spec: this process's own layers, and the descriptor of its connector."""
    groups = tuple(Group(i, *((256, tuple(g.kv_cache_specs)) if i == 0 else (64, tuple(g.kv_cache_specs), 2)))
                   for i, g in enumerate(kv_config.kv_cache_groups))
    descriptor = {"release": "p" * 64} | kv.describe(TEXT, kv_config)
    return Config(NS(name="/m", dtype="bfloat16"), groups, {"root_dir": str(store), "descriptor": descriptor} | extra,
                  parallel=NS(world_size=pp, local_world_size=pp // hosts, rank=rank, pp_size=pp))


@pytest.fixture
def store(tmp_path):
    (tmp_path / "store").mkdir()
    return tmp_path / "store"


def test_every_input_of_the_stored_bytes_names_the_store(kv, store):
    base = config(kv, store, plan())

    def space(c):
        spec = kv.PqxKVStoreSpec(c)
        root = spec.config.extra_config["root_dir"]
        assert spec.file_mapper.get_file_name("k").startswith(root + "/")
        return root

    def described(**changes):
        return replace(base, extra_config=base.extra_config | {"descriptor": base.extra_config["descriptor"] | changes})

    first = space(base)
    assert first == space(base) and os.path.dirname(first) == str(store)
    others = [described(release="q" * 64), described(rows=kv.describe(TEXT, plan(528, 288, 68))["rows"]), described(stages=[["x"]]),
              replace(base, model=NS(name="/m", dtype="float16")), replace(base, worker_kv_bytes_per_block=101),
              replace(base, kv_cache_layout="other"), replace(base, cache=NS(tokens_per_hash=128)),
              replace(base, groups=(replace(base.groups[0], tokens_per_block=512), *base.groups[1:]))]
    assert len({first, *map(space, others)}) == len(others) + 1
    layout = open(os.path.join(first, "layout.json")).read()
    assert hashlib.sha256(layout.encode()).hexdigest() == os.path.basename(first)
    assert sorted(os.listdir(first)) == ["layout.json"]
    assert kv.PqxKVStoreSpec.get_extra_config_keys({}) >= {"require_tier", "root_dir", "descriptor"}


def test_runtime_upgrades_select_new_kv_files(kv, store, monkeypatch):
    import vllm_pqx

    base, roots = config(kv, store, plan()), set()
    for engine_version, plugin, extension in (
        ("0.21.0", "0.3.1", None), ("0.21.0", "0.3.1", "0.4.1"), ("0.21.0", "0.3.1", "0.4.2"),
        ("0.22.0", "0.3.1", "0.4.2"), ("0.22.0", "0.3.2", "0.4.2"),
    ):
        monkeypatch.setattr(sys.modules["vllm"], "__version__", engine_version, raising=False)
        monkeypatch.setattr(vllm_pqx, "__version__", plugin)
        monkeypatch.setitem(sys.modules, "pqx_ext", NS(__version__=extension) if extension else None)
        root = Path(kv.PqxKVStoreSpec(base).config.extra_config["root_dir"])
        layout = (root / "layout.json").read_bytes()
        assert json.loads(layout)[0]["runtime"] == {"vllm": engine_version, "vllm_pqx": plugin, "pqx_ext": extension}
        assert hashlib.sha256(layout).hexdigest() == root.name
        roots.add(root)
    assert len(roots) == 5 and roots == set(store.iterdir())


@pytest.mark.parametrize("kind, hosts, metadata", (
    ("nvme", 1, None), ("nvme", 1, "0.4.1"), ("nvme", 2, "0.4.1+local"), ("rdma", 2, "0.4.0")))
def test_a_cold_scheduler_finds_what_two_pipeline_stages_stored(kv, store, monkeypatch, tmp_path, kind, hosts, metadata):
    """The scheduler plans 40 layers and each rank holds 20. After a restart, only the file names connect them."""
    storage = tiering.storage_of(str(store))
    monkeypatch.setattr(kv, "storage_of", lambda p: replace(storage, kind=kind))
    monkeypatch.setattr(sys.modules["vllm"], "__version__", "0.21.0", raising=False)
    (tmp_path / "pqx_ext.py").write_text('__version__ = "0.4.1"\n')
    if metadata:
        info = tmp_path / f"pqx_ext-{metadata}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: pqx-ext\nVersion: {metadata}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "pqx_ext", NS(__version__="0.4.1"))
    ranks = []
    for s in (0, 1):
        stage = plan(stage=s)
        extra = kv.PqxKVConnector(engine(), "worker", stage).extra
        ranks.append(kv.PqxKVStoreSpec(config(kv, store, stage, rank=s, pp=2, hosts=hosts, **extra)))
    assert ranks[0].config.groups != ranks[1].config.groups  # Each rank still works with its own layers.
    for spec in ranks:
        path = spec.file_mapper.get_file_name("block")
        os.makedirs(os.path.dirname(path))
        open(path, "w").close()
    scheduler = plan(stage=0)
    scheduler.kv_cache_groups = scheduler.global_kv_cache_groups
    monkeypatch.delitem(sys.modules, "pqx_ext")
    cold = kv.PqxKVStoreSpec(config(kv, store, scheduler, pp=2, hosts=hosts))
    assert cold.config.extra_config["descriptor"]["runtime"]["pqx_ext"] == "0.4.1"
    assert all(rank.config.extra_config["root_dir"] == cold.config.extra_config["root_dir"] for rank in ranks)
    wanted = cold.file_mapper.get_all_rank_file_names("block")
    apart = kind == "nvme" and hosts == 2  # The scheduler cannot see the other host's drive.
    assert len(wanted) == (1 if apart else 2) and all(map(os.path.exists, wanted))
    assert len(os.listdir(store)) == 1


def test_a_rank_that_disagrees_with_the_plan_is_refused(kv):
    mixed = plan(stage=1)
    mixed.kv_cache_groups = plan(compressed=528, stage=1).kv_cache_groups
    with pytest.raises(ValueError, match="not one pipeline stage"):
        kv.describe(TEXT, mixed)
    partial = plan(stage=1)
    partial.kv_cache_groups = partial.kv_cache_groups[1:]
    with pytest.raises(ValueError, match="not one pipeline stage"):
        kv.describe(TEXT, partial)


def test_spec_refusals(kv, store, monkeypatch):
    good = config(kv, store, plan())
    monkeypatch.chdir(store)
    for change, match in (({"root_dir": None}, "root_dir None"), ({"root_dir": ""}, "root_dir ''"), ({"root_dir": "."}, "root_dir '.'"),
                          ({"root_dir": str(store / "absent")}, "existing directory"), ({"descriptor": None}, "PqxKVConnector"),
                          ({"require_tier": "rdma"}, "require_tier=rdma, but")):
        with pytest.raises(ValueError, match=match):
            kv.PqxKVStoreSpec(replace(good, extra_config=good.extra_config | change))
    short = tuple(replace(g, sliding_window_size_in_chunks=1) if g.group_id else g for g in good.groups)
    with pytest.raises(ValueError, match="group 1 keeps 64 of 128 window tokens"):
        kv.PqxKVStoreSpec(replace(good, groups=short))
    storage = tiering.storage_of(str(store))
    monkeypatch.setattr(kv, "storage_of", lambda p: replace(storage, read_only=True))
    with pytest.raises(ValueError, match="mounted read-only"):
        kv.PqxKVStoreSpec(good)
    assert os.listdir(store) == []


def test_a_named_tier_is_proved_on_a_file_of_the_store(kv, tmp_path, monkeypatch):
    pages, seen = random_pages(1, PAGE), []
    with pytest.raises(ValueError, match="tier rdma is required, but the file is served by"):
        worker(kv, tmp_path, pages, require_tier="rdma")
    monkeypatch.setattr(kv, "require_tier", lambda fd, tier, label: seen.append((os.fstat(fd).st_size, tier)) or {"transport_bytes": 1})
    monkeypatch.setattr(kv, "_direct_io", lambda fd, path, kind: (os.O_DIRECT, 4))
    w = worker(kv, tmp_path, pages, direct=True, require_tier="rdma")
    assert seen == [(4 << 20, "rdma")] and w.transport == {"transport_bytes": 1} and (w.direct, w.memory_align) == (os.O_DIRECT, 4)
    monkeypatch.setattr(kv, "_direct_io", lambda fd, path, kind: (0, 1))
    with pytest.raises(ValueError, match="no direct I/O"):
        worker(kv, tmp_path, pages, require_tier="nvme")
    assert worker(kv, tmp_path, pages, direct=True).direct == 0 and os.listdir(tmp_path) == []


def test_direct_io_rules_come_from_the_kernel(kv, tmp_path, monkeypatch):
    path, real = tmp_path / "f", os.open
    path.write_bytes(bytes(PAGE))
    reported, refuse = [0, 0, 0], [False]

    def statx(fd, mask):
        raw = bytearray(256)
        raw[0:4] = reported[0].to_bytes(4, "little")
        raw[152:160] = reported[1].to_bytes(4, "little") + reported[2].to_bytes(4, "little")
        return bytes(raw)

    def opened(name, flags, *mode):
        if flags & os.O_DIRECT and refuse[0]:
            raise OSError(errno.EINVAL, "no direct I/O")
        return real(name, flags & ~os.O_DIRECT, *mode)

    monkeypatch.setattr(kv, "statx", statx)
    monkeypatch.setattr(os, "open", opened)
    for report, kind, want in (([0x2000, 4, 512], "nvme", (os.O_DIRECT, 4)), ([0x2000, 512, 4096], "nvme", (os.O_DIRECT, 512)),
                               ([0x2000, 0, 0], "nvme", (0, 1)), ([0x2000, 4, 65536], "disk", (0, 1)),
                               ([0, 0, 0], "nvme", (os.O_DIRECT, 512)), ([0, 0, 0], "rdma", (os.O_DIRECT, 1))):
        reported[:] = report
        assert kv._direct_io(0, path, kind) == want
    refuse[0] = True
    reported[:] = [0x2000, 4, 512]
    assert kv._direct_io(0, path, "nvme") == (0, 1)


def test_pages_of_different_sizes_do_not_overlap(kv, tmp_path):
    """The offsets here are the ones that vLLM computes for one group with separate pages of several sizes. The sizes are
    the GB10 pages of a 256-token block: 584 B and 132 B rows, padded to 576 B."""
    sizes = [74880, 74880, 74880, 149760, 17280, 17280, 17280, 34560]
    memory = random_pages(2, sum(sizes), seed=3)
    want = memory[0].clone()

    def pages(row, order=range(len(sizes))):
        starts = [sum(sizes[:i]) for i in range(len(sizes))]
        return [NS(device_ptr=memory[row].data_ptr() + starts[i], size_bytes=sizes[i], file_offset=i * sizes[i]) for i in order]

    w, path = worker(kv, tmp_path, memory), f"{tmp_path}/v41.bin"
    w.write_block(path, pages(0))
    parts = [bytes(x.numpy()) for x in want.split(sizes)]
    assert open(path, "rb").read() == file_bytes(tmp_path, path, *parts)
    w.read_block(path, pages(1))
    assert torch.equal(memory[1], want) and torch.equal(memory[0], want)
    with pytest.raises(OSError, match="digest mismatch"):  # The same total size with other page borders.
        w.read_block(path, pages(1, order=[1, 0, 2, 3, 4, 5, 7, 6]))


@pytest.mark.parametrize("align", (4, 512))
def test_only_the_rest_of_a_page_is_copied(kv, tmp_path, monkeypatch, align):
    """What a drive with direct I/O requires of every buffer, for the packed slot of a block whose stride is 576 B * n."""
    slot, calls = 576 * 797, []
    pages = random_pages(4, slot)
    w, real = worker(kv, tmp_path, pages), (os.pwritev, os.preadv)
    w.memory_align = align
    lo, hi = pages.data_ptr(), pages.data_ptr() + pages.numel()

    def checked(call):
        def move(fd, views, offset):
            assert offset % PAGE == 0 and all(len(v) % PAGE == 0 for v in views)
            addresses = [torch.frombuffer(v, dtype=torch.uint8).data_ptr() for v in views]
            assert all(a % align == 0 for a in addresses)
            calls.append(sum(len(v) for v, a in zip(views, addresses) if lo <= a < hi))
            return call(fd, views, offset)
        return move

    monkeypatch.setattr(os, "pwritev", checked(real[0]))
    monkeypatch.setattr(os, "preadv", checked(real[1]))
    want = pages.clone()
    for source, target in ((0, 2), (1, 3)):
        path = f"{tmp_path}/{source}.bin"
        w.write_block(path, ops(pages, source))
        w.read_block(path, ops(pages, target))
        assert torch.equal(pages[target], want[source])
    whole = slot // PAGE * PAGE
    assert calls == [whole if pages[i].data_ptr() % align == 0 else 0 for i in (0, 2, 1, 3)]
    assert calls[0] == whole and slot - whole < PAGE


def test_the_block_path_makes_three_system_calls(kv, tmp_path, monkeypatch):
    """Each call gives up the interpreter lock, and the engine thread can hold it for long."""
    pages = random_pages(2, PAGE)
    w, path, calls = worker(kv, tmp_path, pages), f"{tmp_path}/x.bin", []
    w.write_block(path, ops(pages, 0))
    w.direct = 0
    flags = []
    for name in ("open", "close", "preadv", "fstat", "stat", "posix_fadvise", "fsync", "fdatasync"):
        monkeypatch.setattr(os, name, lambda *a, _n=name, _f=getattr(os, name): calls.append(_n) or _f(*a))
    monkeypatch.setattr(mmap, "mmap", lambda *a: pytest.fail("a new mapping for each block"))
    w.read_block(path, ops(pages, 1))
    assert calls == ["open", "preadv", "posix_fadvise", "close"]  # Without direct I/O, the page cache is dropped.
    calls.clear()
    w.direct, real = os.O_DIRECT, os.open
    monkeypatch.setattr(os, "open", lambda p, f, *m: flags.append(f) or real(p, f & ~os.O_DIRECT, *m))
    w.read_block(path, ops(pages, 1))
    assert calls == ["open", "preadv", "close"] and flags[0] & os.O_DIRECT


def test_a_failed_file_ends_the_job_only_after_its_other_files(kv, tmp_path, monkeypatch):
    """vLLM's wait raises at the first bad file while the others still write to KV pages."""
    w, gate, landed = worker(kv, tmp_path, random_pages(1, PAGE)), threading.Event(), []

    def bad():
        raise OSError("digest mismatch")

    w.submit(3, [(bad,), (lambda: (gate.wait(30), landed.append(1)),)])
    result, waited, real = [], threading.Event(), kv.futures_wait
    monkeypatch.setattr(kv, "futures_wait", lambda *a, **k: waited.set() or real(*a, **k))

    def wait():
        try:
            w.wait({3})
        except OSError as exc:
            result.append((str(exc), list(landed)))

    thread = threading.Thread(target=wait)
    thread.start()
    assert waited.wait(30) and not result
    gate.set()
    thread.join(30)
    assert result == [("digest mismatch", [1])]
    assert w.get_finished() == {3: False} and w.get_finished() == {}  # One failed result.
    w.submit(4, [(bad,)])
    w.shutdown()  # Does not raise the error of job 4.
    assert w.stopped and not w._transfers


def test_a_late_transfer_fails_the_wait_and_holds_the_stop(kv, tmp_path, monkeypatch):
    monkeypatch.setattr(kv, "DRAIN_SECONDS", 0.05)
    w, gate, landed, began = worker(kv, tmp_path, random_pages(1, PAGE), io_threads=1), threading.Event(), [], threading.Event()
    transfer = lambda n: (began.set(), gate.wait(5), landed.append(n))
    w.submit(1, [(transfer, 1), (transfer, 2)])
    assert began.wait(30)
    with pytest.raises(RuntimeError, match="2 transfers did not end"):
        w.wait({1})
    monkeypatch.setattr(kv.logger, "error", lambda text, late, seconds: gate.set() if late == 1 else pytest.fail(text))
    w.shutdown()  # It reports the transfer that it waits for, and returns only after that one. The queued one was cancelled.
    assert gate.is_set() and landed == [1] and w.stopped and not w._transfers


def test_a_failed_submit_ends_the_files_in_flight(kv, tmp_path, monkeypatch, one_pool_thread):
    """vLLM registers a job only after its last submit, so nobody else can find the first file."""
    pages, paths = random_pages(4, PAGE), [f"{tmp_path}/{i}.bin" for i in range(2)]
    w, held, waited, result = worker(kv, tmp_path, pages, io_threads=4), threading.Event(), threading.Event(), []
    for i, path in enumerate(paths):
        w.write_block(path, ops(pages, i))
    untouched, load, real = pages[3].clone(), w._load_block, kv.futures_wait
    w._load_block = lambda path, block: (held.wait(30), load(path, block))
    monkeypatch.setattr(kv, "futures_wait", lambda *a, **k: waited.set() or real(*a, **k))

    def job():
        try:
            w.submit_io([(path, ops(pages, 2 + i)) for i, path in enumerate(paths)], False, NS(synchronize=lambda: None))
        except RuntimeError as exc:
            result.append((str(exc), torch.equal(pages[2], pages[0])))

    thread = threading.Thread(target=job)
    thread.start()
    assert waited.wait(30) and not result
    held.set()
    thread.join(30)
    assert result == [("can't start new thread", True)]
    w.shutdown()
    assert torch.equal(pages[3], untouched) and w.stopped  # The queued file never reached its page.


def test_a_job_moves_every_file(kv, tmp_path):
    pages, order = random_pages(4, PAGE), []
    w, ready = worker(kv, tmp_path, pages), NS(synchronize=lambda: order.append(1))
    for store, rows in ((True, (0, 1)), (False, (2, 3))):
        for done in w.submit_io([(f"{tmp_path}/{i}.bin", ops(pages, row)) for i, row in enumerate(rows)], store, ready):
            done.result(30)
    assert torch.equal(pages[2:], pages[:2]) and len(order) == 4
    w.shutdown()


def test_nixl_uses_the_port_that_reaches_the_peer(monkeypatch):
    class Nixl:
        def __init__(self, vllm_config, role, kv_cache_config):
            self.seen = {k: os.environ.get(k) for k in ("UCX_NET_DEVICES", "VLLM_NIXL_SIDE_CHANNEL_HOST")}

    name = "vllm.distributed.kv_transfer.kv_connector.v1.nixl"
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), ModuleType(".".join(parts[:i])))
    sys.modules[name].NixlConnector = Nixl
    from vllm_pqx import nixl_fabric

    here, link = socket.gethostbyname("localhost"), {"rdma_device": "roce1", "port": 2, "gbps": 200.0}
    monkeypatch.setattr(nixl_fabric, "fabric_to", lambda peer: link | {"local": here, "netdev": "eth9"})
    for key in ("UCX_NET_DEVICES", "VLLM_NIXL_SIDE_CHANNEL_HOST"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    made = lambda **extra: nixl_fabric.PqxNixlConnector(NS(kv_transfer_config=NS(kv_connector_extra_config=extra)), "worker", None)
    assert made(peer="spark2").seen == {"UCX_NET_DEVICES": "roce1:2", "VLLM_NIXL_SIDE_CHANNEL_HOST": here}
    with pytest.raises(ValueError, match="address of its peer"):
        made()
    monkeypatch.setenv("UCX_NET_DEVICES", "roce0:1")
    with pytest.raises(ValueError, match="UCX_NET_DEVICES=roce0:1, but roce1:2 reaches spark2"):
        made(peer="spark2")
    link["rdma_device"] = None
    with pytest.raises(ValueError, match="no RDMA device reaches spark2"):
        made(peer="spark2")
    sys.modules.pop("vllm_pqx.nixl_fabric")
