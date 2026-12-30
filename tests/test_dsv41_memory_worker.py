import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch
from vllm_pqx import ops


@pytest.fixture
def probe(runtime):
    class Comm:
        def __init__(self, unique_name):
            self._init_comm()

        def _init_comm(self):
            pass

    class Worker:
        rank = 0

        def init_device(self):
            Comm("tp:0")
            Comm("ep:0")

        def load_model(self):
            pass

        def get_model(self):
            return torch.nn.Module()

        def compile_or_warm_up_model(self):
            self.vllm_config.quant_config._urtq_pool.workspace(torch.ones(1), 32)
            return 42

        def shutdown(self):
            pass

        _init_workspace_and_model_runner = determine_available_memory = initialize_from_config = shutdown
        initialize_kv_cache = capture_model = create_model = shutdown

    base = "vllm.distributed.device_communicators."
    runtime.module(base + "pynccl", PyNcclCommunicator=Comm)
    runtime.module(base + "cuda_communicator", CudaCommunicator=Comm)
    runtime.module("vllm.model_executor.model_loader.base_loader", BaseModelLoader=Worker)
    runtime.module("vllm.v1.worker.gpu.model_runner", GPUModelRunner=Worker)
    runtime.module("vllm.v1.worker.gpu_worker", Worker=Worker, init_worker_distributed_environment=Worker.shutdown)
    return SimpleNamespace(**runpy.run_path(str(Path(__file__).parents[1] / "tools/dsv41_memory_worker.py")))


def test_sharing_and_engram_planes(probe):
    model = torch.nn.Module()
    model.a = model.b = torch.nn.Module()
    model.a.register_buffer("cos_sin_cache", torch.zeros(16, 4))
    model.c = torch.nn.Module()
    model.c.register_buffer("cos_sin_cache", torch.zeros(16, 4))
    model.layer = torch.nn.Module()
    model.layer.engram = torch.nn.Module()
    layer = model.layer.engram.wkv = torch.nn.Module()
    layer.register_buffer("weight", torch.zeros(32, 64, dtype=torch.uint8))
    layer.register_buffer("scale", torch.zeros(1, 2, dtype=torch.uint8))
    storage = probe.model_storage(model)
    assert [(r["bytes"], r["users"]) for r in storage["rope"]] == [(256, ["a", "b"]), (256, ["c"])]
    assert [p["bytes"] for p in storage["wkv"]["layer.engram.wkv"]] == [2048, 2]


def test_live_eager_storage_excludes_dead_leases_and_graphs(probe, monkeypatch):
    scratch = probe.Scratch()
    state = SimpleNamespace(stream=1, capture=False)
    monkeypatch.setattr(ops, "stream_id", lambda device: state.stream)
    monkeypatch.setattr(ops, "_capturing", lambda tensor: state.capture)
    owner = torch.empty(128, dtype=torch.uint8)
    scratch.record(owner)
    scratch.record(owner)
    state.stream = 2
    scratch.record(torch.empty(32, dtype=torch.uint8))
    state.stream = 3
    scratch.record(torch.empty(16, dtype=torch.uint8))
    state.capture = True
    scratch.record(torch.empty(256, dtype=torch.uint8))
    assert scratch.report() == dict(eager_max={"cpu/1": 128, "cpu/2": 32, "cpu/3": 16},
                                    capture_max={"cpu/3": 256}, peak_live_eager_streams=2,
                                    peak_live_eager_bytes=160)


def test_process_bytes(probe, tmp_path):
    pid = tmp_path / "123"
    pid.mkdir()
    (pid / "comm").write_text("Worker\n")
    (pid / "status").write_text("Name:\tWorker\nRssShmem:\t16 kB\n")
    (pid / "smaps_rollup").write_text("Pss:\t12 kB\n")
    assert dict(probe.processes(tmp_path)) == {"123": dict(name="Worker", RssShmem=16384, Pss=12288)}


if hasattr(sys, "monitoring"):
    def test_probe_records_each_group_and_stops_after_warmup(probe, tmp_path, monkeypatch):
        monkeypatch.setenv("DSV41_MEMORY_DIR", str(tmp_path))
        monkeypatch.setitem(probe.MemoryWorker.init_device.__globals__, "processes", lambda: ())
        pool = ops.Urtq1WorkspacePool()
        pool.reserve(torch.device("cpu"), 64)
        worker = probe.MemoryWorker()
        worker.vllm_config = SimpleNamespace(quant_config=SimpleNamespace(_urtq_pool=pool))
        worker.init_device()
        try:
            worker.load_model()
            assert worker.compile_or_warm_up_model() == 42
            worker.load_model()
        finally:
            worker.shutdown()
        rows = [json.loads(line) for line in next(tmp_path.glob("startup-0-*.jsonl")).read_text().splitlines()]
        assert [r["group"] for r in rows if "group" in r] == ["tp:0", "tp:0", "ep:0", "ep:0"]
        assert sum(r["phase"].endswith("load_model") for r in rows) == 2
        assert rows[-1]["edge"] == "end" and rows[-1]["retained"] == 64
        assert rows[-1]["scratch"]["peak_live_eager_bytes"] == 64
        assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
