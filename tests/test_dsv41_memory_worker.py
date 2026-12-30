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
            if hasattr(self, "load_error"):
                raise self.load_error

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


def test_indexer_profile_covers_each_compressed_context(probe, runtime):
    class Indexer(torch.nn.Module):
        def __init__(self, length, capacity):
            super().__init__()
            self.use_fp4_cache = False
            self.max_model_len = length
            self.max_total_seq_len = capacity

    runtime.module("vllm.model_executor.layers.sparse_attn_indexer", SparseAttnIndexer=Indexer)
    worker = probe.SingleSequenceMemoryWorker()
    worker.vllm_config = cfg = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"],
                                     hf_text_config=SimpleNamespace(index_source_layer_ids=[2, 20])),
        scheduler_config=SimpleNamespace(max_num_seqs=1), speculative_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1,
                                        pipeline_parallel_size=1))
    compressed, full = Indexer(524288, 8388608), Indexer(1048576, 16777216)
    model = torch.nn.ModuleList([compressed, full])
    worker.get_model = lambda: model
    for obj, name, bad in [(cfg.scheduler_config, "max_num_seqs", 2), (cfg, "speculative_config", object()),
                           (cfg.parallel_config, "prefill_context_parallel_size", 2),
                           (cfg.parallel_config, "decode_context_parallel_size", 2),
                           (cfg.parallel_config, "pipeline_parallel_size", 2),
                           (cfg.model_config, "architectures", ["Other"])]:
        old = getattr(obj, name)
        setattr(obj, name, bad)
        with pytest.raises(ValueError, match="one DSV4.1 sequence"):
            worker.load_model()
        setattr(obj, name, old)
    full.use_fp4_cache = True
    with pytest.raises(ValueError, match="FP8 sparse indexer"):
        worker.load_model()
    assert compressed.max_total_seq_len == 8388608 and full.max_total_seq_len == 16777216
    full.use_fp4_cache = False
    worker.load_model()
    assert [op.max_total_seq_len for op in model] == [524288, 1048576]
    assert [op.max_model_len for op in model] == [524288, 1048576]


if hasattr(sys, "monitoring"):
    @pytest.fixture
    def monitored(probe, tmp_path, monkeypatch, request):
        monkeypatch.setenv("DSV41_MEMORY_DIR", str(tmp_path))
        monkeypatch.setitem(probe.MemoryWorker.init_device.__globals__, "processes", lambda: ())
        pool = ops.Urtq1WorkspacePool()
        pool.reserve(torch.device("cpu"), 64)
        worker = getattr(probe, getattr(request, "param", "MemoryWorker"))()
        worker.vllm_config = SimpleNamespace(quant_config=SimpleNamespace(_urtq_pool=pool))
        worker.init_device()
        try:
            yield worker
        finally:
            worker.shutdown()

    @pytest.mark.parametrize("monitored", ["MemoryWorker", "SingleSequenceMemoryWorker"], indirect=True)
    def test_load_failure_releases_probe_before_shutdown(monitored, probe, runtime):
        mon = sys.monitoring
        tool = mon.PROFILER_ID
        assert mon.get_tool(tool) == "pqx-startup"
        if isinstance(monitored, probe.SingleSequenceWorker):
            runtime.module("vllm.model_executor.layers.sparse_attn_indexer", SparseAttnIndexer=torch.nn.Module)
            monitored.vllm_config.scheduler_config = SimpleNamespace(max_num_seqs=2)
            with pytest.raises(ValueError, match="one DSV4.1 sequence"):
                monitored.load_model()
        else:
            monitored.load_error = RuntimeError("load failed")
            with pytest.raises(RuntimeError, match="load failed"):
                monitored.load_model()
        assert mon.get_tool(tool) is None
        mon.use_tool_id(tool, "check-cleanup")
        try:
            assert mon.get_local_events(tool, probe.Worker.load_model.__code__) == 0
            assert mon.get_local_events(tool, ops.Urtq1WorkspacePool.workspace.__code__) == 0
            for kind in (mon.events.PY_START, mon.events.PY_RETURN):
                assert mon.register_callback(tool, kind, None) is None
        finally:
            mon.free_tool_id(tool)

    def test_probe_records_each_group_and_stops_after_warmup(monitored, tmp_path):
        monitored.load_model()
        assert monitored.compile_or_warm_up_model() == 42
        monitored.load_model()
        rows = [json.loads(line) for line in next(tmp_path.glob("startup-0-*.jsonl")).read_text().splitlines()]
        assert [r["group"] for r in rows if "group" in r] == ["tp:0", "tp:0", "ep:0", "ep:0"]
        assert sum(r["phase"].endswith("load_model") for r in rows) == 2
        assert rows[-1]["edge"] == "end" and rows[-1]["retained"] == 64
        assert rows[-1]["scratch"]["peak_live_eager_bytes"] == 64
        assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
