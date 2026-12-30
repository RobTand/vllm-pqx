"""Opt-in DSV4.1 memory experiments for vLLM fc6955592."""

import inspect
import json
import os
from pathlib import Path
import sys
import time
import weakref

import torch
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker, init_worker_distributed_environment
from vllm_pqx import ops


def memory(path, fields):
    pairs = (line.split() for line in path.read_text().splitlines())
    return {p[0][:-1]: int(p[1]) * 1024 for p in pairs if p and p[0][:-1] in fields}


def processes(root=Path("/proc")):
    for pid in root.glob("[0-9]*"):
        try:
            if pid.stat().st_uid != os.getuid():
                continue
            status = memory(pid / "status", {"RssAnon", "RssFile", "RssShmem"})
            if status:
                yield pid.name, dict(name=(pid / "comm").read_text().strip(), **status,
                                     **memory(pid / "smaps_rollup", {"Pss", "Pss_Anon", "Pss_File", "Pss_Shmem"}))
        except (ProcessLookupError, FileNotFoundError):
            continue
        except PermissionError:
            yield pid.name, {"unreadable": True}


def model_storage(model):
    rope = {}
    projections = {}
    for name, mod in model.named_modules(remove_duplicate=False):
        if (table := getattr(mod, "cos_sin_cache", None)) is not None:
            storage = table.untyped_storage()
            key = str(table.device), storage.data_ptr()
            rope.setdefault(key, dict(device=key[0], shape=list(table.shape), dtype=str(table.dtype),
                                      bytes=storage.nbytes(), users=[]))["users"].append(name)
        if name.endswith(".engram.wkv"):
            projections[name] = [dict(bytes=t.untyped_storage().nbytes(), device=str(t.device),
                                      shape=list(t.shape), dtype=str(t.dtype)) for t in ops.resident_tensors(mod)]
    return dict(rope=list(rope.values()), wkv=projections)


class Scratch:
    """Count live eager tensor owners. The CUDA allocator and graph pools have separate lifetimes."""

    def __init__(self):
        self.eager, self.capture, self.live = {}, {}, {}
        self.peak_streams = self.peak_bytes = 0

    def record(self, tensor):
        size = tensor.untyped_storage().nbytes()
        if not size:
            return
        stream = f"{tensor.device}/{ops.stream_id(tensor.device)}"
        capturing = ops._capturing(tensor)
        peaks = self.capture if capturing else self.eager
        peaks[stream] = max(size, peaks.get(stream, 0))
        if not capturing:
            if stream not in self.live:
                self.live[stream] = weakref.WeakValueDictionary()
            self.live[stream][id(tensor)] = tensor
            self.peak_streams = max(self.peak_streams, sum(map(bool, self.live.values())))
            live = sum(t.untyped_storage().nbytes() for group in self.live.values() for t in group.values())
            self.peak_bytes = max(self.peak_bytes, live)

    def report(self):
        return dict(eager_max=self.eager, capture_max=self.capture,
                    peak_live_eager_streams=self.peak_streams, peak_live_eager_bytes=self.peak_bytes)


class MemoryWorker(Worker):
    def init_device(self):
        # Python 3.12+ local events observe both revisions without changing their call paths.
        mon = sys.monitoring
        tool = mon.PROFILER_ID
        scratch = Scratch()
        pool = self.vllm_config.quant_config._urtq_pool
        path = Path(os.environ["DSV41_MEMORY_DIR"]) / f"startup-{self.rank}-{os.getpid()}.jsonl"
        phases = (Worker.init_device, init_worker_distributed_environment, CudaCommunicator.__init__,
                  PyNcclCommunicator._init_comm, Worker._init_workspace_and_model_runner,
                  Worker.load_model, BaseModelLoader.create_model, Worker.determine_available_memory,
                  Worker.initialize_from_config, GPUModelRunner.initialize_kv_cache,
                  Worker.compile_or_warm_up_model, GPUModelRunner.capture_model)
        codes = {inspect.unwrap(fn).__code__: fn.__qualname__ for fn in phases}
        workspace = ops.Urtq1WorkspacePool.workspace.__code__

        def event(code, offset, *result):
            if code is workspace:
                scratch.record(*result)
                return
            row = dict(time=time.time(), pid=os.getpid(), rank=self.rank, phase=codes[code],
                       edge="end" if result else "start", scratch=scratch.report(), retained=pool.workspace_bytes(),
                       host=memory(Path("/proc/meminfo"), {"MemAvailable", "MemFree", "Cached", "SwapFree"}),
                       processes=dict(processes()))
            if code is CudaCommunicator.__init__.__code__:
                row["group"] = sys._getframe(1).f_locals["unique_name"]
            if torch.cuda.is_initialized():
                row["cuda"] = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                                   max_allocated=torch.cuda.max_memory_allocated(), max_reserved=torch.cuda.max_memory_reserved(),
                                   free=torch.cuda.mem_get_info()[0])
            if result and code is inspect.unwrap(Worker.load_model).__code__:
                row.update(model_storage(self.get_model()))
                row["reserved_by_device"] = {str(k): v for k, v in pool.bytes_by_device.items()}
            with path.open("a") as log:
                print(json.dumps(row), file=log)

        def stop():
            for code in (*codes, workspace):
                mon.set_local_events(tool, code, 0)
            for kind in (mon.events.PY_START, mon.events.PY_RETURN):
                mon.register_callback(tool, kind, None)
            mon.free_tool_id(tool)

        mon.use_tool_id(tool, "pqx-startup")
        self._stop_probe = stop
        try:
            mon.register_callback(tool, mon.events.PY_START, event)
            mon.register_callback(tool, mon.events.PY_RETURN, event)
            for code in codes:
                mon.set_local_events(tool, code, mon.events.PY_START | mon.events.PY_RETURN)
            mon.set_local_events(tool, workspace, mon.events.PY_RETURN)
            return super().init_device()
        except BaseException:
            self._finish_probe()
            raise

    def _finish_probe(self):
        if stop := vars(self).pop("_stop_probe", None):
            stop()

    def load_model(self, **kwargs):
        try:
            return super().load_model(**kwargs)
        except BaseException:
            self._finish_probe()
            raise

    def compile_or_warm_up_model(self):
        try:
            return super().compile_or_warm_up_model()
        finally:
            self._finish_probe()

    def shutdown(self):
        self._finish_probe()
        super().shutdown()


class SingleSequenceWorker(Worker):
    """Size the indexer profile for one request. Real gathers use each chunk's actual compressed length."""

    def load_model(self, **kwargs):
        from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer

        cfg = self.vllm_config
        if (cfg.scheduler_config.max_num_seqs != 1 or cfg.speculative_config is not None
                or cfg.parallel_config.prefill_context_parallel_size != 1
                or cfg.parallel_config.decode_context_parallel_size != 1
                or cfg.parallel_config.pipeline_parallel_size != 1
                or "DeepseekV41ForCausalLM" not in cfg.model_config.architectures):
            raise ValueError("Expected one DSV4.1 sequence without speculation or context or pipeline parallelism")
        super().load_model(**kwargs)
        indexers = [op for op in self.get_model().modules() if type(op) is SparseAttnIndexer]
        if (not indexers or len(indexers) != len(cfg.model_config.hf_text_config.index_source_layer_ids)
                or any(op.use_fp4_cache or not 0 < op.max_model_len <= op.max_total_seq_len for op in indexers)):
            raise ValueError("Expected one FP8 sparse indexer per index source layer")
        for op in indexers:
            # vLLM already divided max_model_len by this layer's compression ratio.
            op.max_total_seq_len = op.max_model_len


class SingleSequenceMemoryWorker(MemoryWorker, SingleSequenceWorker):
    """Record startup memory for the bounded indexer experiment."""
