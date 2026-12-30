"""Arguments for one TP2 experiment. The fleet worker supplies the image, mounts, transport and release pin."""

from ipaddress import IPv4Address
import json
from socket import INADDR_LOOPBACK


CHANNELS = {"NCCL_MAX_CTAS": "4", "NCCL_MAX_P2P_NCHANNELS": "4"}
TRIMMED = {**CHANNELS, "NCCL_BUFFSIZE": "1048576"}
NO_MP = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
ARMS = {
    # The worker mounts the original plugin for baseline and the candidate for all other arms.
    "baseline": ({}, 2048),
    "workspace": ({}, 2048),
    "channels_only": (CHANNELS, 2048),
    "nccl_trimmed": (TRIMMED, 2048),
    "torch_nccl": ({**TRIMMED, "VLLM_DISABLE_PYNCCL": "1"}, 2048),
    "cumem_off": ({**TRIMMED, "NCCL_CUMEM_ENABLE": "0"}, 2048),
    "http_no_mp": ({**TRIMMED, **NO_MP}, 2048),
    "single_proc": ({**TRIMMED, **NO_MP}, 2048),
    "batched_512": (TRIMMED, 512),
    "batched_1024": (TRIMMED, 1024),
    "indexer": (TRIMMED, 2048),
    "indexer_128": ({**TRIMMED, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128"}, 2048),
}


def experiment(arm, phase, rank, master, port, *, diagnostic):
    if phase not in ("eager", "graph") or rank not in (0, 1):
        raise ValueError("Expected eager or graph and a TP rank of 0 or 1")
    changes, batch = ARMS[arm]
    env = dict(changes, NCCL_PROTO="^LL128", RANK=str(rank), FLUX_TASK_RANK=str(rank))
    model = dict(load_format="pqx", language_model_only=True, max_model_len=1048576, max_num_seqs=1,
                 max_num_batched_tokens=batch, kv_cache_memory_bytes=2229041152, gpu_memory_utilization=0.86,
                 enable_prefix_caching=False, enable_flashinfer_autotune=False, tensor_parallel_size=2)
    if phase == "eager":
        model.update(enforce_eager=True)
    else:
        model.update(compilation_config=dict(cudagraph_mode="PIECEWISE", use_breakable_cudagraph=True,
                                             cudagraph_capture_sizes=[1, 2, 4, 8]))
    bounded = arm in ("indexer", "indexer_128")
    if diagnostic or bounded:
        worker = ("SingleSequence" if bounded else "") + ("Memory" if diagnostic else "") + "Worker"
        model.update(worker_cls=f"dsv41_memory_worker.{worker}")
    if diagnostic:
        env.update(DSV41_MEMORY_DIR="/results", VLLM_DEBUG_WORKSPACE="1", NCCL_DEBUG="INFO",
                   NCCL_DEBUG_SUBSYS="INIT,ENV,GRAPH,NET,ALLOC,ALLOC_HOST")
    rendezvous = port + (1 if phase == "eager" else 2)
    if arm == "single_proc":
        env.update(MASTER_ADDR=master, MASTER_PORT=str(rendezvous), LOCAL_RANK="0", WORLD_SIZE="2")
        return env, dict(model, model="/release", distributed_executor_backend="external_launcher", seed=0)
    model.update(nnodes=2, node_rank=rank, master_addr=master, master_port=rendezvous,
                 distributed_executor_backend="mp")
    if rank:
        model.update(headless=True)
    else:
        model.update(served_model_name="dsv41", host=str(IPv4Address(INADDR_LOOPBACK)), port=port)
    argv = ["vllm", "serve", "/release"]
    for name, value in model.items():
        argv.append(("--no-" if value is False else "--") + name.replace("_", "-"))
        if not isinstance(value, bool):
            argv.append(json.dumps(value) if isinstance(value, dict) else str(value))
    return env, argv
