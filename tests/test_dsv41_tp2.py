from ipaddress import ip_address
import json
from pathlib import Path
import runpy

import pytest

experiment = runpy.run_path(str(Path(__file__).parents[1] / "tools/dsv41_tp2.py"))["experiment"]


def test_tp2_changes_only_the_requested_factor():
    def run(name):
        return experiment(name, "eager", 0, "master", 8000, diagnostic=False)

    base, argv = run("baseline")
    assert run("workspace") == (base, argv)
    assert base == dict(NCCL_PROTO="^LL128", RANK="0", FLUX_TASK_RANK="0")
    assert "--enable-expert-parallel" not in argv and "--enforce-eager" in argv
    assert ip_address(argv[argv.index("--host") + 1]).is_loopback
    assert argv[argv.index("--port") + 1] == "8000"
    assert argv[argv.index("--master-port") + 1] == "8001"
    assert argv[argv.index("--kv-cache-memory-bytes") + 1] == "2229041152"
    assert argv[argv.index("--nnodes") + 1] == "2"
    channels = dict(base, NCCL_MAX_CTAS="4", NCCL_MAX_P2P_NCHANNELS="4")
    assert run("channels_only") == (channels, argv)
    trimmed = dict(channels, NCCL_BUFFSIZE="1048576")
    assert run("nccl_trimmed") == (trimmed, argv)
    assert run("torch_nccl") == (dict(trimmed, VLLM_DISABLE_PYNCCL="1"), argv)
    assert run("cumem_off") == (dict(trimmed, NCCL_CUMEM_ENABLE="0"), argv)
    assert run("http_no_mp") == (dict(trimmed, VLLM_ENABLE_V1_MULTIPROCESSING="0"), argv)
    for batch in ("512", "1024"):
        expected = argv.copy()
        expected[expected.index("2048")] = batch
        assert run("batched_" + batch) == (trimmed, expected)


@pytest.mark.parametrize("rank", (0, 1))
def test_graph_topology_and_single_process(rank):
    env, args = experiment("nccl_trimmed", "graph", rank, "master", 8000, diagnostic=True)
    assert ("--headless" in args) == bool(rank)
    assert ("--host" in args) != bool(rank)
    assert args[args.index("--node-rank") + 1] == env["RANK"] == str(rank)
    assert args[args.index("--master-port") + 1] == "8002"
    assert args[args.index("--nnodes") + 1] == "2"
    assert args[args.index("--kv-cache-memory-bytes") + 1] == "2229041152"
    if not rank:
        assert args[args.index("--port") + 1] == "8000"
    assert args[args.index("--worker-cls") + 1] == "dsv41_memory_worker.MemoryWorker"
    env, kwargs = experiment("single_proc", "graph", rank, "master", 8000, diagnostic=True)
    assert (env["LOCAL_RANK"], env["RANK"], env["WORLD_SIZE"], env["MASTER_PORT"]) == ("0", str(rank), "2", "8002")
    assert env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert kwargs["distributed_executor_backend"] == "external_launcher" and "nnodes" not in kwargs
    assert kwargs["compilation_config"] == json.loads(args[args.index("--compilation-config") + 1]) == dict(
        cudagraph_mode="PIECEWISE", use_breakable_cudagraph=True, cudagraph_capture_sizes=[1, 2, 4, 8])


@pytest.mark.parametrize("diagnostic", (False, True))
def test_indexer_worker_is_opt_in_and_separate_from_the_logit_budget(diagnostic):
    def run(arm):
        return experiment(arm, "eager", 0, "master", 8000, diagnostic=diagnostic)

    reference, _ = run("nccl_trimmed")
    env, argv = run("indexer")
    assert env == reference and ("VLLM_DEBUG_WORKSPACE" in env) == diagnostic
    expected = "SingleSequenceMemoryWorker" if diagnostic else "SingleSequenceWorker"
    assert argv[argv.index("--worker-cls") + 1] == "dsv41_memory_worker." + expected
    assert run("indexer_128") == (dict(env, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128"), argv)
