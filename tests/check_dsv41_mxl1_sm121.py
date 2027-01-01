"""SM121 correctness gate. Use the pinned pqx-ext wheel and stock vLLM.
Each layer runs eagerly and in a real CUDA graph. check_mxl1_xplat.py uses the same functions on every native target."""

import gc
import itertools
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import load_file

import _mxl1
from _checkpoint import MODEL, configured, dense, write
from _urtq1 import QUARTER, V11, decode_k4
from check_dsv41_sm121 import BF, FFN, census, plane
from vllm_pqx import ops
from vllm_pqx.config import PqxConfig
from vllm_pqx.linear import PqxLinearMethod
from vllm_pqx.moe import PqxMoEMethod
from vllm_pqx.runtime_contract import dsv41_moe_table_bytes
from vllm_pqx.spec_ext import MOE_FP32_PARTIAL_TOKEN, MOE_REFERENCE_TOKEN, MX_TOKEN, MXFP4, MXL1, MXL1_TOKEN


MIB = 1 << 20
ALLOCATED_LIMIT, CACHE_LIMIT = 256*MIB, 128*MIB
D, ROWS, RANKS = 256, (1, 37, 2051), ((1, 0), (2, 0), (2, 1))
MIXED = MXL1, "urtq1", MXFP4, MXL1  # the codec of each global expert ID
SLOTS = {"urtq1": 3*(14336 + 512 + 512), MXFP4: 3*(32768 + 2048)}  # the slab bytes of one expert
STEP = .15625


def requested():
    """The exact bytes of all live allocations. memory_allocated() also counts the rest of each block, which can be 1 MiB."""
    return torch.cuda.memory_stats()["requested_bytes.all.current"]


def baseline(device):
    if device == "cuda":
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return requested()


def verify_memory(before, sizes, workspace, live, allocated, reserved, peak_allocated, peak_reserved):
    expected = sum(sizes) + workspace
    assert live - before == expected, ("unexpected CUDA bytes", live - before, expected)
    assert live <= allocated <= reserved <= allocated + CACHE_LIMIT, ("reserved slack", live, allocated, reserved)
    assert allocated <= peak_allocated <= ALLOCATED_LIMIT, ("peak allocated", peak_allocated)
    assert max(reserved, peak_allocated) <= peak_reserved <= ALLOCATED_LIMIT + CACHE_LIMIT, ("peak reserved", peak_reserved)
    assert peak_reserved - peak_allocated <= CACHE_LIMIT, ("peak slack", peak_reserved, peak_allocated)


def verify_layer(layer, before, tp=1, rank=0, rows=0, codecs=()):
    slots = min(rows, 2048) * len(codecs)
    expected = {f"{FFN}.{e}.{r}": ("bf16", "bf16") for e, c in enumerate(codecs) if c == "urtq1" for r in ("w1", "w3", "w2")}
    activation = ops.urtq1_activation_census(layer, rows=slots or -1)
    assert activation == expected, ("activation census", activation, expected)
    # Both plans use one buffer with the larger reserved bound. A larger call must not keep more workspace.
    bounds = [h.plan.workspace_bytes(h.rows) for h in layer._pqx_urtq1_plans]
    bounds += [h.plan.workspace_bytes(min(h.capture_rows, 2048)) for h in layer._pqx_mxl1_plans if h.experts]
    workspace = max(bounds, default=0)
    assert layer._pqx_urtq1_workspace.workspace_bytes() == workspace, "shared workspace"
    if before is None:
        return
    torch.cuda.synchronize()
    sizes = [t.untyped_storage().nbytes() for t in ops.resident_tensors(layer, device="cuda")]
    stats = dict(live=requested(), allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                 peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    print(json.dumps(dict(tp=tp, rank=rank, rows=rows, activation=activation, sizes=sizes, workspace=workspace,
                          before=before, allocated_limit=ALLOCATED_LIMIT, cache_limit=CACHE_LIMIT, **stats)), flush=True)
    verify_memory(before, sizes, workspace, **stats)


def capture(fn):
    """Record fn in a CUDA or HIP graph. No kernel runs before the first replay."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph.replay, out


def replays(call, requests, exact, device):
    """Run each request eagerly. Then capture one call and replay it with the inputs of each request at the same addresses."""
    static, eager = [t.to(device, copy=True) for t in requests[0]], []
    sync, live = (torch.cuda.synchronize, requested) if device == "cuda" else (lambda: None, lambda: 0)

    def load(request):
        for dst, src in zip(static, request, strict=True):
            dst.copy_(src)
        sync()

    for request in requests:
        load(request)
        eager.append(call(*static))
    for got, want in zip(eager, exact):
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, msg=lambda s: "eager MXL1 output: " + s)
    assert not any(torch.equal(a, b) for a, b in itertools.pairwise(eager)), "the requests must differ"
    replay, out = capture(lambda: call(*static))
    held = live()
    for request, want in zip(requests, eager, strict=True):
        load(request)
        replay()
        sync()
        assert torch.equal(out, want), "graph replay"
        assert torch.equal(call(*static), want) and torch.equal(out, want), "an eager call and the graph share memory"
    assert live() == held, "a replay allocated memory"


def verify_calls(layer, codecs, calls):
    assert ops.urtq1_dispatch_counts(layer, reset=True) == {c: dict(native=calls, plain=0, fallback=0) for c in codecs}


def artifact(root, data, formats, token, extra=()):
    def metadata(storage):
        for name, rate in formats.items():
            if rate == MXFP4:
                storage[name].update(quant_format=rate)
            else:
                storage[name].update(quant_format=MXL1, bits_per_weight=rate)

    write(root, data, tokens=[token, MXL1_TOKEN, *extra], changes=V11 if QUARTER in extra else {}, edit=metadata,
          config=dict(tie_word_embeddings=False))
    cfg = configured(SimpleNamespace(config=PqxConfig), root)
    cfg.joins_moe_fp32 = True
    cfg._claim(cfg.checkpoint.leaves)
    return cfg, load_file(root/MODEL)


def dense_gate(root, q, device):
    name = "layers.0.attn.wq_a"
    parts, ref = _mxl1.source(name, 128, 144, q, seed=q)
    data = {key: plane(t, "I16") for key, t in parts.items()}
    cfg, tensors = artifact(root, data, {name: 3 if q == 12 else q/4}, MOE_REFERENCE_TOKEN)
    layer = torch.nn.Module()
    method = PqxLinearMethod([cfg.checkpoint.leaves[name]], prefix=name, config=cfg)
    before = baseline(device)
    with torch.device(device):
        method.create_weights(layer, 128, [144], 128, 144, BF)
    for kind, p in layer.named_parameters():
        p.weight_loader(p, tensors[name+"."+kind])
    method.process_weights_after_loading(layer)
    census(cfg, layer, sum(t.nbytes for t in tensors.values()), {MXL1: (1, 0)})
    verify_layer(layer, before)
    h, = layer._pqx_mxl1_plans
    expected = ref.to(device).bfloat16()
    decoded = torch.empty(144, 128, dtype=BF, device=device)
    h.plan.decode_into(decoded)
    assert torch.equal(decoded.T.view(torch.int16), expected.view(torch.int16))
    x = torch.eye(128, dtype=BF, device=device)
    y = method.apply(layer, x)
    assert y.stride() == (144, 1) and torch.equal(y, expected)
    bound = torch.ops.vllm.pqx_mxl1_linear_fwd(x, h.plan_id, 144, True)
    assert bound.stride() == (144, 1) and torch.equal(bound, expected.float())
    verify_calls(layer, [MXL1], 1)
    del bound, expected, decoded, x, y
    verify_layer(layer, before, rows=128)
    eye, rolls = torch.eye(128, dtype=BF), (0, 5, 77)
    replays(lambda x: method.apply(layer, x), [(eye.roll(s, 0),) for s in rolls], [ref.bfloat16().roll(s, 0) for s in rolls], device)
    verify_calls(layer, [MXL1], 7)
    verify_layer(layer, before, rows=128)
    print("PASS dense MXL1 q", q, "eager and graph")


def mid(gate, up, weight):
    return (torch.nn.functional.silu(gate.bfloat16().float().clamp_max(10)) *
            up.bfloat16().float().clamp(-10, 10) * weight).bfloat16().float()


def load_experts(root, tp, rank, device, codecs):
    """Load one routed layer. Return the layer, its method, the bytes before it and the exact result of a request."""
    import pqx_ext

    data, formats, local, planes, size = {}, {}, {}, [], 0
    z = float(decode_k4(bytes(56), [2, 2, 2, 1])[0][0, 0])
    for e, codec in enumerate(codecs):
        size += SLOTS.get(codec, 0)
        for i, (r, code) in enumerate(zip(("w1", "w3", "w2"), (0x21, 0xB4, 0x53))):
            name, q = f"{FFN}.{e}.{r}", (10, 13, 15, 12, 14)[(i + 3*e) % 5]
            k, n = (D*tp, D) if r == "w2" else (D, D*tp)
            if codec == MXL1:
                formats[name] = 3 if q == 12 else q/4
                scales = torch.full((n, k//32), 124 + (r == "w3"), dtype=torch.uint8)
                scales[1::2] += 1
                scales[D:] += 1
                scales[:, D//32:] += 1
                scales[0, -1] = 123
                tr = torch.randint(-32768, 32768, (k//16, n//16, 4*q), dtype=torch.int16,
                                   generator=torch.Generator().manual_seed(41 + q + 100*e))
                data[name+".mxl1_plane"] = plane(pqx_ext.mxfp4_plane(scales, torch.zeros(n, k//2, dtype=torch.uint8)), "I16")
                data[name+".mxl1_trellis"] = plane(tr, "I16")
                shard = scales.chunk(tp, int(r == "w2"))[rank].contiguous()
                planes.append(pqx_ext.mxfp4_plane(shard, torch.zeros(D, D//2, dtype=torch.uint8)))
                size += D*D*q//32 + planes[-1].nbytes
                # Decode the source slice independently on CPU. Zero source nibbles give the stretch floor.
                table = {s: 3.53125*2.**(s-127) for s in shard.unique().tolist()}
                local[e, r] = _mxl1.matrix(tr.chunk(tp, int(r != "w2"))[rank], shard.numpy(), table)
            elif codec == MXFP4:
                formats[name] = MXFP4
                w = torch.zeros(n, k//2, dtype=torch.uint8)
                w[:, ::D//2] = code
                data[name+".weight"] = plane(w, "I8")
                data[name+".scale"] = plane(torch.full((n, k//32), 127, dtype=torch.uint8), "F8_E8M0")
            else:
                data.update(dense(name, 1.75, d=k, n=n))
                for suffix, length in ((".su", k), (".sv", n)):
                    scale = torch.zeros(length, dtype=torch.half)
                    scale[::D] = 1
                    data[name+suffix] = plane(scale, "F16")
    count, lattice, urtq, mx = len(codecs), codecs.count(MXL1), codecs.count("urtq1"), codecs.count(MXFP4)
    tables = 192*lattice + 8*count + (148*urtq + 8*count if urtq else 0) + (8*count if mx else 0)
    assert dsv41_moe_table_bytes(urtq, mx, count, mxl1=lattice) == tables
    extra = ["per_expert_mixed_k", "split_gate_up_k"] + [QUARTER]*(urtq > 0) + [MX_TOKEN]*(mx > 0)
    cfg, tensors = artifact(root, data, formats, MOE_REFERENCE_TOKEN if tp == 1 else MOE_FP32_PARTIAL_TOKEN, extra)
    layer = torch.nn.Module()
    layer.load_weights = lambda items: (_ for _ in ()).throw(ValueError(next(iter(items))[0]))
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = "w1", "w3", "w2"
    layer.swiglu_limit = 10.
    moe = SimpleNamespace(num_experts=count, num_local_experts=count, experts_per_token=count, activation="silu",
                          is_act_and_mul=True, tp_size=tp, tp_rank=rank)
    method = PqxMoEMethod(moe, cfg.checkpoint.leaves, prefix=FFN, config=cfg)
    before = baseline(device)
    with torch.device(device):
        method.create_weights(layer, count, D, D, BF)
    mapped = cfg.get_checkpoint_weight_mapper().apply(reversed(tensors.items()))
    list(layer.load_weights((key.removeprefix(FFN+"."), t) for key, t in mapped))
    method.process_weights_after_loading(layer)
    census(cfg, layer, size + tables, {c: (3*codecs.count(c), 0) for c in codecs})
    verify_layer(layer, before, tp, rank, codecs=codecs)
    h, = layer._pqx_mxl1_plans
    *held, g2l, table = h.resident_tensors()
    for actual, expected in zip(held[3*lattice:], planes, strict=True):
        assert torch.equal(actual.cpu(), expected)
    assert g2l.tolist() == [codecs[:e].count(MXL1) if c == MXL1 else -1 for e, c in enumerate(codecs)]
    assert [t.untyped_storage().nbytes() for t in (g2l, table)] == [8*count, 192*lattice]
    assert not ops.urtq1_dispatch_counts(layer)

    def exact(x, weights, ids, rounding=tp == 1):
        a, total = x[:, :1].float(), torch.zeros(len(x), D)
        route = torch.zeros(len(x), count+1).scatter_(1, ids % (count+1), weights)  # An empty slot goes to the last column.
        for e, codec in enumerate(codecs):  # the order of the layer's own sum
            p, y = route[:, e:e+1], torch.zeros(len(x), D)
            if codec == MXL1:
                y = (mid(a*local[e, "w1"][0], a*local[e, "w3"][0], p).double() @ local[e, "w2"].double()).float()
            elif codec == MXFP4:
                y += 4.5*mid(a*.5, a*2, p)
            else:
                y[:, :1] = z*mid(a*z, a*z, p)
            total += y.bfloat16().float() if rounding else y
        return total

    return layer, method, before, exact


def request(m, count, case=0):
    """One input column and power-of-two route weights keep each FP32 sum exact. Each case moves the routes, an empty slot
    and a zero weight. STEP keeps each activation away from a BF16 midpoint, so an expf with a few ULP of error is exact too."""
    x, order = torch.zeros(m, D, dtype=BF), (torch.arange(count) + case) % count
    x[:, 0] = ((torch.arange(m) + case) % 4 + 1)*STEP
    weights, ids = (.5**(order + 1)).repeat(m, 1), order.flip(0).repeat(m, 1)
    ids[(case + 1) % 3::3, 1] = -1
    weights[(case + 2) % 3::3, 0] = 0
    return x, weights, ids


def noise(m, count):
    """Every input column and route weight is active. The sums are not exact, so only eager and graph calls can be compared."""
    g = torch.Generator().manual_seed(m)
    return torch.randn(m, D, generator=g).to(BF), torch.rand(m, count, generator=g), torch.rand(m, count, generator=g).argsort(1)


def routed(root, tp, rank, device, rows=ROWS, codecs=MIXED):
    """The script has no vLLM config, so the reserved bound is one row. Each larger call must lease its own workspace."""
    layer, method, before, exact = load_experts(root, tp, rank, device, codecs)
    for m in rows:
        batch = request(m, len(codecs))
        want = exact(*batch)
        assert tp == 1 or not torch.equal(want, exact(*batch, rounding=True)), "fixture must expose premature TP rounding"
        got = method.apply(layer, *(t.to(device) for t in batch))
        assert got.stride() == (D, 1) and got.dtype == torch.float32
        torch.testing.assert_close(got.cpu(), want, rtol=0, atol=0, msg=lambda s: "mixed MXL1 output: " + s)
        del got
        verify_layer(layer, before, tp, rank, m, codecs)
        verify_calls(layer, codecs, (m+2047)//2048)
        print(f"PASS {'+'.join(codecs)} TP{tp} rank={rank} rows={m} eager", flush=True)
    batch = [t.to(device) for t in request(2, len(codecs))]
    try:
        capture(lambda: method.apply(layer, *batch))
    except ValueError as error:
        assert "capture bounds" in str(error), error
    else:
        raise AssertionError("a graph of two rows exceeds the bound of one row")
    del batch
    gc.collect()  # The traceback held the tensors of the refused capture.
    verify_layer(layer, before, tp, rank, 2, codecs)


def graphs(root, tp, rank, device, rows=ROWS, codecs=MIXED):
    with mock.patch.object(ops, "urtq1_capture_bounds", lambda: ((), max(rows))):
        layer, method, before, exact = load_experts(root, tp, rank, device, codecs)
    for m in rows:
        requests = [request(m, len(codecs), case) for case in range(4)]
        replays(lambda *batch: method.apply(layer, *batch), [*requests, noise(m, len(codecs))], [exact(*r) for r in requests], device)
        verify_calls(layer, codecs, 11*((m+2047)//2048))  # Ten eager calls and one capture. A replay makes no plugin call.
        if before is not None:
            torch.cuda.empty_cache()
        verify_layer(layer, before, tp, rank, m, codecs)
        print(f"PASS {'+'.join(codecs)} TP{tp} rank={rank} rows={m} graph", flush=True)


def check(root, device, layers=(MIXED,), rows=ROWS):
    for q in _mxl1.WIDTHS:
        dense_gate(root, q, device)
    for codecs, (tp, rank) in itertools.product(layers, RANKS):
        routed(root, tp, rank, device, rows, codecs)
        graphs(root, tp, rank, device, rows, codecs)


if __name__ == "__main__":
    import pqx_ext

    assert Path(ops.__file__).resolve().parent == Path("/pqx/src/vllm_pqx")
    assert Path(pqx_ext.__file__).resolve().parent == Path("/scratch/ext/pqx_ext")
    assert torch.cuda.get_allocator_backend() == "native"
    assert pqx_ext.urtq1_target(0) == "sm_121a" and torch.cuda.get_device_capability() == (12, 1)
    print(pqx_ext.__file__, pqx_ext.info(), torch.__version__)
    assert _mxl1.contract_digest() == _mxl1.CONTRACT_SHA256
    print("MXL1_RUNTIME_CONTRACT", _mxl1.CONTRACT_SHA256)
    with tempfile.TemporaryDirectory() as root, torch.inference_mode():
        check(Path(root), "cuda")
        torch.cuda.synchronize()
    print("PASS SM121 MXL1")
