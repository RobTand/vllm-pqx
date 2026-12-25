import io
import math
import os
import random
import struct
from types import SimpleNamespace

import pytest
import torch

from _checkpoint import shard
from vllm_pqx.spec import LeafSpec
from vllm_pqx.spec_ext import DEFAULT_NATIVE_ROTATION, DEFAULT_TRELLIS_ROTATION, MAX_SAFETENSORS_HEADER_BYTES, URTQ1_MARKER
from vllm_pqx.tp_spans import (
    ByteSpan, assemble_span_bytes, coalesce_segments, partition_segments, plan_leaf_spans,
    read_safetensors_header,
)

DTYPES = dict(I16=torch.int16, I32=torch.int32, F16=torch.half, BF16=torch.bfloat16, F32=torch.float,
              U8=torch.uint8, F8_E4M3=torch.float8_e4m3fn)


def checkpoint(root, leaf, parts, *, stored=False):
    path = root / "model.safetensors"
    data, tensors = {}, {}
    rng = random.Random(19)
    for suffix, (tag, shape) in parts.items():
        key = (leaf.raw_name or leaf.name) + "." + suffix
        dtype = DTYPES[tag]
        if suffix == "urtq1":
            block = struct.pack("<I", URTQ1_MARKER)
        elif suffix in ("su", "sv") and tag in ("F16", "BF16"):
            # Finite arbitrary float16/bfloat16 scales (ops.load_shard rejects NaN/Inf scales).
            vals = torch.tensor([rng.uniform(-4.0, 4.0) for _ in range(math.prod(shape))], dtype=dtype)
            block = bytes(vals.view(torch.uint8).numpy())
        else:
            block = rng.randbytes(math.prod(shape) * dtype.itemsize)
        data[key] = tag, shape, block
        tensors[suffix] = torch.frombuffer(bytearray(block), dtype=torch.uint8).view(dtype).reshape(shape)
    shard(path, data, lambda h: h.update(__metadata__={"format": "pt"}))
    header, length = read_safetensors_header(path)
    assert header["__metadata__"] == {"format": "pt"}
    assert length == struct.unpack("<Q", path.read_bytes()[:8])[0]
    if stored:
        leaf.stored_tensors = {key: header[key] for key in data}
    return (leaf, header, length), path, tensors


def check(args, path, expected, **selector):
    spans = plan_leaf_spans(*args, **selector)
    assert list(spans) == sorted(spans, key=lambda s: (s.offset_bytes, s.length_bytes, s.tensor_key))
    assert all(s.length_bytes > 0 for s in spans)
    actual = assemble_span_bytes(path, spans)
    assert actual == assemble_span_bytes(io.BytesIO(path.read_bytes()), spans)
    prefix = (args[0].raw_name or args[0].name) + "."
    assert actual.keys() == {prefix + suffix for suffix in expected}
    for suffix, tensor in expected.items():
        raw = torch.frombuffer(bytearray(actual[prefix + suffix]), dtype=torch.uint8)
        assert torch.equal(raw, tensor.contiguous().reshape(-1).view(torch.uint8)), suffix
    return spans


def trellis(root, d=256, n=384, *, k=3, bf16=False, name="proj", stored=False):
    rot = dict(kind="none", block_size=0, sides="none", scale_dtype="bf16" if bf16 else "fp16")
    leaf = LeafSpec("mapped", "urtq1", k, d, n, (d, n), "ext.trellis", "su", "sv",
                    has_bias=True, raw_name=name, rotation=rot)
    tag = "BF16" if bf16 else "F16"
    parts = {"su": (tag, [d]), "ext.trellis": ("I16", [d // 16, n // 16, int(16 * k)]),
             "urtq1": ("I32", []), "sv": (tag, [n]), "bias": ("F16", [n])}
    return checkpoint(root, leaf, parts, stored=stored)


@pytest.mark.parametrize("size", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("axis", ["row", "col"])
@pytest.mark.parametrize("bf16", [False, True])
def test_trellis(tmp_path, size, axis, bf16):
    row = axis == "row"
    d, n = (128 * size, 384) if row else (256, 128 * size)
    args, path, tensors = trellis(tmp_path, d, n, bf16=bf16, stored=bf16)
    leaf, header, length = args
    key = "proj.ext.trellis"
    b = tensors["ext.trellis"]
    scale = "su" if row else "sv"
    for rank in range(size):
        tiles = slice(rank * 8, (rank + 1) * 8)
        channels = slice(rank * 128, (rank + 1) * 128)
        expected = tensors.copy()
        expected["ext.trellis"] = b[tiles] if row else b[:, tiles]
        expected[scale] = tensors[scale][channels]
        if not row:
            expected["bias"] = tensors["bias"][channels]
        spans = check(args, path, expected, axis=axis, tp_rank=rank, tp_size=size)
        start = 8 + length + header[key]["data_offsets"][0]
        cell = 48 * 2
        if row or size == 1:
            count = b.numel() * 2 // size
            want = [ByteSpan(key, start + rank * count, count)]
        else:
            want = [ByteSpan(key, start + (r * n // 16 + rank * 8) * cell, 8 * cell) for r in range(d // 16)]
        assert [s for s in spans if s.tensor_key == key] == want


@pytest.mark.parametrize("widths,modes,rank,size,replicas,want", [
    ((384, 384), ("column", "column"), 1, 3, 1, ((128, 128), (512, 128))),
    ((1024, 64, 64), ("column", "kv", "kv"), 2, 4, 4, ((512, 256), (1024, 128))),
    ((1024, 256, 256), ("column", "kv", "kv"), 3, 4, 2, ((768, 256), (1152, 128), (1408, 128))),
    ((256, 256, 128), ("column", "column", "replicated"), 1, 2, 1, ((128, 128), (384, 256))),
])
def test_fused(tmp_path, widths, modes, rank, size, replicas, want):
    segments = partition_segments(widths, modes, rank, size, num_kv_head_replicas=replicas)
    assert coalesce_segments(segments) == want
    args, path, tensors = trellis(tmp_path, n=sum(widths))
    expected = tensors.copy()
    for suffix, axis, unit in (("ext.trellis", 1, 16), ("sv", 0, 1), ("bias", 0, 1)):
        expected[suffix] = torch.cat([tensors[suffix].narrow(axis, a // unit, w // unit) for a, w in want], axis)
    spans = check(args, path, expected, axis="col", segments=segments)
    assert all(a.tensor_key != b.tensor_key or a.offset_bytes + a.length_bytes < b.offset_bytes
               for a, b in zip(spans, spans[1:]))


def test_urtq1_tiles(tmp_path):
    args, path, tensors = trellis(tmp_path, d=48, n=64, k=6.5)
    expected = dict(tensors, sv=tensors["sv"][16:32], bias=tensors["bias"][16:32])
    expected["ext.trellis"] = tensors["ext.trellis"][:, 1:2]
    check(args, path, expected, axis="col", offset=16, width=16)
    args[0].bits_per_weight = 2.99
    with pytest.raises(ValueError, match="bits_per_weight"):
        plan_leaf_spans(*args)


def test_mixed_experts(tmp_path):
    for i, k in enumerate((2.5, 3, 6.5)):
        args, path, tensors = trellis(tmp_path, k=k, name=f"mlp.experts.{i}.w2", stored=True)
        expected = dict(tensors, su=tensors["su"][128:])
        expected["ext.trellis"] = tensors["ext.trellis"][8:]
        spans = check(args, path, expected, axis="row", offset=128, width=128)
        assert [s.length_bytes for s in spans if s.tensor_key.endswith(".trellis")] == [8 * 24 * int(k * 16) * 2]


def native(root, fmt, *, block=False, rotated=False, d=256, n=384):
    parts = {"bias": ("BF16", [n]), "ext.weight" if rotated else "weight": ("F8_E4M3", [n, d])}
    if block:
        parts["weight_scale_inv"] = ("F32", [math.ceil(n / 128), math.ceil(d / 128)])
    else:
        parts["weight_scale"] = ("F32", [n, 1])
    if rotated:
        parts.update(suh=("F16", [d]), svh=("F16", [n]))
    rotation = DEFAULT_TRELLIS_ROTATION if rotated else DEFAULT_NATIVE_ROTATION
    leaf = LeafSpec("proj", fmt, rotation=rotation.copy(), has_bias=True)
    return checkpoint(root, leaf, parts, stored=rotated)


@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("rotated", [False, True])
def test_native(tmp_path, block, rotated):
    args, path, tensors = native(tmp_path, "fp8_e4m3", block=block, rotated=rotated)
    weight = next(k for k in tensors if k.endswith("weight"))
    assert len(check(args, path, tensors)) == len(tensors)
    for row in (False, True):
        w = 128 if rotated or block else 1 if row else 13
        expected = tensors.copy()
        if row:
            expected[weight] = tensors[weight][:, w:2 * w]
            if block:
                expected["weight_scale_inv"] = tensors["weight_scale_inv"][:, 1:2]
            if rotated:
                expected["suh"] = tensors["suh"][w:2 * w]
        else:
            for key in (weight, "bias", "svh", "weight_scale"):
                if key in tensors:
                    expected[key] = tensors[key][w:2 * w]
            if block:
                expected["weight_scale_inv"] = tensors["weight_scale_inv"][1:2]
        spans = check(args, path, expected, axis="row" if row else "col", offset=w, width=w)
        assert sum(s.tensor_key == "proj." + weight for s in spans) == (384 if row else 1)


def test_partial_block(tmp_path):
    args, path, tensors = native(tmp_path, "fp8_e4m3", block=True, d=257, n=131)
    args[0].plan = SimpleNamespace(in_features=257, out_features=131, weight_scale_name="weight_scale_inv")
    check(args, path, tensors, axis="row", tp_rank=0, tp_size=1)
    check(args, path, dict(tensors, weight=tensors["weight"][:, :128],
                           weight_scale_inv=tensors["weight_scale_inv"][:, :1]), axis="row", offset=0, width=128)
    args[0].plan.in_features = 258
    with pytest.raises(ValueError, match="in_features"):
        plan_leaf_spans(*args)


@pytest.mark.parametrize("fmt,kwargs,axis,w", [
    ("urtq1", {}, "row", 8), ("urtq1", {}, "col", 8),
    ("fp8_e4m3", {"rotated": True}, "col", 64),
    ("fp8_e4m3", {"block": True}, "row", 64), ("fp8_e4m3", {"block": True}, "col", 64),
])
def test_alignment(tmp_path, fmt, kwargs, axis, w):
    args, _, _ = trellis(tmp_path, **kwargs) if fmt == "urtq1" else native(tmp_path, fmt=fmt, **kwargs)
    for off, width in ((0, w), (w, 128)):
        with pytest.raises(ValueError, match=f"align=.*axis={axis} offset={off} width={width} dim="):
            plan_leaf_spans(*args, axis=axis, offset=off, width=width)


@pytest.mark.parametrize("selector", [
    dict(axis="bad"), dict(offset=0, width=128), dict(segments=[(0, 128)]), dict(tp_size=2),
    dict(tp_rank=True, tp_size=2), dict(axis="col"), dict(axis="col", offset=False, width=128),
    dict(axis="row", offset=0, width=True), dict(axis="row", offset=0), dict(axis="row", width=128),
    dict(axis="row", tp_rank=1, tp_size=3), dict(axis="col", tp_size=1, tp_rank=0, width=384, offset=0),
    dict(axis="col", segments=[(0, 128)], offset=0, width=128),
    dict(axis="row", segments=[(0, 128)], tp_rank=0, tp_size=2),
])
def test_selectors(tmp_path, selector):
    args, _, _ = trellis(tmp_path)
    with pytest.raises(ValueError):
        plan_leaf_spans(*args, **selector)


@pytest.mark.parametrize("segments", [[], [(False, 128)], [(0, True)], [(-128, 128)], [(0, 0)], [(0, -1)],
                                      [(0, 256), (128, 128)], [(128, 128), (0, 128)], [(256, 128)], [(1,)]])
def test_segments(tmp_path, segments):
    args, _, _ = trellis(tmp_path)
    with pytest.raises(ValueError):
        plan_leaf_spans(*args, axis="row", segments=segments)


@pytest.mark.parametrize("widths,modes,rank,size,replicas", [
    ([], [], 0, 1, 1), ([128], [], 0, 1, 1), ([128], ["bad"], 0, 1, 1),
    ([True], ["row"], 0, 1, 1), ([0], ["column"], 0, 1, 1), ([128], ["row"], 0, 3, 1),
    ([128], ["kv"], 0, 2, True), ([128], ["kv"], 0, 2, 0), ([128], ["kv"], 0, 3, 2),
    ([128], ["row"], False, 1, 1), ([128], ["column"], 0, True, 1), ([128], ["kv"], 2, 2, 1),
])
def test_bad_partitions(widths, modes, rank, size, replicas):
    with pytest.raises(ValueError):
        partition_segments(widths, modes, rank, size, num_kv_head_replicas=replicas)


def test_bad_header(tmp_path):
    (leaf, header, length), path, _ = trellis(tmp_path)
    for bad in (True, 0, -1, MAX_SAFETENSORS_HEADER_BYTES + 1):
        with pytest.raises(ValueError):
            plan_leaf_spans(leaf, header, bad)
    with pytest.raises(ValueError):
        plan_leaf_spans(leaf, [], length)
    for raw in (b"", struct.pack("<Q", 0), struct.pack("<Q", 3) + b"{}",
                struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1), struct.pack("<Q", 13) + b'{"a":1,"a":2}'):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            read_safetensors_header(path)
    for fmt in ("mul1", "exl3", "rtq1", "rtq2", "unknown", "nvfp4", "mxfp4", "mxfp8_e4m3"):
        leaf.quant_format = fmt
        with pytest.raises(ValueError, match=fmt):
            plan_leaf_spans(leaf, header, length)
    leaf.quant_format, leaf.is_ring_embedding = "urtq1", True
    with pytest.raises(ValueError, match="ring"):
        plan_leaf_spans(leaf, header, length)


@pytest.mark.parametrize("suffix", ["ext.trellis", "su", "sv", "bias", "urtq1", "weight", "weight_scale_inv"])
def test_bad_descriptor(tmp_path, suffix):
    args, _, _ = native(tmp_path, "fp8_e4m3", block=True) if suffix.startswith("weight") else trellis(tmp_path)
    leaf, header, length = args
    key = "proj." + suffix
    desc = header.pop(key)
    with pytest.raises(ValueError):
        plan_leaf_spans(leaf, header, length)
    for edit in (dict(dtype="invalid"), dict(data_offsets=[False, 4]), dict(data_offsets=[0, 1]),
                 dict(shape=[math.prod(desc["shape"]), 1])):
        header[key] = desc | edit
        with pytest.raises(ValueError):
            plan_leaf_spans(leaf, header, length)


def test_reads(tmp_path, monkeypatch):
    class Short(io.BytesIO):
        def read(self, n):
            return super().read(min(n, 2))

    path = tmp_path / "bytes"
    data = b"abcdefgh"
    path.write_bytes(data)
    spans = [ByteSpan("z", 5, 3), ByteSpan("x", 0, 2), ByteSpan("z", 2, 3)]
    if hasattr(os, "pread"):
        pread = os.pread
        monkeypatch.setattr(os, "pread", lambda fd, n, off: pread(fd, min(n, 2), off))
        with path.open("rb") as file:
            assert assemble_span_bytes(file, spans)["z"] == b"fghcde"
            assert file.tell() == 0
    for source in (str(path), Short(data)):
        assert list(assemble_span_bytes(source, spans).items()) == [("z", b"fghcde"), ("x", b"ab")]
        with pytest.raises(EOFError):
            assemble_span_bytes(source, [ByteSpan("x", 6, 3)])
        for off, length in ((-1, 1), (0, -1)):
            with pytest.raises(ValueError):
                assemble_span_bytes(source, [ByteSpan("x", off, length)])


def test_rotation_bias_and_short_header(tmp_path):
    from vllm_pqx.spec_ext import _read_header

    for bad_rot in ({"block_size": 0}, {"block_size": -128}, {"block_size": 64},
                    {"block_size": "128"}, {"sides": "bad"}):
        (nleaf, nheader, nlength), _, _ = native(tmp_path, "fp8_e4m3", rotated=True)
        nleaf.rotation = dict(nleaf.rotation, **bad_rot)
        with pytest.raises(ValueError, match="rotation"):
            plan_leaf_spans(nleaf, nheader, nlength, axis="col", offset=0, width=128)
    (nleaf, nheader, nlength), _, _ = native(tmp_path, "fp8_e4m3")
    nleaf.has_bias = False
    with pytest.raises(ValueError, match="bias"):
        plan_leaf_spans(nleaf, nheader, nlength)
    with pytest.raises(ValueError, match="short safetensors header"):
        _read_header(io.BytesIO(struct.pack("<Q", 20) + b"{}"), 28)


def test_shard_groups(tmp_path):
    from vllm_pqx import ops, tp_spans
    from vllm_pqx.stacked_linear import StackedLinearSpec

    names = ("part_abc", "part_d")
    groups = ((0, 1, 2), (3,))
    desc = StackedLinearSpec(names, ("column",) * 4, shard_groups=groups)
    assert desc.shard_groups == groups
    for bad in (((0, 1), (3,)), ((0, 1), (1, 2)), ((2, 1), (0,)), ((0, True), (2,)),
                ((0,), (1, 1)), ((), (0, 1, 2)), ((0, 1, 2),), ((0,), (1,))):
        with pytest.raises(ValueError):
            StackedLinearSpec(names, ("column",) * 3, shard_groups=bad)
    pair = [LeafSpec(name, out_pad=128) for name in names]
    with pytest.raises(ValueError, match="ambiguous"):
        tp_spans.infer_shard_groups((16, 16, 96), pair)
    with pytest.raises(ValueError):
        tp_spans.infer_shard_groups((16, 16, 256), pair)
    assert tp_spans.infer_shard_groups((16, 16, 128), pair) == ((0, 1), (2,))
    pair[0].logical_shape = (128, 32)
    assert tp_spans.infer_shard_groups((16, 16, 96), pair) == ((0, 1), (2,))
    assert tp_spans.partition_segments((2048, 2048, 4096), ("column",) * 3, 1, 4) == (
        (512, 512), (2560, 512), (5120, 1024))

    for widths in ((512, 512, 1024), (1024,)):
        args, path, tensors = trellis(tmp_path, d=128, n=sum(widths), stored=True)
        leaf = args[0]
        for size in (1, 2, 4):
            for rank in range(size):
                segments = partition_segments(widths, ("column",) * len(widths), rank, size)
                ranges = tuple((start, start + n) for start, n in segments)
                expected = {}
                for k, v in ops.wire_kinds(leaf).items():
                    raw_k = "ext.trellis" if k == "urtq1_trellis" else k
                    loaded = ops.load_shard(tensors[raw_k], tensors[raw_k], leaf, k, v, 1, ranges)
                    expected[raw_k] = tensors[raw_k] if loaded is None else loaded
                expected["bias"] = torch.cat([tensors["bias"][a:b] for a, b in ranges])
                check(args, path, expected, axis="col", segments=segments)
