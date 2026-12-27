import dataclasses
import gzip
import io
import json
import math
import os
import struct
import sys
import threading
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from vllm_pqx import spec, spec_ext
from _urtq1 import QUARTER, QUARTER_RATES, V11, checkpoint, descriptor, payload

from _checkpoint import (INDEX, MODEL, NAME, PAD, QCFG, change, configured, dense, descriptors, ple, ple_table, shard,
                         write)


@pytest.mark.parametrize("fallback", ["no_file", "no_storage", None])
def test_valid(tmp_path, fallback):
    write(tmp_path)
    if fallback == "no_file":
        (tmp_path / QCFG).unlink()
        with pytest.raises(ValueError, match="tensor_storage"):
            spec.load_and_validate_checkpoint(tmp_path)
        return
    if fallback == "no_storage":
        change(tmp_path / QCFG, lambda q: q.pop("tensor_storage"))
        with pytest.raises(ValueError, match="tensor_storage"):
            spec.load_and_validate_checkpoint(tmp_path)
        return
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert ck.is_superset
    assert ck.compat_profile == spec.COMPAT_PQX
    assert ck.bits == 3.25 and "avg_bits" not in ck.raw_qcfg
    leaf = ck.leaves[NAME]
    assert leaf.quant_format == "urtq1"
    assert (leaf.bits_per_weight, leaf.in_pad, leaf.out_pad) == (3, 128, 128)
    assert ck.physical_non_pad_keys == set(dense())


def test_optional_stored_tensors(tmp_path):
    data = ple(tmp_path)
    expected = descriptors(dense() | data)
    for name in (NAME, "ple"):
        change(tmp_path / QCFG, lambda q: q["tensor_storage"][name].pop("stored_tensors"))
        ck = spec.load_and_validate_checkpoint(tmp_path)
        assert ck.leaves[name].stored_tensors == expected[name]["stored_tensors"]


@pytest.mark.parametrize("bad", [None, {}, "mismatch", "partial"])
def test_explicit_stored_tensors(tmp_path, bad):
    write(tmp_path)
    stored = descriptors(dense())[NAME]["stored_tensors"]
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].stored_tensors == stored
    if bad == "mismatch":
        stored[NAME + ".su"]["shape"] = [64]
    elif bad == "partial":
        del stored[NAME + ".sv"]
    else:
        stored = bad
    change(tmp_path / QCFG, lambda q: q["tensor_storage"][NAME].update(stored_tensors=stored))
    with pytest.raises(ValueError, match="stored_tensors"):
        spec.load_and_validate_checkpoint(tmp_path)


DEFAULTS = dict(
    quant_format="urtq1",
    codebook="urtq1_cubic",
    bits_per_weight=3,
    rotation=dict(kind="none", block_size=0, sides="none", scale_dtype="fp16"),
)


def compact(root, defaults=DEFAULTS, **fields):
    def edit(q):
        del q["tensor_storage"]
        q.update(leaf_defaults=defaults, **fields)
    change(root / QCFG, edit)
    return root


def test_uniform_defaults(tmp_path):
    write(tmp_path, dense() | dense("other") | {PAD: ("U8", [3], bytes(3))}, index=True, tokens=("pad_tensors",))
    ck = spec.load_and_validate_checkpoint(compact(tmp_path))
    assert ck.leaves.keys() == {NAME, "other"}
    for name, leaf in ck.leaves.items():
        assert leaf.plan.k2 == 6 and leaf.stored_tensors.keys() == dense(name).keys()


def test_nested_defaults(tmp_path):
    defaults = dict(DEFAULTS, compute_hint=dict(out_dtype="fp16"))
    override = dict(quant_format="urtq1", rotation=dict(scale_dtype="bf16"), compute_hint=dict(out_dtype="fp32"))
    tensors = dense(scale="bf16") | dense("other")
    write(tmp_path, tensors)
    ck = spec.load_and_validate_checkpoint(compact(tmp_path, defaults, leaf_overrides={NAME: override}))
    assert ck.leaves[NAME].rotation == dict(kind="none", block_size=0, sides="none", scale_dtype="bf16")
    assert ck.leaves[NAME].compute_hint == dict(out_dtype="fp32")
    assert ck.leaves["other"].rotation["scale_dtype"] == "fp16"
    assert ck.leaves["other"].compute_hint["out_dtype"] == "fp16"


def test_format_switch(tmp_path):
    data = dense() | {"norm.weight": ("BF16", [8], bytes(16)), "router.weight": ("F32", [8], bytes(32)),
                      "proj.weight": ("F8_E4M3", [8, 8], bytes(64)), "proj.weight_scale": ("F32", [8, 1], bytes(32))}
    write(tmp_path, data, tokens=("native_fp8_fp4",), changes=dict(compute_hint={"out_dtype": "fp32"}))
    overrides = dict(norm={"quant_format": "bf16"}, router={"quant_format": None},
                     proj=dict(quant_format="fp8_e4m3", scale_strategy="channel"))
    defaults = dict(DEFAULTS, compute_hint={"out_dtype": "fp16"})
    ck = spec.load_and_validate_checkpoint(compact(tmp_path, defaults, leaf_overrides=overrides))
    for name, override in overrides.items():
        leaf = ck.leaves[name]
        assert leaf.quant_format == override["quant_format"] and leaf.bits_per_weight is None
        assert leaf.rotation == spec.DEFAULT_NATIVE_ROTATION
        assert leaf.compute_hint == {"out_dtype": "fp32"}
        assert spec._merge_leaf(defaults, override) == override
    assert ck.leaves["proj"].plan.in_features == 8


@pytest.mark.parametrize("defaults,overrides", [
    (None, {}), ({"stored_tensors": {}}, {}), ({"logical_shape": [1, 1]}, {}), (DEFAULTS, None),
    (DEFAULTS, {NAME: None}), (DEFAULTS, {"unknown": {}}), (DEFAULTS, {"": {}}), (DEFAULTS, {PAD: {}}),
    (DEFAULTS, {"ext": {}}), (DEFAULTS, {"a.ext": {}})])
def test_invalid_defaults(tmp_path, defaults, overrides):
    compact(write(tmp_path), defaults, leaf_overrides=overrides)
    with pytest.raises(ValueError, match="leaf_defaults|leaf_overrides"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("fields,keep", [({}, False), (dict(leaf_overrides={}), False),
                                         (dict(leaf_defaults=DEFAULTS), True), (dict(leaf_overrides={}), True)])
def test_sidecar_exclusivity(tmp_path, fields, keep):
    write(tmp_path)
    if not keep:
        change(tmp_path / QCFG, lambda q: q.pop("tensor_storage"))
    change(tmp_path / QCFG, lambda q: q.update(fields))
    with pytest.raises(ValueError, match="tensor_storage|leaf_defaults"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("key", ["tensor_storage", "leaf_defaults", "leaf_overrides"])
def test_summary_excludes_leaf_metadata(tmp_path, key):
    spec.check_parity({"bits": 3}, {"bits": 3, key: {}})
    write(tmp_path)
    change(tmp_path / "config.json", lambda c: c["quantization_config"].update({key: {}}))
    with pytest.raises(ValueError, match=key):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("bad", [None, {}, {MODEL: "A" * 64}, {MODEL: "a" * 63}, {MODEL: "a" * 64 + "\n"},
                                  {MODEL: 42}, {MODEL: "a" * 64, spec.SIDECAR_NGRAM: "b" * 64}])
def test_shard_sha256(tmp_path, bad):
    path = write(tmp_path, index=True) / INDEX
    change(path, lambda idx: idx["metadata"].update(shard_sha256={MODEL: "abcd0123" * 8}))
    assert spec.load_and_validate_checkpoint(tmp_path).physical_non_pad_keys == dense().keys()
    change(path, lambda idx: idx["metadata"].update(shard_sha256=bad))
    with pytest.raises(ValueError, match="shard_sha256"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("name", ["config.json", QCFG, INDEX])
def test_metadata_limit(tmp_path, monkeypatch, name):
    path = write(tmp_path, index=True) / name
    limit = max((tmp_path / n).stat().st_size for n in ("config.json", QCFG, INDEX))
    monkeypatch.setattr(spec_ext, "MAX_METADATA_BYTES", limit)
    assert NAME in spec.load_and_validate_checkpoint(tmp_path).leaves
    path.write_bytes(path.read_bytes().ljust(limit + 1))
    with pytest.raises(ValueError, match=name):
        spec.load_and_validate_checkpoint(tmp_path)


def compressed(root, suffix=".gz"):
    path = root / QCFG
    raw = path.read_bytes()
    target = path.rename(root / (QCFG + suffix))
    target.write_bytes(gzip.compress(raw) if suffix == ".gz" else b"frame")
    return target, raw


def test_gzip_metadata(tmp_path, monkeypatch):
    path, raw = compressed(compact(write(tmp_path)))
    monkeypatch.setattr(spec_ext, "MAX_METADATA_BYTES", len(raw))
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].quant_format == "urtq1"
    path.write_bytes(gzip.compress(raw + bytes(65536)))
    with pytest.raises(ValueError, match="limit"):
        spec.load_and_validate_checkpoint(tmp_path)
    path.write_bytes(gzip.compress(raw)[:-4])
    with pytest.raises(ValueError, match="gz"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("backend", [None, "compression.zstd", "zstandard"])
def test_zstd_metadata(tmp_path, monkeypatch, backend):
    _, raw = compressed(write(tmp_path), ".zst")
    for module in ("compression", "compression.zstd", "zstandard"):
        monkeypatch.setitem(sys.modules, module, None)
    if backend is None:
        with pytest.raises(ImportError, match="pip install zstandard"):
            spec.load_and_validate_checkpoint(tmp_path)
        return

    class ZstdError(Exception):
        pass

    class Reader(io.BytesIO):
        def read(self, n):
            assert n == min(65536, limit + 1 - self.tell())
            return super().read(n)

    def open_zstd(file, mode="rb"):
        assert mode == "rb" and file.read() == b"frame"
        if payload is None:
            raise ZstdError
        return Reader(payload)

    def stream_reader(file, *, read_across_frames=False):
        assert read_across_frames is True
        return open_zstd(file)

    decoder = SimpleNamespace(ZstdError=ZstdError, open=open_zstd,
                              ZstdDecompressor=lambda: SimpleNamespace(stream_reader=stream_reader))
    monkeypatch.setitem(sys.modules, backend, decoder)
    if backend == "compression.zstd":
        monkeypatch.setitem(sys.modules, "compression", SimpleNamespace(zstd=decoder))
    payload = raw.ljust(65540)
    limit = len(payload)
    monkeypatch.setattr(spec_ext, "MAX_METADATA_BYTES", limit)
    assert NAME in spec.load_and_validate_checkpoint(tmp_path).leaves
    payload += b" "
    with pytest.raises(ValueError, match="limit"):
        spec.load_and_validate_checkpoint(tmp_path)
    payload = None
    with pytest.raises(ValueError, match="zst"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_ambiguous_metadata(tmp_path):
    write(tmp_path)
    (tmp_path / (QCFG + ".zst")).symlink_to("missing")
    with pytest.raises(ValueError, match="ambiguous quantization_config sidecar files"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_unsupported_metadata_suffix(tmp_path):
    path = tmp_path / "metadata.txt"
    path.write_text("{}")
    with pytest.raises(ValueError, match="unsupported metadata file"):
        spec_ext.read_metadata(path)


def test_sidecar_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((Path(__file__).resolve().parents[1] / "docs/pqx_config.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    summary = dict(quant_method="pqx", bits=3, format_version="1.0", codebook="urtq1_cubic",
                   compat_profile="pqx-1.0", must_understand=["urtq1", "custom_rotation"])
    plain_summary = dict(quant_method="pqx", bits=8, format_version="1.0", codebook="none",
                         compat_profile="pqx-1.0", must_understand=[])
    storage = {NAME: DEFAULTS}
    validator.validate(summary)
    validator.validate(plain_summary)
    boundaries = ["moe_reference_boundaries", "moe_tp_fp32_partial"]
    for token in boundaries:
        validator.validate(dict(plain_summary, must_understand=[token]))
    assert not validator.is_valid(dict(plain_summary, must_understand=boundaries))
    validator.validate(dict(summary, tensor_storage=storage))
    validator.validate(dict(summary, tensor_storage=descriptors(dense())))
    validator.validate(dict(summary, leaf_defaults=DEFAULTS))
    validator.validate(dict(summary, leaf_defaults=DEFAULTS, leaf_overrides={
        NAME: dict(rotation={"scale_dtype": "bf16"}, compute_hint={"out_dtype": "fp32"}),
        "norm": dict(quant_format=None)}))
    validator.validate(dict(plain_summary, must_understand=["native_fp8_fp4"], tensor_storage={
        "proj": dict(quant_format="fp8_e4m3", scale_strategy="channel")}))
    for bad in (
        dict(summary, quant_method="exl3"),
        dict(summary, compat_profile="exllama" + "v3-1.7-strict"),
        dict(summary, codebook="mul1"),
        dict(summary, must_understand=["rtq1"]),
        dict(summary, tensor_storage=storage, leaf_defaults=DEFAULTS),
        dict(summary, tensor_storage=storage, leaf_overrides={}),
        dict(summary, leaf_overrides={}),
        dict(summary, leaf_defaults={"logical_shape": [1, 1]}),
        dict(summary, tensor_storage={NAME: {"stored_tensors": {}}}),
        dict(summary, tensor_storage={NAME: {"quant_format": "mul1"}}),
        dict(summary, tensor_storage={NAME: {"quant_format": "rtq1"}}),
        dict(summary, tensor_storage={NAME: dict(DEFAULTS, period16_mask=0x8888)}),
    ):
        assert not validator.is_valid(bad), bad


def test_no_physical_leaves(tmp_path):
    compact(write(tmp_path, {}))
    with pytest.raises(ValueError, match="no non-pad"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_indexed_padding(tmp_path):
    write(tmp_path, dense() | {PAD: ("U8", [7], bytes(7))}, index=True, tokens=("pad_tensors",),
          changes=dict(shard_alignment=dict(pad_tensors=True)))
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert set(ck.pad_tensors) == {PAD}
    assert ck.physical_non_pad_keys == set(dense())
    assert ck.must_understand == {"urtq1", "custom_rotation", "pad_tensors"}


@pytest.mark.parametrize("offset", [0, 1, -1])
def test_gaps_and_overlap(tmp_path, offset):
    tensors = dense()
    items = list(tensors)
    def edit(h):
        bounds = h[items[bool(offset)]]["data_offsets"]
        bounds[:] = [x + (offset or 1) for x in bounds]
    shard(write(tmp_path) / MODEL, tensors, edit)
    with pytest.raises(ValueError, match="offset|contiguous"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("case", ["size", "duplicate", "trailing", "short", "width", "negative"])
def test_bad_header(tmp_path, case):
    path = write(tmp_path) / MODEL
    if case == "size":
        path.write_bytes(struct.pack("<Q", 100_000_001))
    elif case == "duplicate":
        data = b'{"a":{},"b":{},"b":{},"a":{}}'
        path.write_bytes(struct.pack("<Q", len(data)) + data)
    elif case == "trailing":
        path.write_bytes(path.read_bytes() + b"!")
    elif case == "short":
        path.write_bytes(b"bad")
    else:
        shard(path, dense(), lambda h: h[NAME + ".sv"].update(shape=[-1 if case == "negative" else 1]))
    with pytest.raises(ValueError, match="^duplicate key b$" if case == "duplicate" else None):
        spec.load_and_validate_checkpoint(tmp_path)


def test_short_header_reads(tmp_path):
    path = tmp_path / MODEL
    size = shard(path, dense())
    with io.FileIO(path) as file:
        short = SimpleNamespace(fileno=file.fileno, read=lambda n: file.read(min(n, 3)))
        metadata, tensors, end = spec_ext.read_header(short)
        assert not metadata and tensors == descriptors(dense())[NAME]["stored_tensors"]
        assert end == file.tell() == path.stat().st_size - size


@pytest.mark.parametrize("positioned", [True, False])
def test_unbuffered_markers(tmp_path, monkeypatch, positioned):
    path = tmp_path / MODEL
    keys = [f"layer.{i}.urtq1" for i in range(320)]
    size = shard(path, dict.fromkeys(keys, ("I32", [], struct.pack("<I", spec_ext.URTQ1_MARKER))))
    start = path.stat().st_size - size
    offsets = []

    class ShortFile(io.FileIO):
        def read(self, n):
            return super().read(min(n, 2))

    def unbuffered(path, mode, buffering=-1):
        assert buffering == 0
        return ShortFile(path, mode)

    if positioned and hasattr(os, "pread"):
        pread = os.pread

        def short_pread(fd, n, offset):
            offsets.append(offset)
            return pread(fd, min(n, 2), offset)

        monkeypatch.setattr(os, "pread", short_pread)
    else:
        monkeypatch.delattr(os, "pread", raising=False)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", unbuffered)
        tensors, end = spec._read_shard(path)
        assert list(tensors) == keys and end == start
        if hasattr(os, "pread"):
            assert sorted(offsets) == list(range(start, start + size, 2))
        with io.FileIO(path, "r+") as file:
            for i in (300, 120):
                file.seek(start + 4 * i + 3)
                file.write(b"\0")
                with pytest.raises(ValueError, match=rf"^layer\.{i}\.urtq1 invalid marker$"):
                    spec._read_shard(path)


@pytest.mark.parametrize("case", ["duplicate", "absent", "map", "total", "sidecar"])
def test_bad_index(tmp_path, case):
    write(tmp_path, index=True)
    def edit(obj):
        if case == "total":
            obj["metadata"]["total_size"] += 1
        elif case == "map":
            del obj["weight_map"][NAME + ".urtq1"]
        else:
            name = spec.SIDECAR_NGRAM if case == "sidecar" else "second.safetensors"
            obj["weight_map"][NAME + ".urtq1"] = name
            if case != "absent":
                shard(tmp_path / name, dense())
    change(tmp_path / INDEX, edit)
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(tmp_path)


def test_sidecar(tmp_path):
    write(tmp_path)
    shard(tmp_path / spec.SIDECAR_NGRAM, {"ngram.trellis": ("I16", [1, 2], bytes(4))})
    with pytest.raises(ValueError, match="index"):
        spec.load_and_validate_checkpoint(tmp_path)
    write(tmp_path, index=True)
    with pytest.raises(ValueError, match="metadata|format"):
        spec.load_and_validate_checkpoint(tmp_path)
    ple(tmp_path)
    assert spec.load_and_validate_checkpoint(tmp_path).has_ngram_sidecar


@pytest.mark.parametrize("sidecar", [True, False])
def test_interleaved(tmp_path, sidecar):
    t = ("I16", [1, 2], bytes(4))
    data = {"ple.shard_0.trellis": t, PAD: ("U8", [1], bytes(1)), "ple.shard_1.trellis": t}
    write(tmp_path, dense() if sidecar else data, index=True, tokens=("pad_tensors",))
    if sidecar:
        shard(tmp_path / spec.SIDECAR_NGRAM, data)
    with pytest.raises(ValueError, match="pad"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("missing", ["urtq1", "ext.trellis", "su", "sv"])
def test_missing(tmp_path, missing):
    data = dense()
    del data[NAME + "." + missing]
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, data))


@pytest.mark.parametrize("extra", ["suh", "svh", "mul1", "mcg", "scale", "g_idx", "trellis_ext", "unknown"])
def test_conflict(tmp_path, extra):
    data = dense() | {NAME + "." + extra: ("I16", [8], bytes(16))}
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, data))


@pytest.mark.parametrize("suffix", ["g_idx", "bias", "stray"])
def test_undeclared_physical(tmp_path, suffix):
    write(tmp_path, extra={NAME + "." + suffix: ("F16", [128], bytes(256))})
    with pytest.raises(ValueError, match=suffix):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("field,value", [("shape", [64]), ("n_bytes", 32), ("dtype", "torch.int16")])
def test_storage(tmp_path, field, value):
    write(tmp_path, edit=lambda s: s[NAME]["stored_tensors"][NAME + ".su"].update({field: value}))
    with pytest.raises(ValueError, match="su"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_marker_after_first_leaf(tmp_path):
    data = dense() | dense("other")
    data["other.urtq1"] = ("I32", [], bytes(4))
    with pytest.raises(ValueError, match="other.urtq1"):
        spec.load_and_validate_checkpoint(write(tmp_path, data))


@pytest.mark.parametrize("suffix,bad", [
    ("urtq1", ("I32", [1], bytes(4))), ("sv", ("F16", [64], bytes(128))),
    ("su", ("I16", [128], bytes(256))), ("bias", ("F16", [64], bytes(128))),
    ("ext.trellis", ("I16", [8, 7, 48], bytes(5376))),
    ("ext.trellis", ("F16", [8, 8, 48], bytes(6144)))])
def test_physical_type_and_shape(tmp_path, suffix, bad):
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, dense() | {NAME + "." + suffix: bad}))


@pytest.mark.parametrize("bad", [
    dict(format_version="1.1"), dict(format_version=None), dict(codebook="mcg"), dict(codebook="mul1"),
    dict(quant_method="other"), dict(quant_method="exl3"), dict(compat_profile="bad"),
    dict(must_understand=["unknown"]), dict(must_understand=["rtq1"]), dict(must_understand=["rtq2"]),
    dict(must_understand=True)])
def test_bad_config(tmp_path, bad):
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, changes=bad))


def test_parity(tmp_path):
    change(write(tmp_path) / QCFG, lambda q: q.update(version="new"))
    with pytest.raises(ValueError, match="mismatch"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_hidden_pad(tmp_path):
    write(tmp_path, dense() | {PAD: ("U8", [1], bytes(1))}, index=True)
    with pytest.raises(ValueError, match="pad"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_no_bool(tmp_path):
    write(tmp_path, dense(k=1), edit=lambda s: s[NAME].update(bits_per_weight=True))
    with pytest.raises(ValueError, match="bits_per_weight"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("token", ["urtq1", "custom_rotation", "bf16_scales", "split_gate_up_k",
                                   "per_expert_mixed_k", "native_fp8_fp4"])
def test_undeclared_extension(tmp_path, token):
    data = dense(k=3, scale="bf16" if token == "bf16_scales" else "fp16")
    meta, changes = {}, {}
    if token == "urtq1":
        changes["must_understand"] = ["custom_rotation"]
    elif token == "custom_rotation":
        changes["must_understand"] = ["urtq1"]
    elif token == "bf16_scales":
        changes["must_understand"] = ["urtq1", "custom_rotation"]
    elif token in ("split_gate_up_k", "per_expert_mixed_k"):
        mixed = token == "per_expert_mixed_k"
        other = "1.gate_proj" if mixed else "0.up_proj"
        data |= dense("a.experts.0.gate_proj", 3) | dense("a.experts." + other, 4)
    elif token == "native_fp8_fp4":
        data = {NAME + ".weight": ("F8_E4M3", [128, 128], bytes(16384)),
                NAME + ".weight_scale": ("F32", [128, 1], bytes(512))}
        meta.update(quant_format="fp8_e4m3", scale_strategy="channel")
    write(tmp_path, data, changes=changes, edit=lambda s: s[NAME].update(meta))
    with pytest.raises(ValueError, match=token):
        spec.load_and_validate_checkpoint(tmp_path, supported_tokens=spec.RESERVED_MUST_UNDERSTAND_TOKENS)


@pytest.mark.parametrize("bad_suffix", ["trellis", "trellis_ext"])
def test_wrong_trellis_suffix(tmp_path, bad_suffix):
    data = dense()
    data[NAME + "." + bad_suffix] = data.pop(NAME + ".ext.trellis")
    write(tmp_path, data, edit=lambda s: s[NAME].update(
        quant_format="urtq1", codebook="urtq1_cubic", bits_per_weight=3,
        rotation=dict(kind="none", block_size=0, sides="none", scale_dtype="fp16")))
    with pytest.raises(ValueError, match="trellis|urtq1"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("config", [{"tie_word_embeddings": True}, {"text_config": {"tie_word_embeddings": True}}])
def test_tied_head(tmp_path, config):
    data = dense("lm_head") | {"a.embed_tokens.weight": ("BF16", [128, 128], bytes(32768))}
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        spec.load_and_validate_checkpoint(write(tmp_path, data, config=config))


def test_hooks(runtime, tmp_path):
    import torch
    import vllm_pqx

    cls = runtime.config
    vllm_pqx.register()
    vllm_pqx.register()
    assert runtime.registered == [("pqx", cls)]
    assert ("exllama" + "v3") not in sys.modules
    assert cls.get_name() == "pqx" and cls.get_min_capability() == 80
    assert cls.get_supported_act_dtypes() == [torch.half, torch.bfloat16]
    assert cls.get_config_filenames() == [QCFG]
    q = dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=2.5)
    for user in (None, "pqx"):
        assert cls.override_quantization_method(q, user, hf_config={}) == "pqx"
    assert cls.override_quantization_method(q, "awq") is None
    assert cls.override_quantization_method(dict(q, quant_method="exl3"), None) is None
    assert cls.override_quantization_method(None, None) is None
    assert cls.from_config(q).raw_qcfg["bits"] == 2.5
    with pytest.raises(ValueError, match="quant_method"):
        cls.from_config(dict(q, quant_method="exl3"))
    with pytest.raises(ValueError, match="format_version"):
        cls.from_config(dict(q, format_version="2"))
    with pytest.raises(RuntimeError):
        cls.from_config(q).get_checkpoint_weight_mapper()
    cfg0 = configured(runtime, write(tmp_path))
    mapper = cfg0.get_checkpoint_weight_mapper()
    assert type(mapper) is runtime.mapper
    assert mapper.orig_to_new_prefix == {"__pqx_pad__.": None}
    assert mapper.apply_dict({PAD: 1, "a.g_idx": 2}) == {"a.g_idx": 2}
    with pytest.raises(ValueError, match="unclaimed"):
        list((runtime.mapper() | mapper).apply([(PAD, 1), ("a.g_idx", 2)]))
    cfg0.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    assert list((runtime.mapper() | mapper).apply([(PAD, 1), ("a.g_idx", 2)])) == [("a.g_idx", 2)]
    cfg = configured(runtime, write(tmp_path))
    cfg.apply_vllm_mapper(runtime.mapper({"model.": ""}))
    renamed = NAME.removeprefix("model.")
    assert cfg.checkpoint.leaves[renamed].name == renamed
    with pytest.raises(ValueError, match="unclaimed"):
        cfg.verify_complete_consumption()
    assert isinstance(cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), renamed), runtime.method)
    cfg.verify_complete_consumption()


def test_remote(runtime):
    cfg = runtime.config.from_config(dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3))
    with pytest.raises(ValueError, match="local"):
        cfg.maybe_update_config("org/model", revision="ref")
    with pytest.raises(ValueError, match="local"):
        cfg.get_quant_method(runtime.head(), "lm_head")


def test_heads(runtime, tmp_path):
    cfg = configured(runtime, write(tmp_path, dense("lm_head"), config={"tie_word_embeddings": False}))
    assert cfg.get_quant_method(runtime.head(), "lm_head").is_lm_head
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        cfg.maybe_update_config(tmp_path, hf_config=SimpleNamespace(tie_word_embeddings=True))
    cfg = configured(runtime, write(tmp_path))
    with pytest.raises(ValueError, match="missing"):
        cfg.get_quant_method(runtime.embedding(), "embed_tokens")
    with pytest.raises(ValueError, match="missing"):
        cfg.get_quant_method(runtime.head(), "lm_head")
    with pytest.raises(ValueError, match="missing"):
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "absent_proj")
    assert cfg.get_quant_method(object(), "attention") is None
    plain = {"embed_tokens.weight": ("BF16", [128, 128], bytes(32768)),
             "lm_head.weight": ("BF16", [128, 128], bytes(32768))}
    cfg = configured(runtime, write(tmp_path, plain, config={"tie_word_embeddings": False}))
    assert cfg.get_quant_method(runtime.embedding(), "embed_tokens") is None
    assert cfg.get_quant_method(runtime.head(), "lm_head") is None
    tied = {"embed_tokens.weight": ("BF16", [128, 128], bytes(32768))}
    for nested in (False, True):
        c = {"text_config": {"tie_word_embeddings": True}} if nested else {"tie_word_embeddings": True}
        cfg = configured(runtime, write(tmp_path, tied, config=c))
        assert cfg.get_quant_method(runtime.embedding(), "embed_tokens") is None
        assert cfg.get_quant_method(runtime.head(), "lm_head") is None


def test_ring(runtime, tmp_path):
    data = {"embed_tokens.trellis": ("I16", [10, 49], bytes(980)),
            "embed_tokens.signs": ("F16", [1, 256], bytes(512))}
    cfg = configured(runtime, write(tmp_path, data))
    leaf = cfg.checkpoint.leaves["embed_tokens"]
    assert leaf.quant_format is None and leaf.is_ring_embedding
    assert cfg.get_quant_method(runtime.embedding(), "embed_tokens").spec.k == 3
    cfg.verify_complete_consumption()


def test_moe(runtime, tmp_path):
    cfg = configured(runtime, write(tmp_path))
    with pytest.raises(ValueError, match="missing"):
        cfg.get_quant_method(runtime.experts(), "mlp.experts")
    cfg = configured(runtime, write(tmp_path, {"mlp.experts.0.down_proj.weight": ("BF16", [128, 128], bytes(32768))}))
    experts = runtime.experts()
    assert cfg.get_quant_method(experts, "mlp.experts") == ("plain", experts.moe_config)
    assert "mlp.experts.routed_experts" in cfg._claimed_modules
    cfg = configured(runtime, write(tmp_path, dense("mlp.experts.0.down_proj")))
    with pytest.raises(ValueError, match="missing"):
        cfg.get_quant_method(runtime.experts(), "mlp.experts")
    assert not cfg._claimed_leaves and not cfg._claimed_modules


@pytest.mark.parametrize("qkv", [True, False])
def test_packed(runtime, tmp_path, qkv):
    names = ["q_proj", "k_proj", "v_proj"] if qkv else ["gate_proj", "up_proj"]
    prefix = "block." + ("qkv_proj" if qkv else "gate_up_proj")
    layer = runtime.linear.QKVParallelLinear() if qkv else runtime.linear.MergedColumnParallelLinear()
    data, rates = {}, [2.5, 3.5, 4][:len(names)]
    for name, rate in zip(names, rates):
        data |= dense("block." + name, rate)
    cfg = configured(runtime, write(tmp_path, data))
    assert [s.bits_per_weight for s in cfg.get_quant_method(layer, prefix).leaf_specs] == rates
    cfg.verify_complete_consumption()
    cfg = configured(runtime, write(tmp_path, dense("block." + names[0])))
    with pytest.raises(ValueError, match="missing"):
        cfg.get_quant_method(layer, prefix)
    # Mixed URTQ1 + BF16 is admitted in PQX v1.0; mixed URTQ1 + FP16 is refused.
    mixed_bf16 = dense("block." + names[0]) | {f"block.{n}.weight": ("BF16", [128, 128], bytes(32768)) for n in names[1:]}
    cfg_bf16 = configured(runtime, write(tmp_path, mixed_bf16))
    assert [s.quant_format for s in cfg_bf16.get_quant_method(layer, prefix).leaf_specs] == ["urtq1"] + ["bf16"] * (len(names) - 1)
    mixed_fp16 = dense("block." + names[0]) | {f"block.{n}.weight": ("F16", [128, 128], bytes(32768)) for n in names[1:]}
    cfg_fp16 = configured(runtime, write(tmp_path, mixed_fp16))
    with pytest.raises(ValueError, match="mixed"):
        cfg_fp16.get_quant_method(layer, prefix)


def test_aux(runtime, tmp_path, monkeypatch):
    from vllm_pqx import stacked_linear as stacked
    monkeypatch.setattr(stacked, "_REGISTRY", {})
    desc = stacked.StackedLinearSpec(("q_proj", "k_proj", "v_proj", "aux.extra_proj"),
                                     ("column", "kv", "kv", "replicated"), shard_id_map={"extra": 3})
    stacked.register_stacked_linear("FakeQKVAuxLinear", desc)
    data = {}
    for part in ("q_proj", "k_proj", "v_proj", "aux.extra_proj"):
        data |= dense("a." + part)
    cfg = configured(runtime, write(tmp_path, data))
    method = cfg.get_quant_method(runtime.aux(), "a.qkv_proj")
    assert method.leaf_specs[3].name == "a.aux.extra_proj"
    assert method.partition_modes == desc.partition_modes and method.shard_id_map["extra"] == 3


def external_table(tmp_path):
    ple(tmp_path)


def test_unbound_sidecar(runtime, tmp_path):
    external_table(tmp_path)
    with pytest.raises(NotImplementedError, match="^... sidecar requires an explicit embedding binding$"):
        configured(runtime, tmp_path)


@pytest.mark.parametrize("case", ["metadata", "dtype", "bytes", "rotation",
                                  "logical", "shape", "padding", "tile_words", "bad_bias"])
def test_malformed_descriptors(tmp_path, case):
    data, options, meta, tokens = dense(), {}, {}, ()
    if case == "metadata":
        options["shard_alignment"] = None
    elif case == "dtype":
        data = {"embed_tokens.weight": ("F8_E4M3", [128], bytes(128))}
    elif case == "bytes":
        data = {"embed_tokens.weight": ("I8", [128], bytes(128))}
    elif case == "rotation":
        meta["rotation"] = []
    elif case == "logical":
        meta["logical_shape"] = [129, 128]
    elif case == "shape":
        data[NAME + ".ext.trellis"] = ("I16", [8, 8, 48, 1], bytes(6144))
    elif case == "padding":
        data[PAD] = ("U8", [1], b"x")
        tokens = ("pad_tensors",)
    elif case == "tile_words":
        meta["tile_words"] = 2
    elif case == "bad_bias":
        data = {"norm.weight": ("F16", [128], bytes(256)), "norm.bias": ("F16", [64], bytes(128))}
    write(tmp_path, data, index=True, tokens=tokens, changes=options,
          edit=lambda s: next(iter(s.values())).update(meta))
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(tmp_path)


def test_reject_dropped_bias(runtime, tmp_path):
    cfg = configured(runtime, write(tmp_path, dense() | {NAME + ".bias": ("F16", [128], bytes(256))}))
    layer = runtime.linear.ColumnParallelLinear()
    layer.has_bias = False
    with pytest.raises(ValueError, match="bias"):
        cfg.get_quant_method(layer, NAME)


def test_verify_plain_renames(runtime, tmp_path):
    import torch

    cfg = configured(runtime, write(tmp_path, {"old.norm.weight": ("F16", [128], bytes(256))}))
    cfg.apply_vllm_mapper(runtime.mapper({"old.": ""}))
    with pytest.raises(ValueError, match="norm"):
        cfg.verify_complete_consumption(torch.nn.Module())
    model = torch.nn.Module()
    model.norm = torch.nn.LayerNorm(128, bias=False)
    cfg.verify_complete_consumption(model)
    model.extra = torch.nn.LayerNorm(128, bias=False)
    with pytest.raises(ValueError, match="extra.weight"):
        cfg.verify_complete_consumption(model)


def test_verify_bidirectional_packed_and_tied(runtime, tmp_path):
    import torch

    data = {"embed_tokens.weight": ("BF16", [128, 128], bytes(32768))}
    for part in ("q_proj", "k_proj", "v_proj"):
        data[f"block.{part}.weight"] = ("BF16", [128, 128], bytes(32768))
    cfg = configured(runtime, write(tmp_path, data, config={"tie_word_embeddings": True}))
    qkv = runtime.linear.QKVParallelLinear()
    assert isinstance(cfg.get_quant_method(qkv, "block.qkv_proj"), runtime.linear.UnquantizedLinearMethod)
    assert cfg.get_quant_method(runtime.embedding(), "embed_tokens") is None
    assert cfg.get_quant_method(runtime.head(), "lm_head") is None
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(128, 128, bias=False)
    model.embed_tokens = torch.nn.Linear(128, 128, bias=False)
    model.block = torch.nn.Module()
    model.block.qkv_proj = torch.nn.Linear(128, 384, bias=False)
    with pytest.raises(ValueError, match="lm_head.weight"):
        cfg.verify_complete_consumption(model)
    # Tied head passes even when registered before embed_tokens.
    model.lm_head.weight = model.embed_tokens.weight
    cfg.verify_complete_consumption(model)


def test_valid_shards(tmp_path):
    data = dense()
    write(tmp_path, data, index=True)
    key = NAME + ".su"
    shard(tmp_path / "scale.safetensors", {key: data.pop(key)})
    shard(tmp_path / MODEL, data)
    change(tmp_path / INDEX, lambda index: index["weight_map"].update({key: "scale.safetensors"}))
    assert spec.load_and_validate_checkpoint(tmp_path).physical_non_pad_keys == set(dense())


@pytest.mark.parametrize("nested", [True, False])
def test_head_only_refuses_tied_config(tmp_path, nested):
    config = dict(tie_word_embeddings=True)
    write(tmp_path, dense("lm_head"), config={"text_config": config} if nested else config)
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("fmt", ["pqx_ngram_trellis", "exl3_ngram_trellis"])
@pytest.mark.parametrize("split", [True, False])
def test_ple_bijection(tmp_path, fmt, split):
    data = ple(tmp_path, fmt=fmt, split=split)
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert ck.has_ngram_sidecar and ck.leaves["ple"].is_ple_sidecar
    assert ck.physical_non_pad_keys == dense().keys() | data.keys()


@pytest.mark.parametrize("field,value", [("K", "3"), ("row_dim", "64"), ("source", "private"),
                                         ("rows", "4"), ("shard_rows", "2")])
def test_ple_metadata(tmp_path, field, value):
    ple(tmp_path, update={field: value})
    with pytest.raises(ValueError, match="PLE|ple"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("case", ["unlisted", "missing", "model", "weight", "overlap", "total", "stray"])
def test_ple_locations(tmp_path, case):
    def edit(storage):
        stored = storage["ple"]["stored_tensors"]
        if case == "unlisted":
            del stored["ple.head_bias"]
        if case == "missing":
            stored["ple.shard_2.trellis"] = stored["ple.shard_0.trellis"]

    data = ple(tmp_path, misplaced=case == "model", edit=edit)
    if case == "weight":
        shard(tmp_path / spec.SIDECAR_NGRAM, {"ple.weight": ("BF16", [2, 32], bytes(128))})
    if case == "overlap":
        write(tmp_path, dense() | {"ple.head_bias": data["ple.head_bias"]}, index=True)
    if case == "total":
        change(tmp_path / INDEX, lambda obj: obj["metadata"].update(total_size=99999))
    if case == "stray":
        shard(tmp_path / "stray.safetensors", dense())
    with pytest.raises(ValueError, match="ple|PLE|metadata|sidecar|total_size|stray"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("k", [3, 2.5, 6.5])
def test_pqx_trellis(runtime, tmp_path, k):
    from vllm_pqx import ops

    write(tmp_path, dense(k=k))
    cfg = configured(runtime, tmp_path)
    leaf = cfg.checkpoint.leaves[NAME]
    assert leaf.quant_format == "urtq1" and leaf.plan.k2 == int(2 * k)
    assert ops.wire_kinds(leaf)["urtq1_trellis"] == "trellis"
    with pytest.raises(ValueError, match="unclaimed"):
        cfg.verify_complete_consumption()
    mapper = cfg.get_checkpoint_weight_mapper()
    combined = runtime.mapper() | mapper
    with pytest.raises(ValueError, match="unclaimed"):
        list(combined.apply([(NAME + ".ext.trellis", 1)]))
    cfg.apply_vllm_mapper(runtime.mapper({"model.": ""}))
    assert leaf.raw_name == NAME and leaf.name == NAME.removeprefix("model.")
    assert isinstance(cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), leaf.name), runtime.method)
    assert list(combined.apply([(NAME + ".ext.trellis", 1)])) == [(NAME + ".urtq1_trellis", 1)]
    with pytest.raises(ValueError, match="unvalidated"):
        list(combined.apply([("other.ext.trellis", 1)]))
    cfg.verify_complete_consumption()


@pytest.mark.parametrize("proj", ["foo", "gate_proj.linear"])
def test_bad_expert_role(tmp_path, proj):
    with pytest.raises(ValueError, match="expert"):
        spec.load_and_validate_checkpoint(write(tmp_path, dense("experts.0." + proj)))


@pytest.mark.parametrize("quantized", [False, True])
def test_explicit_untied(tmp_path, quantized):
    data = dense("lm_head") if quantized else {
        "lm_head.weight": ("BF16", [2, 128], bytes(512)), "embed_tokens.weight": ("BF16", [2, 128], bytes(512))}
    untied = {"tie_word_embeddings": False}
    for cfg in ({}, dict(untied, text_config={}), {"text_config": untied}):
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            spec.load_and_validate_checkpoint(write(tmp_path, data, config=cfg))
    write(tmp_path, data, config=dict(untied, text_config=untied))
    assert not spec.load_and_validate_checkpoint(tmp_path).tie_word_embeddings
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        spec.load_and_validate_checkpoint(tmp_path, {"text_config": {"tie_word_embeddings": True}})


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_json_constants(tmp_path, constant):
    write(tmp_path, changes={"bits": float(constant)})
    with pytest.raises(ValueError, match=constant):
        spec.load_and_validate_checkpoint(tmp_path)


def test_alignment(tmp_path):
    write(tmp_path, changes={"shard_alignment": {"header_align_bytes": 4096}})
    with pytest.raises(ValueError, match="header_align"):
        spec.load_and_validate_checkpoint(tmp_path)
    path = tmp_path / MODEL
    raw = path.read_bytes()
    end = 8 + struct.unpack("<Q", raw[:8])[0]
    path.write_bytes(struct.pack("<Q", 4088) + raw[8:end].ljust(4088) + raw[end:])
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].bits_per_weight == 3


@pytest.mark.parametrize("raw,match", [
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3, avg_bits=3), "avg_bits"),
    (dict(quant_method="exl3", format_version="1.0", compat_profile="pqx-1.0", bits=3), "quant_method"),
    (dict(quant_method="pqx", compat_profile="pqx-1.0", bits=3), "format_version"),
    (dict(quant_method="pqx", format_version="1.0", bits=3), "compat_profile"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, compat_profile="extended"), "compat_profile"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3,
          shard_alignment=dict(header_align_bytes=128)), "header_align"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3,
          shard_alignment=dict(tensor_align_bytes=128)), "tensor_align"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3,
          shard_alignment=dict(tensor_ordering="other")), "tensor_ordering"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3, codebook="mul1"), "codebook"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3, codebook="rtq2"), "codebook"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3,
          must_understand=["urtq1", "urtq1"]), "duplicate"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3,
          must_understand=["rtq1"]), "unknown"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3,
          rotation_defaults={"exl3": {"sides": "in_only"}}), "rotation_defaults"),
    (dict(quant_method="pqx", format_version="1.0", compat_profile="pqx-1.0", bits=3,
          rotation_defaults={"native": {"sides": "out_only"}}), "rotation"),
])
def test_config_rules(raw, match):
    with pytest.raises(ValueError, match=match):
        spec.validate_raw_quant_config(raw)


def test_unsupported_must_understand_token():
    with pytest.raises(ValueError, match="unsupported"):
        spec_ext.validate_extended_tokens(["urtq1"], (), (), spec_ext.COMPAT_PQX)


def test_pqx_missing_format_version_not_inferred(tmp_path):
    tensors = dense("experts.0.gate_proj", 2) | dense("experts.1.gate_proj", 3)
    write(tmp_path, tensors, tokens=("per_expert_mixed_k",))
    change(tmp_path / "config.json", lambda c: c["quantization_config"].pop("format_version"))
    change(tmp_path / QCFG, lambda q: (q.pop("format_version"), q.pop("tensor_storage")))
    with pytest.raises(ValueError, match="format_version"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("suffix", ["ext.trellis", "ext.weight", "ext.weight_packed", "shard_12.trellis"])
def test_suffixes(suffix):
    from vllm_pqx import spec_ext as wire

    key = "model.proj." + suffix
    assert wire.split_tensor_key(key) == ("model.proj", suffix)
    assert wire.extract_leaf_suffix("model.proj", key) == suffix
    for bad in ("ext", "m.ext", ""):
        with pytest.raises(ValueError):
            wire.extract_leaf_suffix(bad, bad + "." + suffix)
    for bad in ("no_dot", ".weight", "ext.weight", "model.ext.unknown", "model."):
        with pytest.raises(ValueError):
            wire.split_tensor_key(bad)
    for bad in ("model.proj.foo.weight", "model.other.weight"):
        with pytest.raises(ValueError):
            wire.extract_leaf_suffix("model.proj", bad)


def test_stacked_entry_point(runtime, monkeypatch):
    from importlib import metadata
    from vllm_pqx import stacked_linear as stacked

    monkeypatch.setattr(stacked, "_REGISTRY", {})
    monkeypatch.setattr(stacked, "_EP_LOADED", False)
    desc = stacked.StackedLinearSpec(("a",), ("row",))
    calls = []

    def discover(group):
        calls.append(group)
        return [SimpleNamespace(name="FakeQKVAuxLinear", load=lambda: lambda: desc)]

    monkeypatch.setattr(metadata, "entry_points", discover)

    class Derived(runtime.aux):
        pass

    layer = Derived()
    layer.pqx_stacked_spec = stacked.StackedLinearSpec(("x",), ("column",))
    assert stacked.lookup_stacked_linear(layer) is layer.pqx_stacked_spec and not calls
    del layer.pqx_stacked_spec
    assert stacked.lookup_stacked_linear(layer) is stacked.lookup_stacked_linear(layer) is desc
    assert calls == ["vllm_pqx.stacked_linears"]


@pytest.mark.parametrize("kind", ["embed", "ple"])
def test_ring_declaration_matches_storage(tmp_path, kind):
    def invalid(storage):
        name = "ple" if kind == "ple" else "embed_tokens"
        storage[name].update(quant_format="mul1_ring", ring_kind="embed" if kind == "ple" else "ple")

    if kind == "ple":
        ple(tmp_path, edit=invalid)
    else:
        data = {"embed_tokens.trellis": ("I16", [2, 17], bytes(68)),
                "embed_tokens.signs": ("F16", [1, 256], bytes(512))}
        write(tmp_path, data, edit=invalid)
    with pytest.raises(ValueError, match="ring_kind"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("name", ["leaf", "ext", "model.ext"])
def test_reserved_leaf_and_unknown_suffix(tmp_path, name):
    data = {name + ".weight": ("F16", [1], bytes(2))}
    if name == "leaf":
        data = {name + ".other.weight": ("F16", [1], bytes(2))}

    def edit(storage):
        descriptor, = storage.values()
        storage.clear()
        storage[name] = descriptor

    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, data, edit=edit))


def test_full_key_rename(runtime, tmp_path):
    data = dense("head") | dense("model.backbone.part_abc")
    cfg = configured(runtime, write(tmp_path, data))
    mapper = runtime.mapper({"head.": "model.head.", "model.backbone.": "backbone.model.", "ignore.": None},
                            weights_transforms=[lambda weights: ()])
    cfg.apply_vllm_mapper(mapper)
    assert cfg.checkpoint.leaves.keys() == {"model.head", "backbone.model.part_abc"}
    assert not cfg.native._mappers[0].weights_transforms
    cfg.apply_vllm_mapper(runtime.mapper({"backbone.": "outer."}, {".part_abc.": ".alias."}))
    leaf = cfg.checkpoint.leaves["outer.model.alias"]
    assert leaf.name == "outer.model.alias" and leaf.raw_name == "model.backbone.part_abc"
    assert cfg.checkpoint.leaves["model.head"].raw_name == "head"
    for name in cfg.checkpoint.leaves:
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), name)
    key = leaf.raw_name + ".ext.trellis"
    assert list(cfg.get_checkpoint_weight_mapper().apply([(key, 1)])) == [(leaf.raw_name + ".urtq1_trellis", 1)]


def test_reject_partial_rename(runtime, tmp_path):
    ck = spec.load_and_validate_checkpoint(write(tmp_path, dense("drop") | dense("keep")))
    for rule in ({"drop.": None}, {"drop.": "keep."}, {"drop.su": "a.su"},
                 {"drop.su": "drop.sv"}, {"drop.su": "drop.svh"}, {"drop.": ""}):
        with pytest.raises(ValueError):
            ck.apply_rename_mapper(runtime.mapper(rule))
        assert all(k == v.name == v.raw_name for k, v in ck.leaves.items())


def test_typed_auxiliary_group(runtime, tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "_AUXILIARY_GROUPS", {})
    vector = spec.AuxiliaryTensorSpec("torch.bfloat16", (32,))
    assert vector.dtypes == ("BF16",)
    group = spec.AuxiliaryGroupSpec("unit", {"aux_a": vector, "aux_b": vector})
    data = {f"unit.{k}": ("BF16", [32], bytes(64)) for k in group.tensors}
    write(tmp_path, data)
    with pytest.raises(ValueError, match="unexpected"):
        spec.load_and_validate_checkpoint(tmp_path)
    ck = spec.load_and_validate_checkpoint(tmp_path, auxiliary_groups=[group])
    assert ck.leaves["unit"].stored_tensors.keys() == data.keys()
    with pytest.raises(ValueError, match="duplicate"):
        spec.load_and_validate_checkpoint(tmp_path, auxiliary_groups=[group, group])
    cfg = runtime.config({})
    cfg.add_auxiliary_group(group)
    cfg.maybe_update_config(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        cfg.add_auxiliary_group(group)
    for suffix in ("weight", "urtq1", "ext.trellis", "weight_scale", "", "a.b"):
        with pytest.raises(ValueError):
            spec.AuxiliaryGroupSpec("unit", {suffix: vector})
    for tag, shape in (("bad", (1,)), ("I64", (True,)), ("F32", (0,))):
        with pytest.raises(ValueError):
            spec.AuxiliaryTensorSpec(tag, shape)
    for bad in ({"unit.aux_a": data["unit.aux_a"]}, data | {"unit.aux_c": data["unit.aux_a"]},
                data | {"unit.aux_a": ("F16", [32], bytes(64))},
                data | {"unit.aux_a": ("BF16", [16], bytes(32))},
                data | {"unit.urtq1": dense("unit")["unit.urtq1"]}, dense("other")):
        with pytest.raises(ValueError, match="unit"):
            spec.load_and_validate_checkpoint(write(tmp_path, bad), auxiliary_groups=[group])
    with pytest.raises(ValueError, match="unit"):
        cfg.maybe_update_config(write(tmp_path, data, edit=lambda s: s["unit"].update(quant_format="urtq1")))
    spec.register_auxiliary_group(group)
    with pytest.raises(ValueError, match="duplicate"):
        spec.register_auxiliary_group(group)
    spec.load_and_validate_checkpoint(write(tmp_path, dense("other")))
    configured(runtime, write(tmp_path, data))
    with pytest.raises(ValueError, match="duplicate"):
        cfg.maybe_update_config(tmp_path)


def test_external_table_binding(runtime, tmp_path, monkeypatch):
    import torch
    from importlib import metadata
    from vllm_pqx.config import SidecarBinding, register_sidecar_binding

    external_table(tmp_path)
    ck = spec.load_and_validate_checkpoint(tmp_path)
    owner = ck.sidecar_spec.prefix
    keys = frozenset(ck.leaves[owner].stored_tensors)
    binding = SidecarBinding(owner, keys)
    cfg = runtime.config({})
    for bad in (SidecarBinding("other", keys), SidecarBinding(owner, keys | {"extra"})):
        cfg.set_sidecar_binding(bad)
        with pytest.raises(ValueError):
            cfg.maybe_update_config(tmp_path)

    def resolve(path, header):
        assert Path(path) == tmp_path and header == ck.sidecar_spec
        return binding

    register_sidecar_binding("table", resolve)
    cfg = configured(runtime, tmp_path)
    cfg.apply_vllm_mapper(runtime.mapper({owner + ".": "table."}))
    assert cfg.checkpoint.leaves["table"].raw_name == owner
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg.verify_complete_consumption()
    model = torch.nn.Module()
    with pytest.raises(ValueError, match="was not bound"):
        cfg.verify_complete_consumption(model)
    for name, bad in ((owner, keys), ("table", keys | {"extra"}), ("table", keys - {min(keys)})):
        with pytest.raises(ValueError):
            cfg.mark_sidecar_bound(name, bad)
    cfg.mark_sidecar_bound("table", keys)
    cfg.verify_complete_consumption(model)
    model.table = torch.nn.Module()
    model.table.head_bias = torch.nn.Parameter(torch.zeros(1, 32))
    cfg.verify_complete_consumption(model)
    del model.table
    with pytest.raises(ValueError):
        cfg.mark_sidecar_bound("table", keys)
    cfg.maybe_update_config(tmp_path)
    assert not cfg._sidecar_bound
    entry = SimpleNamespace(name="other", load=lambda: resolve)
    monkeypatch.setattr(metadata, "entry_points",
                        lambda group: [entry] if group == "vllm_pqx.sidecar_bindings" else [])
    with pytest.raises(ValueError, match="ambiguous"):
        configured(runtime, tmp_path)
    cfg.set_sidecar_binding(binding)
    cfg.maybe_update_config(tmp_path)
    cfg.mark_sidecar_bound(owner, keys)
    cfg.exclude_leaves([NAME], reason="not used")
    cfg.verify_complete_consumption(model, require_writes=True)


def test_excluded_raw_keys(runtime, tmp_path):
    cfg = configured(runtime, write(tmp_path))
    with pytest.raises(ValueError, match="missing"):
        cfg.exclude_leaves([NAME, "missing"], reason="unused")
    assert not cfg._excluded_keys and not cfg._excluded_leaves
    cfg.exclude_leaves([NAME], reason="unused")
    cfg.apply_vllm_mapper(runtime.mapper({"model.": "mapped."}))
    assert cfg._excluded_keys == dense().keys()
    cfg.verify_complete_consumption(require_writes=True)
    key = NAME + ".urtq1"
    cfg.record_write(key, "mapped.urtq1")
    with pytest.raises(ValueError, match="excluded") as error:
        cfg.verify_complete_consumption()
    assert key in str(error.value)
    cfg.maybe_update_config(tmp_path)
    assert not cfg._excluded_keys and not cfg._excluded_written


def test_explicit_consumption(runtime, tmp_path):
    import torch

    plain = ("BF16", [2], bytes(4))
    keys = ("raw_a.weight", "raw_b.weight")
    data = dict.fromkeys((*keys, "buf_a.weight", "ignore.weight"), plain) | dense("head")
    cfg = configured(runtime, write(tmp_path, data))
    model = torch.nn.Module()
    for names, reason in (([], "unused"), (["ignore"], " "), (["bad"], "unused"), (["ig*"], "unused")):
        with pytest.raises(ValueError):
            cfg.exclude_leaves(names, reason=reason)
    cfg.exclude_leaves(["ignore"], reason="unused")
    for raw, target in (("", "dest"), ("a", "  "), (None, "dest")):
        with pytest.raises(ValueError):
            cfg.record_write(raw, target)
    with pytest.raises(ValueError):
        cfg.exclude_leaves(["ignore"], reason="other")
    cfg.apply_vllm_mapper(runtime.mapper({"ignore.": "unused."}))
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "head")
    with pytest.raises(ValueError):
        cfg.exclude_leaves(["head"], reason="unused")
    for bad in ([], ["missing"], ["head.su"]):
        with pytest.raises(ValueError):
            cfg.register_stacked_raw("stacked_raw", bad)
    cfg.register_stacked_raw("stacked_raw", keys)
    with pytest.raises(ValueError):
        cfg.register_stacked_raw("other", keys[:1])
    with pytest.raises(ValueError):
        cfg.register_buffer_destinations(["missing"])
    cfg.register_buffer_destinations(["buf_a"])
    cfg.verify_complete_consumption()
    with pytest.raises(ValueError, match="stacked_raw"):
        cfg.verify_complete_consumption(model)
    model.stacked_raw = torch.nn.Parameter(torch.zeros(3, 2))
    model.buf_a = torch.nn.Module()
    with pytest.raises(ValueError, match="buf_a"):
        cfg.verify_complete_consumption(model)
    model.buf_a.register_buffer("weight", torch.ones(2))
    model.shared = model.stacked_raw
    cfg.verify_complete_consumption(model)
    model.stray = torch.nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="stray"):
        cfg.verify_complete_consumption(model)
    del model.stray
    for key in keys:
        cfg.record_write(key, "stacked_raw")
    cfg.record_write("buf_a.weight", "buf_a.weight")
    with pytest.raises(ValueError, match="duplicate"):
        cfg.record_write(keys[0], "other")
    with pytest.raises(ValueError, match="head"):
        cfg.verify_complete_consumption(model, require_writes=True)
    for key in dense("head"):
        cfg.record_write(key, key)
    cfg.verify_complete_consumption(model, require_writes=True)
    cfg.record_write("ignore.weight", "unused.weight")
    with pytest.raises(ValueError, match="ignore"):
        cfg.verify_complete_consumption(model)
    cfg.maybe_update_config(tmp_path)
    assert not cfg.written_keys
    cfg.exclude_leaves(["head"], reason="unused")
    cfg.verify_complete_consumption()
    with pytest.raises(ValueError, match="head"):
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "head")
        cfg.verify_complete_consumption()
    cfg.maybe_update_config(tmp_path)
    cfg.exclude_leaves(["head"], reason="unused")
    cfg.record_write("unknown", "unknown")
    with pytest.raises(ValueError, match="unknown"):
        cfg.verify_complete_consumption(require_writes=True)


def test_mapped_child_buffer(runtime, tmp_path):
    import torch

    key = "model.backbone.old.weight"
    cfg = configured(runtime, write(tmp_path, {key: ("F16", [2], bytes(4))}))
    cfg.apply_vllm_mapper(runtime.mapper({"model.backbone.": "backbone.model."}))
    model = torch.nn.Module()
    child = model.backbone = torch.nn.Module()
    child.hf_to_vllm_mapper = runtime.mapper({"model.old.": "new."})
    child.new = torch.nn.Module()
    child.new.register_buffer("weight", torch.ones(2))
    with pytest.raises(ValueError):
        cfg.verify_complete_consumption(model)
    cfg.register_buffer_destinations([key])
    cfg.record_write(key, "backbone.new.weight")
    cfg.verify_complete_consumption(model, require_writes=True)


def test_sidecar_rejects_auxiliary_group(tmp_path):
    external_table(tmp_path)
    owner = spec.load_and_validate_checkpoint(tmp_path).sidecar_spec.prefix
    aux = spec.AuxiliaryGroupSpec(owner, {"aux_a": spec.AuxiliaryTensorSpec("BF16", (2,))})
    with pytest.raises(ValueError, match="overlaps sidecar"):
        spec.load_and_validate_checkpoint(tmp_path, auxiliary_groups=[aux])


@pytest.mark.parametrize("method", ["exclude", "stacked", "buffer", "verify"])
def test_destination_methods_require_checkpoint(runtime, method):
    cfg = runtime.config({})
    calls = {
        "exclude": lambda: cfg.exclude_leaves(["ignore"], reason="unused"),
        "stacked": lambda: cfg.register_stacked_raw("stacked_raw", ["raw_a.weight"]),
        "buffer": lambda: cfg.register_buffer_destinations(["buf_a"]),
        "verify": cfg.verify_complete_consumption,
    }
    with pytest.raises(ValueError, match="local checkpoint"):
        calls[method]()


def test_stacked_raw_rejects_synthetic_padding(runtime, tmp_path):
    cfg = configured(runtime, write(tmp_path, {"raw_a.weight": ("BF16", [2], bytes(4))}))
    with pytest.raises(TypeError):
        cfg.register_stacked_raw("stacked_raw", ["raw_a.weight"], synthetic_padding=True)


@pytest.mark.parametrize("setup,register,target", [
    ("claim", "stacked", ["raw_a.weight"]),
    ("claim", "buffer", ["raw_a"]),
    ("write", "stacked", ["raw_b.weight"]),
    ("write", "buffer", ["raw_b.weight"]),
])
def test_destinations_reject_claimed_and_written(runtime, tmp_path, setup, register, target):
    plain = ("BF16", [2], bytes(4))
    cfg = configured(runtime, write(tmp_path, {"raw_a.weight": plain, "raw_b.weight": plain}))
    if setup == "claim":
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "raw_a")
    else:
        cfg.record_write("raw_b.weight", "raw_b.weight")
    with pytest.raises(ValueError, match=r"raw_[ab]\.weight"):
        if register == "stacked":
            cfg.register_stacked_raw("stacked_raw", target)
        else:
            cfg.register_buffer_destinations(target)


def fake_orjson(calls):
    """Stand in for orjson.loads: UTF-8 only, NaN and Infinity refused, and, as orjson can, an integer
    beyond 64 bits read as a float."""
    def loads(data):
        calls.append(data)
        text = data if isinstance(data, str) else bytes(data).decode("utf-8")
        return json.loads(text, parse_constant=spec_ext._reject_constant,
                          parse_int=lambda s: int(s) if -2**63 <= int(s) < 2**64 else float(s))
    return loads


@pytest.fixture(params=["json", "orjson"])
def fast_json(request, monkeypatch):
    calls = []
    monkeypatch.setattr(spec_ext, "_ORJSON", fake_orjson(calls) if request.param == "orjson" else None)
    return calls


@pytest.mark.parametrize("text,match", [
    ('{"a": 1, "b": 2, "b": 3}', "duplicate key b"),
    ('{"a": {"x": 1, "y": {"z": 1, "z": 2}}}', "duplicate key z"),
    ('{"a": [1, {"k": 1, "k": 2}]}', "duplicate key k"),
    ('{"t": "a:b", "a": 1, "a": "c:d"}', "duplicate key a"),
    ('{"k:k": 1, "k:k": 2}', "duplicate key k:k"),
    ('{"x": {"a": 1, "a": 2}, "b": NaN}', "duplicate key a"),
    ('[{"a": 1, "a": 2}]', "duplicate key a"),
    ('{"a": {"b": NaN}}', "invalid JSON constant NaN"),
    ('{"a": [Infinity]}', "invalid JSON constant Infinity"),
    ('{"a": -Infinity}', "invalid JSON constant -Infinity"),
    ('[1, 2]', "invalid JSON object"),
])
@pytest.mark.parametrize("encode", ["str", "utf-8", "utf-16"])
def test_json_strict_errors(fast_json, text, match, encode):
    data = text if encode == "str" else text.encode(encode)
    with pytest.raises(ValueError, match=f"^{match}$"):
        spec_ext._json(data)


@pytest.mark.parametrize("text", ['{"a": 1,', '{"a" 1}', '{"a": 1} x'])
def test_json_malformed(fast_json, text):
    with pytest.raises(json.JSONDecodeError) as fast:
        spec_ext._json(text)
    with pytest.raises(json.JSONDecodeError) as strict:
        json.loads(text, object_pairs_hook=spec_ext._unique)
    assert str(fast.value) == str(strict.value)


def test_json_colons_in_strings(fast_json, monkeypatch):
    unique, strict = spec_ext._unique, []
    monkeypatch.setattr(spec_ext, "_unique", lambda pairs: strict.append(pairs) or unique(pairs))
    text = ('{"t": "2026-12-19T12:00:00Z", "u": "a:b:c", "n": {"k:k": [":", {"x": "::"}]}, '
            '"v": [1, 2.5, -3, 18446744073709551615]}')
    for data in (text, text.encode(), bytearray(text.encode())):
        assert spec_ext._json(data) == json.loads(text)
    assert not strict and len(fast_json) in (0, 3)
    for data in ('{"e": "\\u003a", "f": "a:b"}', '{"e": "\\u003A:"}', text.encode("utf-16")):
        assert spec_ext._json(data) == json.loads(data)
        assert strict
        strict.clear()


def test_json_large_integers(fast_json):
    text = '{"a": 18446744073709551616, "b": -9223372036854775809, "c": [1e300]}'
    obj = spec_ext._json(text)
    assert obj == json.loads(text) and type(obj["a"]) is int and type(obj["b"]) is int


@pytest.mark.parametrize("encode", ["str", "utf-8"])
def test_json_duplicate_before_deep_nesting(fast_json, encode):
    depth = sys.getrecursionlimit() + 50
    while depth <= 1 << 20:
        deep = "[" * depth + "]" * depth
        try:
            json.loads(deep)
        except RecursionError:
            break
        depth *= 2
    else:
        pytest.fail("json.loads did not hit RecursionError")
    dup = '{"a": {"k": 1, "k": 2}, "b": ' + deep + "}"
    only_deep = '{"b": ' + deep + "}"
    if encode != "str":
        dup, only_deep = dup.encode(encode), only_deep.encode(encode)
    with pytest.raises(ValueError, match=r"^duplicate key k$"):
        spec_ext._json(dup)
    with pytest.raises(RecursionError):
        spec_ext._json(only_deep)


def test_valid_shape():
    assert spec_ext.valid_shape([]) and spec_ext.valid_shape([0, 3])
    for bad in ((1, 2), [1, -1], [1, True], [1.0], None, "12"):
        assert not spec_ext.valid_shape(bad)


@pytest.mark.parametrize("shape", [[], [6], [2, 3], [1, 2, 3], [1, 1, 2, 3]])
def test_header_byte_width_by_rank(tmp_path, shape):
    path = tmp_path / MODEL
    n_bytes = 2 * math.prod(shape)
    shard(path, {"t.x": ("F16", shape, bytes(n_bytes))})
    with path.open("rb") as file:
        assert spec_ext.read_header(file)[1] == {"t.x": dict(dtype="F16", shape=shape, n_bytes=n_bytes)}
    shard(path, {"t.x": ("F16", shape, bytes(n_bytes + 2))})
    with path.open("rb") as file, pytest.raises(ValueError, match=r"^t\.x non-contiguous offsets or byte width$"):
        spec_ext.read_header(file)


@pytest.mark.parametrize("default", [spec_ext.DEFAULT_TRELLIS_ROTATION, spec_ext.DEFAULT_NATIVE_ROTATION])
def test_default_rotation_tokens(default):
    tokens = spec_ext.rotation_tokens("x", dict(default), default)
    assert tokens == set()
    tokens.add("custom_rotation")
    assert spec_ext.rotation_tokens("x", dict(default), default) == set()
    for bad in (128.0, 0.0, False, True):
        with pytest.raises(ValueError, match="block_size"):
            spec_ext.rotation_tokens("x", dict(default, block_size=bad), default)
    with pytest.raises(ValueError, match="rotation keys"):
        spec_ext.rotation_tokens("x", MappingProxyType(dict(default)), default)


def multi_shard(root, count=3):
    """Write count indexed shards m<i>.safetensors, each with one dense leaf layer<i>."""
    data = {f"m{i}.safetensors": dense(f"layer{i}") for i in range(count)}
    sizes = {name: shard(root / name, tensors) for name, tensors in data.items()}
    (root / INDEX).write_text(json.dumps(dict(metadata=dict(total_size=sum(sizes.values())),
                                              weight_map={k: name for name, t in data.items() for k in t})))
    return data, sizes


def test_parallel_shards(tmp_path, monkeypatch):
    data, sizes = multi_shard(tmp_path)
    calls, read = [], spec._read_shard
    monkeypatch.setattr(spec, "_read_shard", lambda path, **kw: calls.append((path.name, kw)) or read(path, **kw))
    tensors, _, pads, locations = spec._physical(tmp_path, {"compat_profile": spec.COMPAT_PQX})
    assert sorted(calls) == [(name, {"parallel_markers": False, "release": None}) for name in data]
    assert not pads and list(tensors) == [k for t in data.values() for k in t]
    for i, (name, t) in enumerate(data.items()):
        stored = descriptors(t)[f"layer{i}"]["stored_tensors"]
        offset = (tmp_path / name).stat().st_size - sizes[name]
        for key, desc in stored.items():
            assert tensors[key] == desc and locations[key] == (tmp_path / name, offset)
            offset += desc["n_bytes"]
    one = tmp_path / "one"
    one.mkdir()
    calls.clear()
    spec._physical(write(one), {"compat_profile": spec.COMPAT_PQX})
    assert calls == [(MODEL, {"parallel_markers": True, "release": None})]


def test_parallel_shard_errors_keep_serial_order(tmp_path, monkeypatch):
    multi_shard(tmp_path)
    for name in ("m1.safetensors", "m2.safetensors"):
        raw = bytearray((tmp_path / name).read_bytes())
        raw[-1] ^= 0xFF  # The last tensor of each shard is its urtq1 marker.
        (tmp_path / name).write_bytes(bytes(raw))
    finished, read = threading.Event(), spec._read_shard

    def ordered(path, **kw):
        if path.name == "m1.safetensors":
            assert finished.wait(60), "shard reads did not overlap"
        try:
            return read(path, **kw)
        finally:
            if path.name == "m2.safetensors":
                finished.set()

    monkeypatch.setattr(spec, "_read_shard", ordered)
    with pytest.raises(ValueError, match=r"^layer1\.urtq1 invalid marker$"):
        spec._physical(tmp_path, {"compat_profile": spec.COMPAT_PQX})
    assert finished.is_set()


def scan_experts(leaves, prefix):
    """The expert group rule, as a scan of every leaf."""
    return {n: s for n, s in leaves.items() if n.startswith(prefix + ".") and (
        prefix.rsplit(".", 1)[-1] == "experts" or n[len(prefix) + 1:].split(".")[0].isdigit())}


def test_expert_index(runtime, tmp_path):
    names = ["model.layers.0.mlp.experts.0.gate_proj", "model.layers.0.mlp.experts.1.gate_proj",
             "model.layers.0.mlp.experts.shared.up_proj", "model.layers.1.moe.3.down_proj",
             "model.layers.1.moe.3x.down_proj", "model.layers.10.mlp.experts.0.gate_proj",
             "experts.0.w1", "model.layers.0.self_attn.q_proj"]
    data = {}
    for name in names:
        data |= dense(name)
    cfg = configured(runtime, write(tmp_path, data))

    def check():
        leaves = cfg.checkpoint.leaves
        prefixes = {n[:i] for n in leaves for i, c in enumerate(n) if c == "."}
        for prefix in prefixes | {"", "model.layers.0.mlp.expert", "absent"}:
            group = cfg._expert_group(prefix)
            want = scan_experts(leaves, prefix)
            assert list(group.items()) == list(want.items()), prefix
        return cfg._expert_index

    index = check()
    assert cfg._expert_index is index and list(cfg._expert_group("model.layers.0.mlp.experts")) == names[:3]
    cfg.apply_vllm_mapper(runtime.mapper(orig_to_new_prefix={"model.": "language_model.model."}))
    assert check() is not index and not cfg._expert_group("model.layers.0.mlp.experts")


def test_expert_index_linear_memory(runtime, tmp_path):
    deep = "a" + ".0" * 500 + ".p"
    names = ["a.0.10.p", "a.0.2.p", "a.0.1.p", "a-1.0.p", "a/0.p", "a..0.p", deep]
    data = {}
    for name in names:
        data |= dense(name)
    cfg = configured(runtime, write(tmp_path, data))
    leaves = cfg.checkpoint.leaves
    assert list(cfg._expert_group("a")) == ["a.0.10.p", "a.0.2.p", "a.0.1.p", deep]
    assert list(cfg._expert_group("a.0")) == ["a.0.10.p", "a.0.2.p", "a.0.1.p", deep]
    assert list(cfg._expert_group("a" + ".0" * 250)) == [deep]
    assert cfg._expert_group("a" + ".0" * 500) == {}
    assert cfg._expert_group("a-") == {}
    assert cfg._expert_group("a/") == {}
    for prefix in ("a", "a.0", "a.", "a" + ".0" * 250, "a" + ".0" * 500, "a-", "a/"):
        assert list(cfg._expert_group(prefix).items()) == list(scan_experts(leaves, prefix).items()), prefix

    seen, retained, stack = set(), 0, [cfg._expert_index[1:]]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, str):
            retained += len(cur)
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple, set, frozenset)):
            stack.extend(cur)
    assert retained <= sum(map(len, leaves))


ENGRAM = {"engram/L1.safetensors": "layers.1.engram.embed", "engram/L14.safetensors": "layers.14.engram.embed"}
SUMMARY = dict(quant_method="pqx", bits=3, format_version="1.0", codebook="none", compat_profile="pqx-1.0",
               must_understand=[])
BAD_SIDECARS = ([], "a.safetensors", ["../a.safetensors"], ["/abs/a.safetensors"], ["e//a.safetensors"],
                ["./a.safetensors"], ["e/../a.safetensors"], ["e\\a.safetensors"], ["a.bin"], ["e/"],
                ["a.safetensors", "a.safetensors"], [1], ["a\x00.safetensors"],
                ["e\n/../a.safetensors"], ["a.safetensors\n"], ["a\rb.safetensors"], ["a\x7f.safetensors"])
BAD_COMPONENTS = ([], "vision", ["vision", "vision"], ["vis*"], ["vision[0]"], ["vision."], [".vision"], ["a..b"],
                  [" vision"], ["vi sion"], [1], ["vision\n"], ["vi\x00sion"], ["vi\x7fsion"])


def tables(root, paths=ENGRAM, *, changes=None, main=None):
    """Write an indexed checkpoint whose ngram_sidecars lists paths, a dict of relative path to table prefix, with
    a PLE table at each path. Return the tensors of each table by prefix."""
    data = {rel: ple_table(prefix) for rel, prefix in paths.items()}

    def include(storage):
        for prefix, (tensors, _) in zip(paths.values(), data.values()):
            storage.update(descriptors(tensors))
            storage[prefix]["quant_format"] = "mul1_ring"

    root.mkdir(exist_ok=True)
    write(root, dense() | (main or {}), index=True, edit=include,
          changes=dict(ngram_sidecars=list(paths)) | (changes or {}))
    for rel, (tensors, meta) in data.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shard(root / rel, tensors, lambda header, meta=meta: header.update(__metadata__=meta))
    return {paths[rel]: tensors for rel, (tensors, _) in data.items()}


def test_multi_sidecar_checkpoint(tmp_path):
    data = tables(tmp_path)
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert ck.has_ngram_sidecar and ck.sidecar_spec is None
    assert [table.prefix for table in ck.sidecar_specs] == list(ENGRAM.values())
    assert ck.sidecar_files == {prefix: rel for rel, prefix in ENGRAM.items()}
    assert all(ck.leaves[t.prefix].is_ple_sidecar and ck.leaves[t.prefix].plan is t for t in ck.sidecar_specs)
    assert ck.physical_non_pad_keys == dense().keys() | {key for t in data.values() for key in t}
    top = {"a.safetensors": "a.embed", "b.safetensors": "b.embed"}
    tables(tmp_path / "top", top)
    ck = spec.load_and_validate_checkpoint(tmp_path / "top")
    assert ck.sidecar_spec is None and ck.sidecar_files == {prefix: rel for rel, prefix in top.items()}


@pytest.mark.parametrize("case,match", [
    ("prefix", "duplicate sidecar prefix"), ("key", "duplicate sidecar key"),
    ("folder", "stray safetensors in engram"), ("default", "stray safetensors shard"),
    ("missing", "missing or outside sidecar"), ("outside", "missing or outside sidecar"),
    ("unindexed", "ngram_sidecars require index"), ("weight_map", "sidecar in weight_map"),
    ("excluded", "excluded_components cover sidecars")])
def test_multi_sidecar_refusals(tmp_path, case, match):
    root = tmp_path / "root"
    paths = {"engram/L1.safetensors": "x.embed", "engram/L14.safetensors": "x.embed"} if case == "prefix" else ENGRAM
    main = {"layers.1.engram.embed.head_bias": ("F16", [1, 32], bytes(64))} if case == "key" else None
    changes = dict(excluded_components=["layers.1"]) if case == "excluded" else None
    tables(root, paths, changes=changes, main=main)
    if case == "folder":
        shard(root / "engram/L2.safetensors", dense())
    if case == "default":
        ple_data, meta = ple_table()
        shard(root / spec.SIDECAR_NGRAM, ple_data, lambda header: header.update(__metadata__=meta))
    if case == "missing":
        (root / "engram/L14.safetensors").unlink()
    if case == "outside":
        (root / "engram").rename(tmp_path / "outside")
        (root / "engram").symlink_to(tmp_path / "outside")
    if case == "unindexed":
        (root / INDEX).unlink()
    if case == "weight_map":
        change(root / INDEX, lambda obj: obj["weight_map"].update({NAME + ".urtq1": "engram/L1.safetensors"}))
    with pytest.raises(ValueError, match=match):
        spec.load_and_validate_checkpoint(root)


def test_sidecar_and_component_wire():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((Path(__file__).resolve().parents[1] / "docs/pqx_config.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    fields = schema["$defs"]["quantizationConfigBase"]["properties"]
    assert fields["ngram_sidecars"]["items"]["pattern"] == spec.SIDECAR_PATH_PATTERN
    assert fields["excluded_components"]["items"]["pattern"] == spec.COMPONENT_PATTERN
    good = dict(SUMMARY, ngram_sidecars=["engram/L1.safetensors", "a.safetensors", ".e/..a.safetensors"],
                excluded_components=["vision", "mtp.layers"])
    validator.validate(good)
    assert spec.validate_raw_quant_config(good) == good
    for bad in (*(dict(SUMMARY, ngram_sidecars=p) for p in BAD_SIDECARS),
                *(dict(SUMMARY, excluded_components=c) for c in BAD_COMPONENTS)):
        assert not validator.is_valid(bad), bad
        with pytest.raises(ValueError, match="ngram_sidecars|excluded_components|component names"):
            spec.validate_raw_quant_config(bad)
    nested = dict(SUMMARY, excluded_components=["vision", "vision.encoder"])
    validator.validate(nested)
    with pytest.raises(ValueError, match="nested component names"):
        spec.validate_raw_quant_config(nested)


def test_multi_sidecar_bindings(runtime, tmp_path, monkeypatch):
    import torch
    from importlib import metadata
    from vllm_pqx.config import SidecarBinding

    keys = {prefix: frozenset(t) for prefix, t in tables(tmp_path).items()}
    first, second = keys

    def resolver(owner):
        return lambda path, table: SidecarBinding(owner, keys[owner]) if table.prefix == owner else None

    entries = []
    monkeypatch.setattr(metadata, "entry_points",
                        lambda group: entries if group == "vllm_pqx.sidecar_bindings" else [])
    for owners, error, match in (([first], NotImplementedError, "requires an explicit embedding binding"),
                                 ([first, first, second], ValueError, "ambiguous sidecar bindings for " + first)):
        entries[:] = [SimpleNamespace(load=lambda owner=owner: resolver(owner)) for owner in owners]
        with pytest.raises(error, match=match):
            configured(runtime, tmp_path)
    entries[:] = [SimpleNamespace(load=lambda owner=owner: resolver(owner)) for owner in keys]
    cfg = configured(runtime, tmp_path)
    assert dict(cfg.sidecar_bindings) == {owner: SidecarBinding(owner, k) for owner, k in keys.items()}
    assert cfg._sidecar_binding is None and not cfg._sidecar_bound
    for refuse in (lambda: cfg.exclude_leaves([first], reason="unused"),
                   lambda: cfg.exclude_components(["layers"], reason="unused"),
                   lambda: cfg.register_buffer_destinations([second])):
        with pytest.raises(ValueError):
            refuse()
    cfg.apply_vllm_mapper(runtime.mapper({"layers.": "model.layers."}))
    mapped = {"model." + owner: k for owner, k in keys.items()}
    assert {owner: b.owner for owner, b in cfg.sidecar_bindings.items()} == {owner: owner for owner in mapped}
    cfg.exclude_leaves([NAME], reason="unused")
    model = torch.nn.Module()
    cfg.mark_sidecar_bound("model." + first, mapped["model." + first])
    with pytest.raises(ValueError, match="was not bound") as error:
        cfg.verify_complete_consumption(model)
    assert "model." + second in str(error.value) and not cfg._sidecar_bound
    for owner in ("model." + first, first):
        with pytest.raises(ValueError, match="missing, invalid or duplicate"):
            cfg.mark_sidecar_bound(owner, keys[first])
    cfg.mark_sidecar_bound("model." + second, mapped["model." + second])
    assert cfg._sidecar_bound
    cfg.verify_complete_consumption(model, require_writes=True)
    cfg.set_sidecar_binding([SidecarBinding(owner, k) for owner, k in keys.items()])
    cfg.maybe_update_config(tmp_path)
    assert cfg.sidecar_bindings.keys() == keys.keys() and not cfg._bound_sidecars
    cfg.set_sidecar_binding((SidecarBinding(first, keys[first]), SidecarBinding("other", keys[second])))
    with pytest.raises(ValueError, match="names no table"):
        cfg.maybe_update_config(tmp_path)
    cfg.set_sidecar_binding(SidecarBinding(first, keys[first]))
    with pytest.raises(NotImplementedError, match="requires an explicit embedding binding"):
        cfg.maybe_update_config(tmp_path)


def test_single_sidecar_compat(runtime, tmp_path):
    from vllm_pqx.config import SidecarBinding

    keys = frozenset(ple(tmp_path))
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert ck.sidecar_spec.prefix == "ple" and ck.sidecar_specs == (ck.sidecar_spec,)
    assert ck.sidecar_files == {"ple": spec.SIDECAR_NGRAM} and ck.excluded_components == ()
    assert dataclasses.replace(ck, sidecar_specs=()).sidecar_specs == (ck.sidecar_spec,)
    binding = SidecarBinding("ple", keys)
    cfg = runtime.config({})
    cfg.set_sidecar_binding(binding)
    cfg.maybe_update_config(tmp_path)
    assert cfg._sidecar_binding == binding and dict(cfg.sidecar_bindings) == {"ple": binding}
    assert not cfg._sidecar_bound
    cfg.mark_sidecar_bound("ple", keys)
    assert cfg._sidecar_bound
    for name in ("config.json", QCFG):
        change(tmp_path / name, lambda obj: obj.get("quantization_config", obj).update(
            ngram_sidecars=[spec.SIDECAR_NGRAM]))
    declared = spec.load_and_validate_checkpoint(tmp_path)
    assert declared.sidecar_specs == ck.sidecar_specs and declared.sidecar_files == ck.sidecar_files
    tables(tmp_path / "multi")
    multi = spec.load_and_validate_checkpoint(tmp_path / "multi")
    with pytest.raises(ValueError, match="not the only sidecar"):
        dataclasses.replace(multi, sidecar_spec=multi.sidecar_specs[0])


@pytest.mark.parametrize("stripped", [True, False])
def test_excluded_components(runtime, tmp_path, stripped):
    extra = dense("vision.encoder.proj") | {"mtp.norm.weight": ("BF16", [2], bytes(4))}
    root = write(tmp_path, dense() | ({} if stripped else extra),
                 changes=dict(excluded_components=["vision", "mtp"]))
    cfg = configured(runtime, root)
    excluded = {} if stripped else {"vision.encoder.proj": "excluded_component:vision",
                                    "mtp.norm": "excluded_component:mtp"}
    assert cfg.checkpoint.excluded_components == ("vision", "mtp") and cfg._excluded_leaves == excluded
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg.verify_complete_consumption()
    if stripped:
        return
    cfg.apply_vllm_mapper(runtime.mapper({"vision.": "visual."}))
    assert cfg._excluded_leaves == {"visual.encoder.proj": "excluded_component:vision",
                                    "mtp.norm": "excluded_component:mtp"}
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "visual.encoder.proj")
    with pytest.raises(ValueError, match="excluded leaves claimed or written"):
        cfg.verify_complete_consumption()
    cfg = configured(runtime, root)
    cfg.record_write("mtp.norm.weight", "mtp.norm.weight")
    with pytest.raises(ValueError, match="excluded leaves claimed or written"):
        cfg.verify_complete_consumption()


def test_exclude_components(runtime, tmp_path):
    cfg = configured(runtime, write(tmp_path, dense() | dense("vision.a") | dense("vision.b.c") | dense("visionary.d")))
    for bad in (*BAD_COMPONENTS, ["vision", "vision.a"]):
        with pytest.raises(ValueError, match="component names"):
            cfg.exclude_components(bad, reason="unused")
    for components, reason in ((["vision", "audio"], "unused"), (["vision"], " ")):
        with pytest.raises(ValueError, match="matches no leaf|empty exclusion reason"):
            cfg.exclude_components(components, reason=reason)
    assert not cfg._excluded_leaves
    assert cfg.exclude_components(["audio"], reason="unused", allow_missing=True) == ()
    excluded = ("vision.a", "vision.b.c")
    assert cfg.exclude_components(["audio", "vision"], reason="unused", allow_missing=True) == excluded
    assert cfg._excluded_leaves == dict.fromkeys(excluded, "unused")
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "visionary.d")
    cfg.verify_complete_consumption()


def test_sidecar_compat_and_rename_accounting(runtime, tmp_path, monkeypatch):
    from importlib import metadata
    from vllm_pqx.config import SidecarBinding, _resolve_sidecar

    keys = frozenset(ple(tmp_path))
    ck = spec.load_and_validate_checkpoint(tmp_path)
    monkeypatch.setattr(metadata, "entry_points", lambda group: [])
    duck = SimpleNamespace(has_ngram_sidecar=True, sidecar_spec=ck.sidecar_spec, leaves=ck.leaves)
    assert _resolve_sidecar(str(tmp_path), duck, None) is None
    binding = SidecarBinding("ple", keys, name="compat")
    assert _resolve_sidecar(str(tmp_path), duck, binding) == binding
    from vllm_pqx.delegate import NativeDelegationRegistry
    cfg = runtime.config({})
    cfg.checkpoint, cfg.native = ck, NativeDelegationRegistry(ck.must_understand)
    cfg._sidecar_binding = binding
    assert cfg._sidecar_binding == binding and dict(cfg.sidecar_bindings) == {"ple": binding}
    cfg.mark_sidecar_bound("ple", keys)
    assert cfg._sidecar_bound and all(cfg.written_keys[k] == ("ple", None) for k in keys)
    cfg.apply_vllm_mapper(runtime.mapper({"ple.": "mapped_ple."}))
    assert cfg._sidecar_binding.owner == "mapped_ple" and cfg._sidecar_bound
    assert all(cfg.written_keys[k] == ("mapped_ple", None) for k in keys)
    cfg._sidecar_binding = None
    assert cfg._sidecar_binding is None and not cfg.sidecar_bindings and not cfg._sidecar_bound
    multi_root = tmp_path / "multi"
    tables(multi_root)
    multi = spec.load_and_validate_checkpoint(multi_root)
    with pytest.raises(ValueError, match="at most one sidecar"):
        _resolve_sidecar(str(multi_root), multi, None)
    extra = dense("vision.encoder.proj")
    ex_root = tmp_path / "ex"
    ex_root.mkdir()
    write(ex_root, dense() | extra, changes=dict(excluded_components=["vision"]))
    ex_cfg = configured(runtime, ex_root)
    assert dict(ex_cfg.excluded_leaves) == {"vision.encoder.proj": "excluded_component:vision"}
    with pytest.raises(TypeError):
        ex_cfg.excluded_leaves["x"] = "y"
    ex_cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    stream = [(k, 1) for k in dense()] + [(k, 2) for k in extra]
    mapped = list(ex_cfg.get_checkpoint_weight_mapper().apply(stream))
    assert [k for k, _ in mapped] == [k.replace(".ext.trellis", ".urtq1_trellis") for k in dense()]


@dataclasses.dataclass
class LegacyMapper:
    """The vLLM WeightsMapper of older releases, with no weights_transforms field."""
    orig_to_new_substr: dict = dataclasses.field(default_factory=dict)
    orig_to_new_prefix: dict = dataclasses.field(default_factory=dict)
    orig_to_new_suffix: dict = dataclasses.field(default_factory=dict)

    def __or__(self, other):
        pairs = ((getattr(self, f.name), getattr(other, f.name)) for f in dataclasses.fields(self))
        return type(self)(*([*a, *b] if isinstance(a, list) else {**a, **b} for a, b in pairs))

    def map_name(self, key):
        for table, hit in ((self.orig_to_new_substr, str.__contains__), (self.orig_to_new_prefix, str.startswith)):
            for old, new in table.items():
                if hit(key, old):
                    if new is None:
                        return None
                    key = key.replace(old, new, 1)
        return key

    def apply(self, weights):
        for transform in getattr(self, "weights_transforms", ()):
            weights = transform(weights)
        return [(name, t) for key, t in weights if (name := self.map_name(key)) is not None]


@dataclasses.dataclass
class TransformMapper(LegacyMapper):
    weights_transforms: list = dataclasses.field(default_factory=list)


def urtq1_checkpoint(root, extra):
    return write(root, dense() | extra | {PAD: ("U8", [2], bytes(2))}, index=True,
                 tokens=("pad_tensors",), changes=dict(excluded_components=["vision"]))


@pytest.mark.parametrize("mapper", ["plain", "dataclass"])
def test_modern_weights_mapper(runtime, tmp_path, mapper):
    if mapper == "dataclass":
        runtime.module("vllm.model_executor.models.utils", WeightsMapper=TransformMapper)
    cfg = configured(runtime, urtq1_checkpoint(tmp_path, {}))
    weights_mapper = cfg.get_checkpoint_weight_mapper()
    assert len(weights_mapper.weights_transforms) == 1 and not weights_mapper.orig_to_new_substr
    assert weights_mapper.orig_to_new_prefix == {"__pqx_pad__.": None}
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    stream = [(key, i) for i, key in enumerate([*dense(), PAD])]
    assert list(weights_mapper.apply(stream)) == [(key.replace(".ext.trellis", ".urtq1_trellis"), i)
                                                  for key, i in stream[:4]]


def test_legacy_weights_mapper(runtime, tmp_path):
    runtime.module("vllm.model_executor.models.utils", WeightsMapper=LegacyMapper)
    extra = dense("vision.encoder.proj")
    cfg = configured(runtime, urtq1_checkpoint(tmp_path, extra))
    with pytest.raises(ValueError, match="unclaimed"):
        cfg.get_checkpoint_weight_mapper()
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    weights_mapper = cfg.get_checkpoint_weight_mapper()
    assert type(weights_mapper) is LegacyMapper
    assert weights_mapper.orig_to_new_substr == {NAME + ".ext.trellis": NAME + ".urtq1_trellis", **dict.fromkeys(extra)}
    assert weights_mapper.orig_to_new_prefix == {"__pqx_pad__.": None}
    combined = LegacyMapper(orig_to_new_prefix={"model.": "language_model.model."})
    combined |= weights_mapper
    stream = [(key, i) for i, key in enumerate([*dense(), *extra, PAD])]
    renamed = [(key.replace(".ext.trellis", ".urtq1_trellis").replace("model.", "language_model.model.", 1), i)
               for key, i in stream[:4]]
    assert combined.apply(stream) == renamed
    cfg._ext_key_map.clear()
    with pytest.raises(ValueError, match="unvalidated extension key " + NAME + ".ext.trellis"):
        cfg.get_checkpoint_weight_mapper()


@dataclasses.dataclass
class RegexMapper:
    """vLLM WeightsMapper without weights_transforms."""
    orig_to_new_renaming: list = dataclasses.field(default_factory=list)
    orig_to_new_regex: dict = dataclasses.field(default_factory=dict)
    orig_to_new_substr: dict = dataclasses.field(default_factory=dict)
    orig_to_new_prefix: dict = dataclasses.field(default_factory=dict)
    orig_to_new_suffix: dict = dataclasses.field(default_factory=dict)

    def __or__(self, other):
        pairs = ((getattr(self, f.name), getattr(other, f.name)) for f in dataclasses.fields(self))
        return type(self)(*([*a, *b] if isinstance(a, list) else {**a, **b} for a, b in pairs))

    def get_rename_mapper(self):
        keep = lambda d: {k: v for k, v in d.items() if v is not None}
        return type(self)(list(self.orig_to_new_renaming), keep(self.orig_to_new_regex),
                          keep(self.orig_to_new_substr), keep(self.orig_to_new_prefix),
                          keep(self.orig_to_new_suffix))

    def map_name(self, key):
        for renaming in self.orig_to_new_renaming:
            key, _ = renaming.rename_source_key(key)
        for pattern, new in self.orig_to_new_regex.items():
            if pattern.search(key):
                if new is None:
                    return None
                key = pattern.sub(new, key)
        for table, hit in ((self.orig_to_new_substr, str.__contains__), (self.orig_to_new_prefix, str.startswith)):
            for old, new in table.items():
                if hit(key, old):
                    if new is None:
                        return None
                    key = key.replace(old, new, 1)
        for old, new in self.orig_to_new_suffix.items():
            if key.endswith(old):
                if new is None:
                    return None
                key = new.join(key.rsplit(old, 1))
        return key

    def apply(self, weights):
        return [(name, t) for key, t in weights if (name := self.map_name(key)) is not None]

    def apply_dict(self, data):
        return {name: v for key, v in data.items() if (name := self.map_name(key)) is not None}

    def apply_list(self, names):
        return [name for key in names if (name := self.map_name(key)) is not None]


def test_regex_weights_mapper_with_substring_and_model_regex(runtime, tmp_path):
    import re

    runtime.module("vllm.model_executor.models.utils", WeightsMapper=RegexMapper)
    leaf_name = "model.L_module.layers.0.attn.o_proj"
    data = dense(leaf_name) | dense("vision.encoder.proj") | {PAD: ("U8", [2], bytes(2))}
    root1 = tmp_path / "substr"
    root1.mkdir()
    write(root1, data, index=True, tokens=("pad_tensors",), changes=dict(excluded_components=["vision"]))
    cfg = configured(runtime, root1)
    model_mapper = RegexMapper(orig_to_new_substr={".attn.": ".self_attn."})
    cfg.apply_vllm_mapper(model_mapper)
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), leaf_name.replace(".attn.", ".self_attn."))
    pqx_mapper = cfg.get_checkpoint_weight_mapper()
    combined = model_mapper | pqx_mapper
    stream = [(k, i) for i, k in enumerate(data)]
    want = [(k.replace(".ext.trellis", ".urtq1_trellis").replace(".attn.", ".self_attn."), i)
            for i, k in enumerate(data) if k.startswith(leaf_name + ".")]
    assert combined.apply(stream) == want
    assert type(pqx_mapper) is RegexMapper and not pqx_mapper.orig_to_new_substr and pqx_mapper.orig_to_new_regex
    assert pqx_mapper.map_name(leaf_name.replace(".", "X") + "XextXtrellis") == (
        leaf_name.replace(".", "X") + "XextXtrellis")
    assert pqx_mapper.map_name(leaf_name + ".ext.trellis\n") == leaf_name + ".ext.trellis\n"

    root2 = tmp_path / "regex_and_fp8"
    root2.mkdir()
    fp8_excluded = {
        "vision.proj.weight": ("F8_E4M3", [128, 128], bytes(16384)),
        "vision.proj.weight_scale": ("F32", [128, 1], bytes(512)),
    }
    raw_leaf = "raw.backbone.layers.0.attn.o_proj"
    data2 = (dense(raw_leaf) | dense("encoder.proj") | dense("vision.encoder.proj")
             | fp8_excluded | {PAD: ("U8", [2], bytes(2))})
    write(root2, data2, index=True, tokens=("pad_tensors", "native_fp8_fp4"),
          changes=dict(excluded_components=["vision"]),
          edit=lambda s: s["vision.proj"].update(quant_format="fp8_e4m3", scale_strategy="channel"))
    cfg2 = configured(runtime, root2)
    cfg2.exclude_leaves(["encoder.proj"], reason="unused")

    class PrefixRenaming:
        def rename_source_key(self, key):
            return (key.removeprefix("raw."), None)

    model_mapper2 = RegexMapper(
        orig_to_new_renaming=[PrefixRenaming()],
        orig_to_new_regex={
            re.compile(r"^backbone\.(.+)$"): r"model.\1",
            re.compile(r"^__pqx_pad__\.(.+)$"): r"model.__pqx_pad__.\1",
        },
        orig_to_new_substr={".attn.": ".self_attn."},
        orig_to_new_prefix={"model.": "lm.model."},
    )
    cfg2.apply_vllm_mapper(model_mapper2)
    cfg2.get_quant_method(runtime.linear.ColumnParallelLinear(), "lm.model.layers.0.self_attn.o_proj")
    pqx_mapper2 = cfg2.get_checkpoint_weight_mapper()
    combined2 = model_mapper2 | pqx_mapper2
    stream2 = [(k, i) for i, k in enumerate(data2)]
    got2 = combined2.apply(stream2)
    want2 = [(k.removeprefix("raw.").replace("backbone.", "lm.model.", 1).replace(".attn.", ".self_attn.")
              .replace(".ext.trellis", ".urtq1_trellis"), i)
             for i, k in enumerate(data2) if k.startswith(raw_leaf + ".")]
    assert got2 == want2

    root3 = tmp_path / "anchored_excl"
    root3.mkdir()
    data3 = dense() | dense("encoder.proj") | dense("vision.encoder.proj")
    write(root3, data3)
    cfg3 = configured(runtime, root3)
    cfg3.exclude_leaves(["encoder.proj"], reason="unused")
    for n in (NAME, "vision.encoder.proj"):
        cfg3.get_quant_method(runtime.linear.ColumnParallelLinear(), n)
    m3 = cfg3.get_checkpoint_weight_mapper()
    got3 = m3.apply([(k, i) for i, k in enumerate(data3)])
    assert [k for k, _ in got3] == [k.replace(".ext.trellis", ".urtq1_trellis")
                                    for k in data3 if not k.startswith("encoder.proj.")]
    cfg3._vllm_mappers = [RegexMapper(orig_to_new_regex={re.compile(r"\.ext\.trellis$"): None})]
    with pytest.raises(ValueError, match="dropped extension key"):
        cfg3.get_checkpoint_weight_mapper()
    cfg3._vllm_mappers = [RegexMapper(orig_to_new_regex={re.compile(r"^encoder\.proj\."): "vision.encoder.proj."})]
    with pytest.raises(ValueError, match="ambiguous weight mapping"):
        cfg3.get_checkpoint_weight_mapper()


def test_legacy_weights_mapper_refuses_substrings(runtime, tmp_path):
    runtime.module("vllm.model_executor.models.utils", WeightsMapper=LegacyMapper)
    cfg = configured(runtime, write(tmp_path, dense() | dense("encoder.proj") | dense("vision.encoder.proj")))
    cfg.exclude_leaves(["encoder.proj"], reason="unused")
    for name in (NAME, "vision.encoder.proj"):
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), name)
    with pytest.raises(ValueError, match="ambiguous substring weight mapping for encoder.proj"):
        cfg.get_checkpoint_weight_mapper()


def test_stripped_excluded_component_mapped_skipped_and_unknown_still_fails(runtime, tmp_path):
    root = write(tmp_path, dense(), changes=dict(excluded_components=["model.vision_tower", "mtp"]))
    cfg = configured(runtime, root)
    cfg.apply_vllm_mapper(runtime.mapper({"model.vision_tower.": "vision_encoder."}))
    assert isinstance(
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "vision_encoder.blocks.0.qkv_proj"),
        runtime.linear.UnquantizedLinearMethod,
    )
    assert cfg.get_quant_method(runtime.embedding(), "vision_encoder.patch_embed") is None
    exp_layer = runtime.experts()
    assert cfg.get_quant_method(exp_layer, "mtp.layers.0.experts") == ("plain", exp_layer.moe_config)
    with pytest.raises(ValueError, match="missing checkpoint leaves"):
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), "model.layers.99.q_proj")
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg.verify_complete_consumption()


def test_generic_host_ram_embedding_discrete_vs_uma(runtime, tmp_path, monkeypatch):
    import torch
    import vllm_pqx.config as cfg_mod
    from vllm_pqx.tiering import HostTopology

    emb_key = "model.embed_tokens.weight"
    root = write(tmp_path, dense() | {emb_key: ("BF16", [8, 16], bytes(8 * 16 * 2))})
    cfg = configured(runtime, root)
    monkeypatch.setenv("PQX_EMBED_MODE", "host_ram")

    # UMA and unknown topology must fail closed
    for is_uma in (True, None):
        monkeypatch.setattr(cfg_mod, "detect_host_topology",
                            lambda _u=is_uma: HostTopology(_u, 8 << 30, 64 << 30))
        with pytest.raises(ValueError, match="discrete VRAM"):
            cfg.get_quant_method(runtime.embedding(), "model.embed_tokens")

    # Discrete GPU succeeds: creates CPU parameter and gathers exact rows (control CUDA availability deterministically)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cfg_mod, "detect_host_topology",
                        lambda: HostTopology(False, 8 << 30, 64 << 30))
    layer = runtime.embedding()
    method = cfg.get_quant_method(layer, "model.embed_tokens")
    assert method is not None and method.requires_device_loading is False
    method.create_weights(layer, 16, [8], 16, 8, torch.bfloat16)
    assert layer.weight.device.type == "cpu" and tuple(layer.weight.shape) == (8, 16)
    expected = torch.arange(8 * 16, dtype=torch.bfloat16).reshape(8, 16)
    layer.weight.data.copy_(expected)
    method.process_weights_after_loading(layer)
    idx = torch.tensor([5, 2, 0], dtype=torch.long)
    out = method.embedding(layer, idx)
    assert torch.equal(out, expected[idx])
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg.verify_complete_consumption()

    # Multi-device bind uses the layer's explicit execution device rather than ambient current_device().
    bound_calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cfg_mod.ops, "ensure_host_ram_uva_view",
                        lambda owner, weight, dev, *, freeze=False: bound_calls.append((owner, dev, freeze)))
    layer2 = runtime.embedding()
    layer2.register_parameter(
        "weight",
        torch.nn.Parameter(expected.clone(), requires_grad=False),
    )
    layer2._pqx_host_ram_exec_device = torch.device("cuda", 1)
    monkeypatch.setattr(layer2.weight, "is_pinned", lambda: True)
    method.process_weights_after_loading(layer2)
    assert bound_calls == [(layer2, torch.device("cuda", 1), True)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Tied embeddings must fail closed for host_ram
    tied_root = tmp_path / "tied"
    tied_root.mkdir()
    write(tied_root, dense() | {emb_key: ("BF16", [8, 16], bytes(8 * 16 * 2))},
          config={"tie_word_embeddings": True})
    tied_cfg = configured(runtime, tied_root)
    with pytest.raises(ValueError, match="tie_word_embeddings=false"):
        tied_cfg.get_quant_method(runtime.embedding(), "model.embed_tokens")


def test_urtq1_workspace_pool_pickle_roundtrip():
    import pickle
    from vllm_pqx.ops import Urtq1WorkspacePool

    pool = Urtq1WorkspacePool()
    pool.record("urtq1", "native")
    restored = pickle.loads(pickle.dumps(pool))
    assert restored.bytes_by_device == {}
    assert restored.dispatch == {}
    restored.record("urtq1", "native")
    assert restored.dispatch == {"urtq1": {"native": 1, "fallback": 0, "plain": 0}}


def _make_uva_test_types():
    import torch

    class _PinnedCpuTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, base: torch.Tensor):
            return torch.Tensor._make_subclass(cls, base, require_grad=False)

        def is_pinned(self, device=None):
            return True

        def detach(self):
            return torch.Tensor._make_subclass(torch.Tensor, self, require_grad=False)

    class _PinnedParameter(torch.nn.Parameter):
        def is_pinned(self, device=None):
            return True

        def detach(self):
            return torch.Tensor._make_subclass(torch.Tensor, self, require_grad=False)

    class _FakeAcceleratorTensor:
        """CPU-backed stand-in for an accelerator tensor so UVA gather/canary tests run real tensor math on CPU."""

        def __init__(self, host: torch.Tensor, dev: torch.device):
            self._host = host
            self.device = dev
            self.is_cuda = dev.type == "cuda"

        @property
        def shape(self):
            return self._host.shape

        @property
        def dtype(self):
            return self._host.dtype

        @property
        def ndim(self):
            return self._host.ndim

        def is_contiguous(self):
            return self._host.is_contiguous()

        def is_neg(self):
            return self._host.is_neg()

        def is_conj(self):
            return self._host.is_conj()

        def numel(self):
            return self._host.numel()

        def reshape(self, *shape):
            return _FakeAcceleratorTensor(self._host.reshape(*shape), self.device)

        def resolve_neg(self):
            return _FakeAcceleratorTensor(self._host.resolve_neg(), self.device)

        def resolve_conj(self):
            return _FakeAcceleratorTensor(self._host.resolve_conj(), self.device)

        def contiguous(self):
            return _FakeAcceleratorTensor(self._host.contiguous(), self.device)

        def cpu(self):
            return self._host.clone()

    return _PinnedCpuTensor, _PinnedParameter, _FakeAcceleratorTensor


def _install_real_tensor_uva_harness(monkeypatch, ops, fake_cls, *, view_fn=None):
    import sys
    import types
    import torch

    dev0 = torch.device("cuda", 0)
    map_calls = []

    def _default_view(w):
        map_calls.append(w.data_ptr())
        host = torch.Tensor._make_subclass(torch.Tensor, w, require_grad=False).clone()
        return fake_cls(host, dev0)

    def _mapper(w):
        if view_fn is not None:
            map_calls.append(w.data_ptr())
            return view_fn(w)
        return _default_view(w)

    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils",
                        types.SimpleNamespace(get_accelerator_view_from_cpu_tensor=_mapper))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: ops.contextlib.nullcontext())
    monkeypatch.setattr(ops, "_capturing_device", lambda dev: False)
    monkeypatch.setattr(ops, "_make_canary_ids",
                        lambda rows, dev: fake_cls(torch.tensor(rows, dtype=torch.int64), dev))

    def _real_gather(ids, w_uva):
        assert ids.is_cuda and w_uva.is_cuda and ids.device == w_uva.device
        flat = ids._host.reshape(-1).resolve_neg().resolve_conj()
        v, d = w_uva._host.shape
        out = torch.zeros((flat.numel(), d), dtype=w_uva.dtype)
        in_bounds = (flat >= 0) & (flat < v)
        if in_bounds.any():
            out[in_bounds] = w_uva._host.index_select(0, flat[in_bounds].long())
        return fake_cls(out.reshape(*ids.shape, d), ids.device)

    monkeypatch.setattr(ops, "pqx_uva_embedding", _real_gather)
    return dev0, map_calls


def test_host_ram_embedding_uva_shared_slices_canary_capture_and_compiled_guard(monkeypatch):
    import types
    import torch
    from vllm_pqx import ops

    _PinnedCpuTensor, _PinnedParameter, _FakeAcceleratorTensor = _make_uva_test_types()
    dev0, map_calls = _install_real_tensor_uva_harness(monkeypatch, ops, _FakeAcceleratorTensor)

    # 1. Unpinned CPU weight fails closed.
    w_unpinned = torch.zeros((8, 16), dtype=torch.bfloat16, device="cpu")
    ids = _FakeAcceleratorTensor(torch.tensor([0, 3, 7], dtype=torch.int64), dev0)
    with pytest.raises(ValueError, match="pinned host memory"):
        ops.host_ram_embedding_forward(ids, w_unpinned)

    # 2. Two contiguous slices sharing the SAME pinned storage & shape/dtype must NOT collide in cache.
    buf = torch.arange(16 * 16, dtype=torch.bfloat16).reshape(16, 16).contiguous()
    s0 = _PinnedCpuTensor(buf[:8])
    s1 = _PinnedCpuTensor(buf[8:])
    assert s0.untyped_storage().data_ptr() == s1.untyped_storage().data_ptr()
    assert s0.untyped_storage().nbytes() == s1.untyped_storage().nbytes()
    assert s0.shape == s1.shape and s0.dtype == s1.dtype and s0.data_ptr() != s1.data_ptr()

    owner = types.SimpleNamespace()
    out0 = ops.host_ram_embedding_forward(ids, s0, owner=owner).cpu()
    assert torch.equal(out0, buf[:8].index_select(0, ids._host))
    assert len(map_calls) == 1
    # Repeat on s0 hits cache without re-mapping.
    assert torch.equal(ops.host_ram_embedding_forward(ids, s0, owner=owner).cpu(), out0)
    assert len(map_calls) == 1
    # Slice s1 on the SAME owner misses cache, runs canary on s1, and returns s1 rows (distinct from s0).
    out1 = ops.host_ram_embedding_forward(ids, s1, owner=owner).cpu()
    assert torch.equal(out1, buf[8:].index_select(0, ids._host))
    assert not torch.equal(out1, out0)
    assert len(map_calls) == 2

    # 3. Broken UVA mapper returning s0's bytes when asked for s1 fails canary and never poisons cache.
    bad_owner = types.SimpleNamespace()
    _install_real_tensor_uva_harness(
        monkeypatch, ops, _FakeAcceleratorTensor,
        view_fn=lambda _w: _FakeAcceleratorTensor(buf[:8].clone(), dev0),
    )
    with pytest.raises(ValueError, match="UVA canary mismatch"):
        ops.ensure_host_ram_uva_view(bad_owner, s1, dev0)
    assert not hasattr(bad_owner, "_pqx_uva_weight_cache")

    # 4. 3-point canary catches corrupted UVA table even when row 0 and last row (V-1) are zero-padded.
    zero_ends = torch.zeros((8, 16), dtype=torch.bfloat16)
    zero_ends[4] = 42.0  # Midpoint row V//2 is non-zero while endpoints 0 and 7 are zero.
    w_mid = _PinnedCpuTensor(zero_ends)
    _install_real_tensor_uva_harness(
        monkeypatch, ops, _FakeAcceleratorTensor,
        view_fn=lambda _w: _FakeAcceleratorTensor(torch.zeros((8, 16), dtype=torch.bfloat16), dev0),
    )
    with pytest.raises(ValueError, match="UVA canary mismatch"):
        ops.ensure_host_ram_uva_view(types.SimpleNamespace(), w_mid, dev0)

    # 5. Cache miss during graph capture fails closed BEFORE invoking native UVA mapper and never publishes cache.
    _, cap_calls = _install_real_tensor_uva_harness(monkeypatch, ops, _FakeAcceleratorTensor)
    monkeypatch.setattr(ops, "_capturing_device", lambda dev: True)
    cap_owner = types.SimpleNamespace()
    with pytest.raises(RuntimeError, match="outside graph capture"):
        ops.ensure_host_ram_uva_view(cap_owner, s0, dev0)
    assert cap_calls == []
    assert not hasattr(cap_owner, "_pqx_uva_weight_cache")

    # 6. Compiled & frozen path detects in-place Parameter.data swap on the SAME Parameter object.
    dev0, _ = _install_real_tensor_uva_harness(monkeypatch, ops, _FakeAcceleratorTensor)
    w_a = torch.arange(8 * 16, dtype=torch.bfloat16).reshape(8, 16).contiguous()
    w_b = (torch.arange(8 * 16, dtype=torch.bfloat16) + 500).reshape(8, 16).contiguous()
    mod = torch.nn.Module()
    param = _PinnedParameter(w_a.clone(), requires_grad=False)
    mod.register_parameter("weight", param)
    bound_ptr = param.data_ptr()
    ops.ensure_host_ram_uva_view(mod, mod.weight, dev0, freeze=True)
    # In-place .data swap keeps exact same Parameter object identity while replacing backing storage!
    mod.weight.data = w_b.clone()
    assert mod.weight is param and mod.weight.data_ptr() != bound_ptr
    assert mod._pqx_uva_weight_cache.detached.data_ptr() == bound_ptr

    # Frozen eager call refuses mutated storage, and invalidate refuses clearing frozen binding without allow_frozen=True.
    with pytest.raises(RuntimeError, match="binding is frozen"):
        ops.host_ram_embedding_forward(ids, mod.weight, owner=mod)
    with pytest.raises(RuntimeError, match="allow_frozen=True"):
        ops.invalidate_host_ram_uva_view(mod)
    assert mod._pqx_uva_weight_cache is not None
    ops.invalidate_host_ram_uva_view(mod, allow_frozen=True)
    assert mod._pqx_uva_weight_cache is None


def test_host_ram_embedding_torch_compile_fullgraph_and_swap_rejection(runtime, monkeypatch):
    import torch
    from vllm_pqx import ops

    # Register pqx_uva_embedding on a test-owned vllm custom-op library with a CPU gather double
    # so real torch.compile(fullgraph=True) traces host_ram_embedding_forward with zero mocks of is_compiling.
    lib = torch.library.Library("vllm", "FRAGMENT")

    def _cpu_uva_embed(
        ids: torch.Tensor,
        w_uva: torch.Tensor,
        binding_id: str = "",
        weight: ops.Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ops._verify_uva_call(binding_id, w_uva, weight)
        flat = ids.reshape(-1).resolve_neg().resolve_conj()
        v, d = w_uva.shape
        out = torch.zeros((flat.numel(), d), dtype=w_uva.dtype, device=ids.device)
        in_bounds = (flat >= 0) & (flat < v)
        if in_bounds.any():
            out[in_bounds] = w_uva.index_select(0, flat[in_bounds].long())
        return out.reshape(*ids.shape, d)

    def _op(name, fn, mutates_args, fake_impl):
        lib.define(name + torch.library.infer_schema(fn, mutates_args=mutates_args))
        impl_fn = _cpu_uva_embed if name == "pqx_uva_embedding" else fn
        lib.impl(name, impl_fn, "CPU")
        lib._register_fake(name, fake_impl)

    runtime.module("vllm.utils.torch_utils", direct_register_custom_op=_op)
    ops.register_custom_ops()

    def _bind_cpu_entry(mod, *, freeze=True):
        w = mod.weight
        dev = torch.device("cpu")
        key, storage = ops._uva_cache_key(w, dev)
        bid = f"uva:{next(ops._UVA_BINDING_COUNTER)}"
        entry = ops._UvaCacheEntry(
            key=key,
            view=w.detach().clone(),
            detached=w.detach(),
            storage=storage,
            storage_cdata=getattr(storage, "_cdata", None),
            param_ref=ops.weakref.ref(w),
            owner_ref=ops.weakref.ref(mod),
            weight_attr="weight",
            binding_id=bid,
            frozen=freeze,
        )
        mod._pqx_uva_weight_cache = entry
        ops._register_uva_binding(entry)
        return entry

    try:
        w_a = torch.arange(8 * 16, dtype=torch.bfloat16).reshape(8, 16).contiguous()
        w_b = (torch.arange(8 * 16, dtype=torch.bfloat16) + 500).reshape(8, 16).contiguous()
        ids = torch.tensor([0, 3, 7], dtype=torch.int64)

        # 1. Real torch.compile(fullgraph=True) succeeds with ZERO graph breaks and 1 pqx_uva_embedding FX node.
        mod = torch.nn.Module()
        mod.register_parameter("weight", torch.nn.Parameter(w_a.clone(), requires_grad=False))
        _bind_cpu_entry(mod, freeze=True)
        graphs = []

        def _backend(gm, inputs):
            graphs.append(gm.graph)
            return gm.forward

        compiled = torch.compile(
            lambda x: ops.host_ram_embedding_forward(x, mod.weight, owner=mod),
            backend=_backend,
            fullgraph=True,
        )
        out = compiled(ids)
        assert torch.equal(out, w_a.index_select(0, ids))
        calls = [str(n.target) for g in graphs for n in g.nodes if n.op == "call_function"]
        assert len(graphs) == 1
        assert sum("pqx_uva_embedding" in c for c in calls) == 1

        # 2. Post-compile in-place weight.data swap (same Parameter identity) fails closed on next call!
        mod.weight.data = w_b.clone()
        with pytest.raises(ValueError, match="storage changed"):
            compiled(ids)

        # 3. Post-compile explicit frozen teardown invalidation also fails closed on BOTH
        #    guardless compiled FX graph execution (vLLM graph-replay path) and Dynamo re-entry!
        mod_inv = torch.nn.Module()
        mod_inv.register_parameter("weight", torch.nn.Parameter(w_a.clone(), requires_grad=False))
        entry_inv = _bind_cpu_entry(mod_inv, freeze=True)
        captured_fms = []

        def _capture_backend(gm, inputs):
            captured_fms.append((gm, tuple(inputs)))
            return gm.forward

        compiled_inv = torch.compile(
            lambda x: ops.host_ram_embedding_forward(x, mod_inv.weight, owner=mod_inv),
            backend=_capture_backend,
            fullgraph=True,
        )
        assert torch.equal(compiled_inv(ids), w_a.index_select(0, ids))
        assert len(captured_fms) == 1
        ops.invalidate_host_ram_uva_view(mod_inv, allow_frozen=True)
        with pytest.raises(ValueError, match="missing or invalidated"):
            captured_fms[0][0](ids, entry_inv.view, mod_inv.weight)
        with pytest.raises(Exception, match="requires pre-bound UVA view|missing or invalidated"):
            compiled_inv(ids)

        # 4. Pre-compile in-place weight.data swap is caught during torch.compile(fullgraph=True) tracing!
        mod_pre = torch.nn.Module()
        mod_pre.register_parameter("weight", torch.nn.Parameter(w_a.clone(), requires_grad=False))
        _bind_cpu_entry(mod_pre, freeze=True)
        mod_pre.weight.data = w_b.clone()
        compiled_pre = torch.compile(
            lambda x: ops.host_ram_embedding_forward(x, mod_pre.weight, owner=mod_pre),
            backend=_backend,
            fullgraph=True,
        )
        with pytest.raises(Exception, match="storage changed"):
            compiled_pre(ids)

        # 5. Compiled supplied-weight identity (shared-storage slice collision):
        #    Bind buf[:8], compile host_ram_embedding_forward(ids, w, owner=owner), then pass buf[8:]
        #    (identical shape/dtype/backing storage, distinct offset/data_ptr) -> MUST fail closed!
        buf = torch.arange(16 * 16, dtype=torch.bfloat16).reshape(16, 16).contiguous()
        slice_a = buf[:8]
        slice_b = buf[8:]
        assert slice_a.shape == slice_b.shape and slice_a.is_contiguous() and slice_b.is_contiguous()
        slice_owner = torch.nn.Module()
        key_a, st_a = ops._uva_cache_key(slice_a, torch.device("cpu"))
        bid_a = f"uva:{next(ops._UVA_BINDING_COUNTER)}"
        entry_a = ops._UvaCacheEntry(
            key=key_a,
            view=slice_a.detach().clone(),
            detached=slice_a.detach(),
            storage=st_a,
            storage_cdata=getattr(st_a, "_cdata", None),
            param_ref=ops.weakref.ref(slice_a),
            owner_ref=ops.weakref.ref(slice_owner),
            weight_attr=None,
            binding_id=bid_a,
            frozen=True,
        )
        slice_owner._pqx_uva_weight_cache = entry_a
        ops._register_uva_binding(entry_a)
        slice_graphs = []

        def _slice_backend(gm, inputs):
            slice_graphs.append(gm.graph)
            return gm.forward

        compiled_slice = torch.compile(
            lambda x, w: ops.host_ram_embedding_forward(x, w, owner=slice_owner),
            backend=_slice_backend,
            fullgraph=True,
        )
        assert torch.equal(compiled_slice(ids, slice_a), slice_a.index_select(0, ids))
        assert len(slice_graphs) == 1
        with pytest.raises(ValueError, match="supplied weight does not match UVA binding"):
            compiled_slice(ids, slice_b)
        # Tampered w_uva pointer against valid binding_id also fails closed.
        with pytest.raises(ValueError, match="UVA view pointer mismatch"):
            ops._verify_uva_call(bid_a, slice_b.detach().clone(), slice_a)
        ops.invalidate_host_ram_uva_view(slice_owner, allow_frozen=True)
    finally:
        torch._dynamo.reset()
        lib._destroy()


def test_uva_verify_call_rejects_transposed_and_lazy_neg_views(runtime, monkeypatch):
    import torch
    from vllm_pqx import ops

    w = torch.arange(8 * 64, dtype=torch.bfloat16).reshape(8, 64).contiguous()
    transposed = w.view(64, 8).t()
    assert transposed.data_ptr() == w.data_ptr() and transposed.shape == w.shape and not transposed.is_contiguous()
    neg_view = torch._neg_view(w)
    assert neg_view.is_neg() and neg_view.data_ptr() == w.data_ptr() and neg_view.is_contiguous()

    dev = torch.device("cpu")
    key, storage = ops._uva_cache_key(w, dev)
    assert ops._uva_cache_key(transposed, dev)[0] != key
    bid = f"uva:{next(ops._UVA_BINDING_COUNTER)}"
    owner = torch.nn.Module()
    entry = ops._UvaCacheEntry(
        key=key,
        view=w.detach().clone(),
        detached=w.detach(),
        storage=storage,
        storage_cdata=getattr(storage, "_cdata", None),
        param_ref=ops.weakref.ref(w),
        owner_ref=ops.weakref.ref(owner),
        weight_attr=None,
        binding_id=bid,
        frozen=True,
    )
    owner._pqx_uva_weight_cache = entry
    ops._register_uva_binding(entry)
    ids = torch.tensor([0, 3, 7], dtype=torch.int64)
    try:
        ops._verify_uva_call(bid, entry.view, w)
        with pytest.raises(ValueError, match="contiguous CPU tensor"):
            ops._verify_uva_call(bid, entry.view, transposed)
        with pytest.raises(ValueError, match="contiguous CPU tensor"):
            ops.pqx_uva_embedding(ids, entry.view, bid, transposed)
        with pytest.raises(ValueError, match="contiguous CPU tensor"):
            ops._verify_uva_call(bid, entry.view, neg_view)
        with pytest.raises(ValueError, match="contiguous CPU tensor"):
            ops.pqx_uva_embedding(ids, entry.view, bid, neg_view)
        with pytest.raises(ValueError, match="metadata mismatch"):
            ops._uva_embedding_fake(ids, entry.view, bid, transposed)
    finally:
        ops.invalidate_host_ram_uva_view(owner, allow_frozen=True)


def test_pqx_uva_embedding_normalizes_lazy_neg_view_ids(monkeypatch):
    import torch
    from vllm_pqx import ops

    _, _, _FakeAcceleratorTensor = _make_uva_test_types()
    dev0 = torch.device("cuda", 0)
    table = torch.arange(8 * 4, dtype=torch.bfloat16).reshape(8, 4).contiguous()
    w_uva = _FakeAcceleratorTensor(table, dev0)
    orig_empty = torch.empty

    def _fake_empty(size, *, dtype=None, device=None, **kwargs):
        if device is not None and torch.device(device).type == "cuda":
            return orig_empty(size, dtype=dtype, device="cpu", **kwargs)
        return orig_empty(size, dtype=dtype, device=device, **kwargs)

    seen_flats = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(flat, w, out, vocab_size, *, D, BLOCK_D, num_warps):
                assert not flat.is_neg(), "Triton kernel received unresolved negative view"
                assert not flat.is_conj() and flat.is_contiguous()
                raw_ids = flat._host.clone()
                seen_flats.append(raw_ids.tolist())
                for r, tid in enumerate(raw_ids.tolist()):
                    if 0 <= tid < vocab_size:
                        out[r].copy_(w._host[tid])
                    else:
                        out[r].zero_()
            return _launch

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: ops.contextlib.nullcontext())
    monkeypatch.setattr(ops, "_get_uva_embed_kernel", lambda: _FakeKernel())

    # torch._neg_view([-1, -3]) is contiguous with raw storage [-1, -3] but logical values [1, 3].
    neg_valid = torch._neg_view(torch.tensor([-1, -3], dtype=torch.int64))
    assert neg_valid.is_neg() and neg_valid.is_contiguous()
    got_valid = ops.pqx_uva_embedding(_FakeAcceleratorTensor(neg_valid, dev0), w_uva)
    assert torch.equal(got_valid, table.index_select(0, torch.tensor([1, 3])))

    # torch._neg_view([1, 2]) has raw storage [1, 2] but logical values [-1, -2] (OOB -> must zero!).
    neg_oob = torch._neg_view(torch.tensor([1, 2], dtype=torch.int64))
    assert neg_oob.is_neg() and neg_oob.is_contiguous()
    got_oob = ops.pqx_uva_embedding(_FakeAcceleratorTensor(neg_oob, dev0), w_uva)
    assert torch.equal(got_oob, torch.zeros((2, 4), dtype=torch.bfloat16))
    assert seen_flats == [[1, 3], [-1, -2]]


def test_pqx_uva_embedding_int16_narrow_block_config_and_4gib_canary_rows(monkeypatch):
    import torch
    from vllm_pqx import ops

    # Narrow row widths pick smaller BLOCK_D / num_warps for int16 PLE rows (D=33/65) while keeping 1024 for wide tables.
    assert ops._uva_block_config(33) == (64, 2)
    assert ops._uva_block_config(65) == (128, 2)
    assert ops._uva_block_config(128) == (128, 2)
    assert ops._uva_block_config(256) == (256, 4)
    assert ops._uva_block_config(2048) == (1024, 8)

    # Canary rows probe 4/8/16 GiB byte crossings when table size exceeds those boundaries.
    assert ops._uva_canary_rows(1024, 66) == [0, 512, 1023]
    k4_rows = 160_000_512
    k4_probes = ops._uva_canary_rows(k4_rows, 66)  # ~9.84 GiB -> crosses 4 GiB and 8 GiB
    b4 = (4 << 30) // 66
    b8 = (8 << 30) // 66
    assert {0, k4_rows // 2, k4_rows - 1, b4 - 1, b4, b4 + 1, b8 - 1, b8, b8 + 1} <= set(k4_probes)
    k8_probes = ops._uva_canary_rows(k4_rows, 130)  # ~19.37 GiB -> crosses 4, 8, and 16 GiB
    b16 = (16 << 30) // 130
    assert {b16 - 1, b16, b16 + 1} <= set(k8_probes)

    # int16 UVA gather launches with narrow BLOCK_D=64, num_warps=2 and zeros OOB (-1, rows, extreme ints).
    _, _, _FakeAcceleratorTensor = _make_uva_test_types()
    dev0 = torch.device("cuda", 0)
    table = torch.arange(16 * 33, dtype=torch.int16).reshape(16, 33).contiguous()
    w_uva = _FakeAcceleratorTensor(table, dev0)
    orig_empty = torch.empty

    def _fake_empty(size, *, dtype=None, device=None, **kwargs):
        if device is not None and torch.device(device).type == "cuda":
            return orig_empty(size, dtype=dtype, device="cpu", **kwargs)
        return orig_empty(size, dtype=dtype, device=device, **kwargs)

    launch_meta = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(flat, w, out, vocab_size, *, D, BLOCK_D, num_warps):
                launch_meta.append((grid, D, BLOCK_D, num_warps))
                for r, tid in enumerate(flat._host.tolist()):
                    if 0 <= tid < vocab_size:
                        out[r].copy_(w._host[tid])
                    else:
                        out[r].zero_()
            return _launch

    monkeypatch.setattr(torch, "empty", _fake_empty)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: ops.contextlib.nullcontext())
    monkeypatch.setattr(ops, "_get_uva_embed_kernel", lambda: _FakeKernel())

    ids_host = torch.tensor([0, 15, -1, 16, -(1 << 60), 1 << 60], dtype=torch.int64)
    got = ops.pqx_uva_embedding(_FakeAcceleratorTensor(ids_host, dev0), w_uva)
    assert got.dtype == torch.int16 and got.shape == (6, 33)
    assert torch.equal(got[0], table[0]) and torch.equal(got[1], table[15])
    assert torch.equal(got[2:], torch.zeros((4, 33), dtype=torch.int16))
    assert launch_meta == [((6, 1), 33, 64, 2)]


def test_apply_rename_mapper_rejects_duplicate_tensor_destinations(runtime, tmp_path):
    import torch

    extra = {
        "a.expert_bias": ("BF16", [16], bytes(32)),
        "b.bias": ("BF16", [16], bytes(32)),
    }
    cfg = configured(runtime, write(tmp_path, dense() | extra))
    before_names = dict((k, (v.name, v.mapped_key)) for k, v in cfg.checkpoint.leaves.items())
    mapper = runtime.mapper({"a.expert_bias": "b.bias"})
    with pytest.raises(ValueError, match="collided tensor destination b.bias"):
        cfg.apply_vllm_mapper(mapper)
    # Atomic failure: no leaf was partially renamed or mutated.
    assert {k: (v.name, v.mapped_key) for k, v in cfg.checkpoint.leaves.items()} == before_names

    # _verify_model also rejects duplicate destinations produced by child mappers, while permitting stacked_raw.
    child_dir = tmp_path / "child_collision"
    child_dir.mkdir()
    cfg2 = configured(runtime, write(child_dir, dense() | {
        "sub.a.weight": ("BF16", [4], bytes(8)),
        "sub.b.weight": ("BF16", [4], bytes(8)),
    }))
    cfg2.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    model = torch.nn.Module()
    model.sub = torch.nn.Module()
    model.sub.hf_to_vllm_mapper = runtime.mapper({"a.weight": "b.weight"})
    model.sub.b = torch.nn.Module()
    model.sub.b.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)))
    with pytest.raises(ValueError, match="duplicate model destination sub.b.weight"):
        cfg2.verify_complete_consumption(model)

    # Stacked raw registration remains permitted when both keys are explicitly registered.
    stacked_dir = tmp_path / "stacked_ok"
    stacked_dir.mkdir()
    cfg3 = configured(runtime, write(stacked_dir, dense() | {
        "layer.down.weight": ("BF16", [4], bytes(8)),
        "layer.inject.weight": ("BF16", [4], bytes(8)),
    }))
    cfg3.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg3.register_stacked_raw("layer.fused.weight", ("layer.down.weight", "layer.inject.weight"))
    model3 = torch.nn.Module()
    model3.layer = torch.nn.Module()
    model3.layer.fused = torch.nn.Module()
    model3.layer.fused.register_parameter("weight", torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16)))
    cfg3.verify_complete_consumption(model3)


def test_partial_exclusion_on_fused_linear_fails_closed(runtime, tmp_path):
    # Case 1: gate_proj present, up_proj excluded & absent -> partial exclusion on fused gate_up_proj fails closed.
    r1 = tmp_path / "partial"
    r1.mkdir()
    write(r1, dense("model.layers.0.mlp.gate_proj"),
          changes=dict(excluded_components=["model.layers.0.mlp.up_proj"]))
    cfg1 = configured(runtime, r1)
    cfg1.packed_modules_mapping["gate_up_proj"] = ["gate_proj", "up_proj"]
    with pytest.raises(ValueError, match="missing checkpoint leaves"):
        cfg1.get_quant_method(runtime.linear.MergedColumnParallelLinear(), "model.layers.0.mlp.gate_up_proj")

    # Case 2: both sub-projections excluded & absent individually, but fused module prefix itself is NOT excluded -> fails closed.
    r2 = tmp_path / "both_sub_only"
    r2.mkdir()
    write(r2, dense(), changes=dict(excluded_components=[
        "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj",
    ]))
    cfg2 = configured(runtime, r2)
    cfg2.packed_modules_mapping["gate_up_proj"] = ["gate_proj", "up_proj"]
    with pytest.raises(ValueError, match="missing checkpoint leaves"):
        cfg2.get_quant_method(runtime.linear.MergedColumnParallelLinear(), "model.layers.0.mlp.gate_up_proj")

    # Case 3: entire parent component excluded & all components absent -> unquantized fallback allowed.
    r3 = tmp_path / "whole_excluded"
    r3.mkdir()
    write(r3, dense(), changes=dict(excluded_components=["model.vision_tower"]))
    cfg3 = configured(runtime, r3)
    cfg3.packed_modules_mapping["gate_up_proj"] = ["gate_proj", "up_proj"]
    cfg3.apply_vllm_mapper(runtime.mapper({"model.vision_tower.": "vision_encoder."}))
    assert isinstance(
        cfg3.get_quant_method(runtime.linear.MergedColumnParallelLinear(), "vision_encoder.blocks.0.gate_up_proj"),
        runtime.linear.UnquantizedLinearMethod,
    )


def test_verify_model_rejects_aliased_parameter_and_buffer_destinations(runtime, tmp_path):
    import torch

    # Two distinct parameter names aliasing the SAME nn.Parameter object fail closed unless stacked_raw.
    p_dir = tmp_path / "alias_param"
    p_dir.mkdir()
    cfg = configured(runtime, write(p_dir, dense() | {
        "a.weight": ("BF16", [4], bytes(8)),
        "b.weight": ("BF16", [4], bytes(8)),
    }))
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    shared_param = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    model = torch.nn.Module()
    model.a = torch.nn.Module()
    model.b = torch.nn.Module()
    model.a.register_parameter("weight", shared_param)
    model.b.register_parameter("weight", shared_param)
    with pytest.raises(ValueError, match="duplicate model destination b.weight \\(aliases a.weight\\)"):
        cfg.verify_complete_consumption(model)

    # Two distinct buffer names aliasing the SAME buffer tensor also fail closed.
    b_dir = tmp_path / "alias_buf"
    b_dir.mkdir()
    cfg_b = configured(runtime, write(b_dir, dense() | {
        "a.weight": ("BF16", [4], bytes(8)),
        "a.e_score_correction_bias": ("BF16", [4], bytes(8)),
        "b.weight": ("BF16", [4], bytes(8)),
        "b.e_score_correction_bias": ("BF16", [4], bytes(8)),
    }))
    cfg_b.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg_b._buffer_keys.update(("a.e_score_correction_bias", "b.e_score_correction_bias"))
    shared_buf = torch.zeros(4, dtype=torch.bfloat16)
    model_b = torch.nn.Module()
    model_b.a = torch.nn.Module()
    model_b.b = torch.nn.Module()
    model_b.a.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)))
    model_b.b.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)))
    model_b.a.register_buffer("e_score_correction_bias", shared_buf)
    model_b.b.register_buffer("e_score_correction_bias", shared_buf)
    with pytest.raises(
        ValueError,
        match="duplicate model destination b.e_score_correction_bias \\(aliases a.e_score_correction_bias\\)",
    ):
        cfg_b.verify_complete_consumption(model_b)

    # Cross-type alias: the SAME nn.Parameter registered as BOTH a parameter and a buffer fails closed!
    x_dir = tmp_path / "alias_cross_type"
    x_dir.mkdir()
    cfg_x = configured(runtime, write(x_dir, dense() | {
        "a.weight": ("BF16", [4], bytes(8)),
        "b.weight": ("BF16", [4], bytes(8)),
        "b.e_score_correction_bias": ("BF16", [4], bytes(8)),
    }))
    cfg_x.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg_x._buffer_keys.add("b.e_score_correction_bias")
    shared_cross = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    model_x = torch.nn.Module()
    model_x.a = torch.nn.Module()
    model_x.b = torch.nn.Module()
    model_x.a.register_parameter("weight", shared_cross)
    model_x.b.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)))
    model_x.b.register_buffer("e_score_correction_bias", shared_cross)
    with pytest.raises(ValueError, match="duplicate model destination b.e_score_correction_bias \\(aliases a.weight\\)"):
        cfg_x.verify_complete_consumption(model_x)

    # Two independent stacked destinations whose parameters alias the SAME nn.Parameter object fail closed!
    s_dir = tmp_path / "alias_two_stacks"
    s_dir.mkdir()
    cfg_s = configured(runtime, write(s_dir, dense() | {
        "s1.a.weight": ("BF16", [4], bytes(8)),
        "s1.b.weight": ("BF16", [4], bytes(8)),
        "s2.a.weight": ("BF16", [4], bytes(8)),
        "s2.b.weight": ("BF16", [4], bytes(8)),
    }))
    cfg_s.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    cfg_s.register_stacked_raw("s1.fused.weight", ("s1.a.weight", "s1.b.weight"))
    cfg_s.register_stacked_raw("s2.fused.weight", ("s2.a.weight", "s2.b.weight"))
    shared_stack = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
    model_s = torch.nn.Module()
    model_s.s1 = torch.nn.Module()
    model_s.s1.fused = torch.nn.Module()
    model_s.s1.fused.register_parameter("weight", shared_stack)
    model_s.s2 = torch.nn.Module()
    model_s.s2.fused = torch.nn.Module()
    model_s.s2.fused.register_parameter("weight", shared_stack)
    with pytest.raises(ValueError, match="duplicate model destination s2.fused.weight \\(aliases s1.fused.weight\\)"):
        cfg_s.verify_complete_consumption(model_s)


def test_partial_exclusion_on_expert_group_fails_closed(runtime, tmp_path):
    # Case 1: expert 0 excluded & stripped, expert 1 present (unquantized) -> fails closed!
    r1 = tmp_path / "exp_partial_stripped"
    r1.mkdir()
    write(r1, dense() | {
        "model.layers.0.mlp.experts.1.gate_proj.weight": ("BF16", [4, 4], bytes(32)),
        "model.layers.0.mlp.experts.1.up_proj.weight": ("BF16", [4, 4], bytes(32)),
        "model.layers.0.mlp.experts.1.down_proj.weight": ("BF16", [4, 4], bytes(32)),
    }, changes=dict(excluded_components=["model.layers.0.mlp.experts.0"]))
    cfg1 = configured(runtime, r1)
    with pytest.raises(ValueError, match="partial exclusion on expert group"):
        cfg1.get_quant_method(runtime.experts(), "model.layers.0.mlp.experts")

    # Case 2: expert 0 excluded (present in checkpoint) & expert 1 active -> fails closed!
    r2 = tmp_path / "exp_partial_unstripped"
    r2.mkdir()
    write(r2, dense() | {
        "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [4, 4], bytes(32)),
        "model.layers.0.mlp.experts.1.gate_proj.weight": ("BF16", [4, 4], bytes(32)),
    }, changes=dict(excluded_components=["model.layers.0.mlp.experts.0"]))
    cfg2 = configured(runtime, r2)
    with pytest.raises(ValueError, match="partial exclusion on expert group"):
        cfg2.get_quant_method(runtime.experts(), "model.layers.0.mlp.experts")

    # Case 2b: leaf-level exclude_leaves() (without excluded_components) excluding a subset of an expert group -> fails closed!
    r2b = tmp_path / "exp_partial_leaf_only"
    r2b.mkdir()
    write(r2b, dense() | {
        "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [4, 4], bytes(32)),
        "model.layers.0.mlp.experts.1.gate_proj.weight": ("BF16", [4, 4], bytes(32)),
    })
    cfg2b = configured(runtime, r2b)
    cfg2b.exclude_leaves(["model.layers.0.mlp.experts.0.gate_proj"], reason="partial_test")
    with pytest.raises(ValueError, match="partial exclusion on expert group"):
        cfg2b.get_quant_method(runtime.experts(), "model.layers.0.mlp.experts")

    # Case 3: whole parent component excluded & all expert leaves stripped -> unquantized fallback allowed.
    r3 = tmp_path / "exp_whole_excluded"
    r3.mkdir()
    write(r3, dense(), changes=dict(excluded_components=["model.vision_tower"]))
    cfg3 = configured(runtime, r3)
    method = cfg3.get_quant_method(runtime.experts(), "model.vision_tower.layers.0.mlp.experts")
    assert method[0] == "plain"


def test_config_embed_mode_auto_placement_discrete_vs_uma_and_tied(runtime, tmp_path, monkeypatch):
    """Non-Qwen4 PQX_EMBED_MODE=auto offloads embed_tokens to UVA host_ram on tight discrete GPUs
    while staying resident on UMA, roomy discrete GPUs, TP-sharded roomy ranks, tied heads, and explicit resident."""
    import vllm_pqx.config as cfg_mod
    from vllm_pqx.tiering import HostTopology

    GB = 1 << 30
    emb_key = "model.embed_tokens.weight"
    head_key = "lm_head.weight"
    untied_dir = tmp_path / "untied_muse"
    untied_dir.mkdir()
    write(
        untied_dir,
        dense() | {
            emb_key: ("BF16", [8, 16], bytes(8 * 16 * 2)),
            head_key: ("BF16", [8, 16], bytes(8 * 16 * 2)),
        },
        config={"tie_word_embeddings": False},
    )

    def _make_cfg(embed_bytes=int(2.505 * GB), body_bytes=int(7.749 * GB)):
        cfg = configured(runtime, untied_dir)
        cfg.checkpoint.leaves["model.embed_tokens"].stored_tensors[emb_key]["n_bytes"] = embed_bytes
        cfg.checkpoint.leaves[NAME].stored_tensors[NAME + ".ext.trellis"]["n_bytes"] = body_bytes
        return cfg

    monkeypatch.delenv("PQX_EMBED_MODE", raising=False)
    monkeypatch.setattr(cfg_mod, "_current_tp_size", lambda: 1)
    runtime.module("vllm.config", get_current_vllm_config=lambda: SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=0.90),
    ))

    # 1. Tight 10 GB discrete GPU (e.g., RTX 3080 serving Muse Glimmer t0-10gb) -> auto chooses host_ram!
    topo_10g = HostTopology(False, int(9.5 * GB), 32 * GB, device_total_bytes=10 * GB)
    monkeypatch.setattr(cfg_mod, "detect_host_topology", lambda: topo_10g)
    for env_val in (None, "auto"):
        if env_val is None:
            monkeypatch.delenv("PQX_EMBED_MODE", raising=False)
        else:
            monkeypatch.setenv("PQX_EMBED_MODE", env_val)
        cfg = _make_cfg()
        method = cfg.get_quant_method(runtime.embedding(), "model.embed_tokens")
        assert method is not None and method.requires_device_loading is False
        assert cfg._embed_placement_decision is not None and cfg._embed_placement_decision.mode == "host_ram"

    # 2. 16 GB discrete GPU respects gpu_memory_utilization: 0.90 stays resident, 0.65 offloads to host_ram.
    topo_16g = HostTopology(False, int(15.8 * GB), 32 * GB, device_total_bytes=16 * GB)
    monkeypatch.setattr(cfg_mod, "detect_host_topology", lambda: topo_16g)
    cfg_16g_hi = _make_cfg()
    assert cfg_16g_hi.get_quant_method(runtime.embedding(), "model.embed_tokens") is None
    assert cfg_16g_hi._embed_placement_decision.mode == "resident"

    runtime.module("vllm.config", get_current_vllm_config=lambda: SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=0.65),
    ))
    cfg_16g_lo = _make_cfg()
    method_16g_lo = cfg_16g_lo.get_quant_method(runtime.embedding(), "model.embed_tokens")
    assert method_16g_lo is not None and cfg_16g_lo._embed_placement_decision.mode == "host_ram"

    # Explicit kv_cache_memory_bytes overrides gpu_memory_utilization estimate.
    runtime.module("vllm.config", get_current_vllm_config=lambda: SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=2 * GB, gpu_memory_utilization=0.65),
    ))
    cfg_16g_kv = _make_cfg()
    assert cfg_16g_kv.get_quant_method(runtime.embedding(), "model.embed_tokens") is None
    assert cfg_16g_kv._embed_placement_decision.mode == "resident"

    # 3. Roomy 24 GB discrete GPU -> stays resident.
    topo_24g = HostTopology(False, 23 * GB, 64 * GB, device_total_bytes=24 * GB)
    monkeypatch.setattr(cfg_mod, "detect_host_topology", lambda: topo_24g)
    cfg_24g = _make_cfg()
    assert cfg_24g.get_quant_method(runtime.embedding(), "model.embed_tokens") is None
    assert cfg_24g._embed_placement_decision.mode == "resident"

    # 4. UMA 128 GB (e.g., GB10) and unknown/CPU topology -> stay resident.
    for topo in (
        HostTopology(True, 100 * GB, 100 * GB, device_total_bytes=128 * GB),
        HostTopology(None, 0, 64 * GB),
    ):
        monkeypatch.setattr(cfg_mod, "detect_host_topology", lambda _t=topo: _t)
        cfg_u = _make_cfg()
        assert cfg_u.get_quant_method(runtime.embedding(), "model.embed_tokens") is None
        assert cfg_u._embed_placement_decision.mode == "resident"

    # 5. TP=2 on tight 10 GB discrete GPU shards body + embed -> stays resident.
    monkeypatch.setattr(cfg_mod, "detect_host_topology", lambda: topo_10g)
    monkeypatch.setattr(cfg_mod, "_current_tp_size", lambda: 2)
    cfg_tp2 = _make_cfg()
    assert cfg_tp2.get_quant_method(runtime.embedding(), "model.embed_tokens") is None
    assert cfg_tp2._embed_placement_decision.mode == "resident"
    monkeypatch.setattr(cfg_mod, "_current_tp_size", lambda: 1)

    # 6. Explicit PQX_EMBED_MODE=resident override stays resident even on tight 10 GB discrete GPU.
    monkeypatch.setenv("PQX_EMBED_MODE", "resident")
    cfg_res = _make_cfg()
    assert cfg_res.get_quant_method(runtime.embedding(), "model.embed_tokens") is None
    assert cfg_res._embed_placement_decision is None

    # 7. Tied embedding on tight 10 GB discrete GPU stays resident under auto without raising.
    monkeypatch.setenv("PQX_EMBED_MODE", "auto")
    tied_dir = tmp_path / "tied_muse"
    tied_dir.mkdir()
    write(tied_dir, dense() | {emb_key: ("BF16", [8, 16], bytes(8 * 16 * 2))},
          config={"tie_word_embeddings": True})
    tied_cfg = configured(runtime, tied_dir)
    tied_cfg.checkpoint.leaves["model.embed_tokens"].stored_tensors[emb_key]["n_bytes"] = int(2.505 * GB)
    tied_cfg.checkpoint.leaves[NAME].stored_tensors[NAME + ".ext.trellis"]["n_bytes"] = int(7.749 * GB)
    assert tied_cfg.get_quant_method(runtime.embedding(), "model.embed_tokens") is None
    assert tied_cfg._embed_placement_decision is None


@pytest.fixture(scope="module")
def wire_schema():
    from jsonschema import Draft202012Validator

    return Draft202012Validator(json.loads((Path(__file__).parents[1] / "docs/pqx_config.schema.json").read_text()))


@pytest.mark.parametrize("rate,q", tuple(zip(QUARTER_RATES, (2, 3, 5, 7))))
@pytest.mark.parametrize("layout", ["tensor_storage", "default", "override"])
def test_v11_rates_and_tp(tmp_path, wire_schema, rate, q, layout):
    from vllm_pqx import tp_spans

    data = payload(NAME, 32, 32, rate)
    leaf = dict(descriptor(rate), tile_words=4 * q, logical_shape=[32, 32])
    checkpoint(tmp_path, data, {NAME: leaf}, tokens=(QUARTER,), changes=V11)
    if layout == "default":
        compact(tmp_path, descriptor(rate))
    if layout == "override":
        compact(tmp_path, descriptor(1), leaf_overrides={NAME: {"bits_per_weight": rate, "tile_words": 4 * q}})
    ck = spec.load_and_validate_checkpoint(tmp_path)
    plan = ck.leaves[NAME].plan
    assert plan.k4 == q and plan.tile_words == 4 * q and QUARTER in ck.must_understand
    with pytest.raises(ValueError, match="ABI 1"):
        _ = plan.k2
    wire_schema.validate(ck.raw_qcfg)
    with pytest.raises(ValueError, match="unsupported"):
        spec.load_and_validate_checkpoint(tmp_path, supported_tokens=spec.RESERVED_MUST_UNDERSTAND_TOKENS)
    old = dict(ck.raw_qcfg, format_version="1.0", compat_profile="pqx-1.0", must_understand=["urtq1", "custom_rotation"])
    assert not wire_schema.is_valid(old)
    with pytest.raises(ValueError, match="bits_per_weight"):
        spec.validate_raw_quant_config(old)
    header, length = tp_spans.read_safetensors_header(tmp_path / MODEL)
    spans = tp_spans.plan_leaf_spans(ck.leaves[NAME], header, length, axis="row", tp_rank=1, tp_size=2)
    with (tmp_path / MODEL).open("rb") as file:
        shard_data = tp_spans.assemble_span_bytes(file, spans)
    assert shard_data[NAME + ".ext.trellis"] == data[NAME + ".ext.trellis"][2][16 * q:]


@pytest.mark.parametrize("version", [None, "1.0", "1.1"])
@pytest.mark.parametrize("profile", [None, "pqx-1.0", "pqx-1.1"])
@pytest.mark.parametrize("token", [None, False, True])
def test_v11_negotiation(runtime, wire_schema, version, profile, token):
    q = dict(quant_method="pqx", codebook="urtq1_cubic", bits=0.5, tensor_storage={NAME: descriptor(0.5)})
    if version:
        q["format_version"] = version
    if profile:
        q["compat_profile"] = profile
    if token is not None:
        q["must_understand"] = ["urtq1", "custom_rotation"] + ([QUARTER] if token else [])
    if (version, profile, token) == ("1.1", "pqx-1.1", True):
        wire_schema.validate(q)
        assert runtime.config.from_config(q).raw_qcfg == q
    else:
        assert not wire_schema.is_valid(q)
        with pytest.raises(ValueError):
            runtime.config.from_config(q)


@pytest.mark.parametrize("bad", [0.6, 1.3, 7.5, 1.0, True, False, "0.5", None, [], {}, math.nan, math.inf, -math.inf])
def test_v11_no_rounding_or_coercion(tmp_path, bad):
    with pytest.raises(ValueError, match="bits_per_weight"):
        spec_ext.bpw_to_k4(bad)
    data = payload("a", rate=0.5) | payload("b", rate=1)
    checkpoint(tmp_path, data, {"a": descriptor(0.5), "b": descriptor(bad)}, tokens=(QUARTER,), changes=V11)
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(tmp_path)


def test_v11_requires_an_effective_new_rate(tmp_path, wire_schema):
    data = payload(NAME, rate=1)
    checkpoint(tmp_path, data, {NAME: descriptor(1.0)})
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].plan.k2 == 2
    checkpoint(tmp_path, data, {NAME: descriptor(1)}, tokens=(QUARTER,), changes=V11)
    assert not wire_schema.is_valid(json.loads((tmp_path / QCFG).read_text()))
    with pytest.raises(ValueError, match="quarter-rate"):
        spec.load_and_validate_checkpoint(tmp_path)
    compact(tmp_path, descriptor(0.75), leaf_overrides={NAME: {"bits_per_weight": 1}})
    with pytest.raises(ValueError, match="effective"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("key", ["head_bits", "mtp_bits"])
def test_v11_excludes_heads_and_mtp(tmp_path, wire_schema, key):
    name = "lm_head" if key == "head_bits" else "model.mtp.layers.0.proj"
    checkpoint(tmp_path, payload(name, rate=0.75), {name: descriptor(0.75)}, tokens=(QUARTER,), changes=V11)
    with pytest.raises(ValueError, match="quarter rates"):
        spec.load_and_validate_checkpoint(tmp_path)
    assert not wire_schema.is_valid(json.loads((tmp_path / QCFG).read_text()))
    q = json.loads((tmp_path / "config.json").read_text())["quantization_config"]
    wire_schema.validate(q)
    for value in (0.5, 0.75, True):
        bad = q | {key: value}
        assert not wire_schema.is_valid(bad)
        with pytest.raises(ValueError, match=key):
            spec.validate_raw_quant_config(bad)


@pytest.mark.parametrize("bad", ["shape", "dtype", "words", "fraction", "marker", "scale", "logical", "codec", "extra"])
def test_v11_bad_inventory(tmp_path, bad):
    leaf = dict(descriptor(0.75), tile_words=12, logical_shape=[16, 32])
    data = payload(NAME, rate=0.5 if bad == "shape" else 0.75)
    if bad == "dtype":
        data[NAME + ".ext.trellis"] = ("F16", [1, 2, 12], bytes(48))
    elif bad == "marker":
        data[NAME + ".urtq1"] = ("I32", [], bytes(4))
    elif bad == "scale":
        data[NAME + ".sv"] = ("BF16", [32], bytes(64))
    else:
        leaf.update({"words": {"tile_words": 8}, "fraction": {"tile_words": 12.0}, "logical": {"logical_shape": [15, 32]},
                     "codec": {"quant_format": "bf16"}, "extra": {"unknown": True}}.get(bad, {}))
    checkpoint(tmp_path, data, {NAME: leaf}, tokens=(QUARTER,), changes=V11)
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("compression", ["json", "gz"])
def test_v11_decimal_cannot_round_to_an_admitted_rate(tmp_path, compression):
    checkpoint(tmp_path, payload(NAME, rate=0.5), {NAME: descriptor(0.5)}, tokens=(QUARTER,), changes=V11)
    path = tmp_path / QCFG
    data = path.read_bytes().replace(b'"bits_per_weight": 0.5', b'"bits_per_weight": 0.5000000000000000001')
    if compression == "gz":
        path.unlink()
        (tmp_path / (QCFG + ".gz")).write_bytes(gzip.compress(data))
    else:
        path.write_bytes(data)
    with pytest.raises(ValueError, match="bits_per_weight"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_v11_schema_pairs_widths_with_rates(wire_schema):
    q = dict(quant_method="pqx", codebook="urtq1_cubic", bits=0.5, must_understand=["urtq1", "custom_rotation", QUARTER],
             tensor_storage={"expert": descriptor(0.5)}, **V11)
    for rate, words in [(0.5, 8), (0.75, 12), (1, 16), (1.25, 20), (1.5, 24), (1.75, 28), (8, 128)]:
        leaf = q["tensor_storage"][NAME] = dict(descriptor(rate), tile_words=words)
        wire_schema.validate(q)
        leaf["tile_words"] = 12 if words == 8 else 8
        assert not wire_schema.is_valid(q)


@pytest.mark.parametrize("missing", ["per_expert_mixed_k", "split_gate_up_k", "bf16_scales"])
def test_v11_requires_existing_expert_tokens(tmp_path, missing):
    rates = {"experts.0.w1": 0.5, "experts.0.w3": 0.75, "experts.1.w1": 1.5}
    data = {k: v for name, rate in rates.items() for k, v in payload(name, rate=rate, scale="bf16").items()}
    tokens = ["urtq1", "custom_rotation", QUARTER, "per_expert_mixed_k", "split_gate_up_k", "bf16_scales"]
    checkpoint(tmp_path, data, {name: descriptor(rate, "bf16") for name, rate in rates.items()},
               changes=dict(V11, must_understand=[t for t in tokens if t != missing]))
    with pytest.raises(ValueError, match=missing):
        spec.load_and_validate_checkpoint(tmp_path)
