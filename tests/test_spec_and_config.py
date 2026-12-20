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

from _checkpoint import (INDEX, MODEL, NAME, PAD, QCFG, change, configured, dense, descriptors, ple, ple_table, shard,
                         write)


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("fallback", ["no_file", "no_storage", None])
def test_valid(tmp_path, legacy, fallback):
    write(tmp_path, legacy=legacy)
    if fallback and not legacy:
        if fallback == "no_file":
            (tmp_path / QCFG).unlink()
        else:
            change(tmp_path / QCFG, lambda q: q.pop("tensor_storage"))
        with pytest.raises(ValueError, match="tensor_storage"):
            spec.load_and_validate_checkpoint(tmp_path)
        return
    if fallback == "no_file":
        (tmp_path / QCFG).unlink()
    else:
        if legacy:
            change(tmp_path / QCFG, lambda q: q.update(avg_bits=q.pop("bits")))
        if fallback:
            change(tmp_path / QCFG, lambda q: q.pop("tensor_storage"))
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert ck.is_superset is not legacy
    assert ck.compat_profile == spec.COMPAT_STRICT
    assert ck.bits == 3.25 and "avg_bits" not in ck.raw_qcfg
    leaf = ck.leaves[NAME]
    assert (leaf.bits_per_weight, leaf.in_pad, leaf.out_pad) == (3, 128, 128)
    assert ck.physical_non_pad_keys == set(dense())


def test_optional_stored_tensors(tmp_path):
    write(tmp_path, edit=lambda s: s[NAME].pop("stored_tensors"))
    with pytest.raises(ValueError, match="stored_tensors"):
        spec.load_and_validate_checkpoint(tmp_path)
    data = ple(tmp_path)
    expected = descriptors(dense() | data)
    for name in (NAME, "ple"):
        change(tmp_path / QCFG, lambda q: q["tensor_storage"][name].pop("stored_tensors"))
        ck = spec.load_and_validate_checkpoint(tmp_path)
        assert ck.leaves[name].stored_tensors == expected[name]["stored_tensors"]


@pytest.mark.parametrize("bad", [None, {}, "mismatch", "partial"])
def test_explicit_stored_tensors(tmp_path, bad):
    write(tmp_path, extended=True)
    stored = descriptors(dense())[NAME]["stored_tensors"]
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].stored_tensors == stored
    if bad == "mismatch":
        stored[NAME + ".suh"]["shape"] = [64]
    elif bad == "partial":
        del stored[NAME + ".svh"]
    else:
        stored = bad
    change(tmp_path / QCFG, lambda q: q["tensor_storage"][NAME].update(stored_tensors=stored))
    with pytest.raises(ValueError, match="stored_tensors"):
        spec.load_and_validate_checkpoint(tmp_path)


DEFAULTS = dict(quant_format="mul1", bits_per_weight=3, mul1_multiplier=2212286765)


def compact(root, defaults=DEFAULTS, **fields):
    def edit(q):
        del q["tensor_storage"]
        q.update(leaf_defaults=defaults, **fields)
    change(root / QCFG, edit)
    return root


def test_uniform_defaults(tmp_path):
    write(tmp_path, dense() | dense("other") | {PAD: ("U8", [3], bytes(3))}, extended=True,
          index=True, changes=dict(must_understand=["pad_tensors"]))
    ck = spec.load_and_validate_checkpoint(compact(tmp_path))
    assert ck.leaves.keys() == {NAME, "other"}
    for name, leaf in ck.leaves.items():
        assert leaf.plan.bits_per_weight == 3 and leaf.stored_tensors.keys() == dense(name).keys()


def test_nested_defaults(tmp_path):
    defaults = dict(DEFAULTS, quant_format="rtq1", rotation=dict(sides="in_only"),
                    compute_hint=dict(prefill_activation="fp16", out_dtype="fp16"))
    override = dict(quant_format="rtq1", rotation=dict(scale_dtype="bf16"), compute_hint=dict(out_dtype="fp32"))
    tensors = dense(ext=True) | dense("other", ext=True)
    for suffix in (".suh", ".svh"):
        tensors[NAME + suffix] = ("BF16", [128], bytes(256))
    write(tmp_path, tensors, extended=True, changes=dict(must_understand=["rtq1", "custom_rotation", "bf16_scales"]))
    ck = spec.load_and_validate_checkpoint(compact(tmp_path, defaults, leaf_overrides={NAME: override}))
    assert ck.leaves[NAME].rotation == dict(spec.DEFAULT_TRELLIS_ROTATION, sides="in_only", scale_dtype="bf16")
    assert ck.leaves[NAME].compute_hint == dict(prefill_activation="fp16", out_dtype="fp32")
    assert ck.leaves["other"].rotation["scale_dtype"] == "fp16"
    assert ck.leaves["other"].compute_hint["out_dtype"] == "fp16"


def test_format_switch(tmp_path):
    data = dense() | {"norm.weight": ("BF16", [8], bytes(16)), "router.weight": ("F32", [8], bytes(32)),
                      "proj.weight": ("F8_E4M3", [8, 8], bytes(64)), "proj.weight_scale": ("F32", [8, 1], bytes(32))}
    changes = dict(must_understand=["native_fp8_fp4"], compute_hint={"out_dtype": "fp32"})
    write(tmp_path, data, extended=True, changes=changes)
    overrides = dict(norm={"quant_format": "bf16"}, router={"quant_format": None},
                     proj=dict(quant_format="fp8_e4m3", scale_strategy="channel"))
    defaults = dict(DEFAULTS, compute_hint={"out_dtype": "fp16"}, rotation=spec.DEFAULT_TRELLIS_ROTATION)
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
    compact(write(tmp_path, extended=True), defaults, leaf_overrides=overrides)
    with pytest.raises(ValueError, match="leaf_defaults|leaf_overrides"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("fields,keep", [({}, False), (dict(leaf_overrides={}), False),
                                         (dict(leaf_defaults=DEFAULTS), True), (dict(leaf_overrides={}), True)])
def test_sidecar_exclusivity(tmp_path, fields, keep):
    write(tmp_path, extended=True)
    if not keep:
        change(tmp_path / QCFG, lambda q: q.pop("tensor_storage"))
    change(tmp_path / QCFG, lambda q: q.update(fields))
    with pytest.raises(ValueError, match="tensor_storage|leaf_defaults"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("legacy", [False, True])
def test_strict_forbids_defaults(tmp_path, legacy):
    compact(write(tmp_path, legacy=legacy))
    with pytest.raises(ValueError, match="leaf_defaults"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("key", ["tensor_storage", "leaf_defaults", "leaf_overrides"])
def test_summary_excludes_leaf_metadata(tmp_path, key):
    spec.check_parity({"bits": 3}, {"bits": 3, key: {}})
    write(tmp_path, extended=True)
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
    path, raw = compressed(compact(write(tmp_path, extended=True)))
    monkeypatch.setattr(spec_ext, "MAX_METADATA_BYTES", len(raw))
    assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].has_mul1
    path.write_bytes(gzip.compress(raw + bytes(65536)))
    with pytest.raises(ValueError, match="limit"):
        spec.load_and_validate_checkpoint(tmp_path)
    path.write_bytes(gzip.compress(raw)[:-4])
    with pytest.raises(ValueError, match="gz"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("backend", [None, "compression.zstd", "zstandard"])
def test_zstd_metadata(tmp_path, monkeypatch, backend):
    _, raw = compressed(write(tmp_path, extended=True), ".zst")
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


@pytest.mark.parametrize("legacy", [False, True])
def test_strict_forbids_compression(tmp_path, legacy):
    compressed(write(tmp_path, legacy=legacy))
    with pytest.raises(ValueError, match="compressed"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_ambiguous_metadata(tmp_path):
    write(tmp_path, extended=True)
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
    validator = jsonschema.Draft202012Validator(schema)
    assert schema["$defs"]["canonicalPeriod16Mask"]["enum"] == list(spec_ext.CANONICAL_PERIOD16_MASKS)
    summary = dict(quant_method="pqx", bits=3, format_version="1.0", codebook="mul1",
                   compat_profile="pqx-1.0", must_understand=[])
    strict = dict(summary, compat_profile="exllamav3-1.7-strict")
    storage = {NAME: DEFAULTS}
    validator.validate(summary)
    validator.validate(dict(strict, tensor_storage=descriptors(dense())))
    validator.validate(dict(summary, tensor_storage=storage))
    validator.validate(dict(summary, leaf_defaults=DEFAULTS))
    validator.validate(dict(summary, leaf_defaults=DEFAULTS, leaf_overrides={
        NAME: dict(rotation={"sides": "in_out"}, compute_hint={"prefill_activation_terms": 2}),
        "norm": dict(quant_format=None)}))
    for bad in (dict(strict, tensor_storage=storage), dict(strict, leaf_defaults=DEFAULTS),
                dict(summary, tensor_storage=storage, leaf_defaults=DEFAULTS),
                dict(summary, tensor_storage=storage, leaf_overrides={}), dict(summary, leaf_overrides={}),
                dict(summary, leaf_defaults={"logical_shape": [1, 1]}),
                dict(summary, tensor_storage={NAME: {"stored_tensors": {}}}),
                dict(summary, compute_hint={"prefill_activation_terms": True})):
        assert not validator.is_valid(bad), bad

    for mask in (0x8888, 0x1111):
        leaf = dict(DEFAULTS, quant_format="rtq1", period16_mask=mask, bits_per_weight=2.25)
        for fields in (dict(tensor_storage={NAME: leaf}), dict(leaf_defaults=leaf),
                       dict(leaf_defaults=DEFAULTS, leaf_overrides={NAME: leaf})):
            q = dict(summary, **fields, must_understand=["rtq1", "period16_mask"])
            if mask == 0x1111:
                assert not validator.is_valid(q)
                assert not validator.is_valid(dict(q, must_understand=["rtq1", "arbitrary_period16_mask"]))
                q["must_understand"].append("arbitrary_period16_mask")
            validator.validate(q)


def test_no_physical_leaves(tmp_path):
    compact(write(tmp_path, {}, extended=True))
    with pytest.raises(ValueError, match="no non-pad"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_overridden_mask_still_needs_declaration(tmp_path):
    write(tmp_path, dense(k=2.5, ext=True), extended=True, changes=dict(must_understand=["rtq1"]))
    defaults = dict(DEFAULTS, quant_format="rtq1", bits_per_weight=2.5, period16_mask=0x5555)
    compact(tmp_path, defaults, leaf_overrides={NAME: {"period16_mask": 0xAAAA}})
    with pytest.raises(ValueError, match="arbitrary_period16_mask"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_indexed_padding(tmp_path):
    write(tmp_path, dense() | {PAD: ("U8", [7], bytes(7))}, extended=True,
          index=True, changes=dict(must_understand=["pad_tensors"], shard_alignment=dict(pad_tensors=True)))
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert set(ck.pad_tensors) == {PAD}
    assert ck.physical_non_pad_keys == set(dense())
    assert ck.must_understand == {"pad_tensors"}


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
        shard(path, dense(), lambda h: h[NAME + ".svh"].update(shape=[-1 if case == "negative" else 1]))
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
    keys = [f"layer.{i}.mul1" for i in range(320)]
    size = shard(path, dict.fromkeys(keys, ("I32", [], bytes.fromhex("2dd1dc83"))))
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
                with pytest.raises(ValueError, match=rf"^layer\.{i}\.mul1 invalid marker$"):
                    spec._read_shard(path)


@pytest.mark.parametrize("case", ["duplicate", "absent", "map", "total", "sidecar"])
def test_bad_index(tmp_path, case):
    write(tmp_path, index=True)
    def edit(obj):
        if case == "total":
            obj["metadata"]["total_size"] += 1
        elif case == "map":
            del obj["weight_map"][NAME + ".mul1"]
        else:
            name = spec.SIDECAR_NGRAM if case == "sidecar" else "second.safetensors"
            obj["weight_map"][NAME + ".mul1"] = name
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
    ple(tmp_path, strict=True)
    assert spec.load_and_validate_checkpoint(tmp_path).has_ngram_sidecar


@pytest.mark.parametrize("sidecar", [True, False])
def test_interleaved(tmp_path, sidecar):
    t = ("I16", [1, 2], bytes(4))
    data = {"ple.shard_0.trellis": t, PAD: ("U8", [1], bytes(1)), "ple.shard_1.trellis": t}
    write(tmp_path, dense() if sidecar else data, index=True, extended=True,
          changes=dict(must_understand=["pad_tensors"]))
    if sidecar:
        shard(tmp_path / spec.SIDECAR_NGRAM, data)
    with pytest.raises(ValueError, match="pad"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("missing", ["mul1", "trellis", "suh", "svh"])
def test_missing(tmp_path, missing):
    data = dense()
    del data[NAME + "." + missing]
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, data))


@pytest.mark.parametrize("extra", ["su", "sv", "mcg", "scale", "g_idx", "trellis_ext", "unknown"])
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
    write(tmp_path, edit=lambda s: s[NAME]["stored_tensors"][NAME + ".suh"].update({field: value}))
    with pytest.raises(ValueError, match="suh"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_marker_after_first_leaf(tmp_path):
    data = dense() | dense("other")
    data["other.mul1"] = ("I32", [], bytes(4))
    with pytest.raises(ValueError, match="other.mul1"):
        spec.load_and_validate_checkpoint(write(tmp_path, data))


@pytest.mark.parametrize("suffix,bad", [
    ("mul1", ("I32", [1], bytes(4))), ("svh", ("F16", [64], bytes(128))),
    ("suh", ("I16", [128], bytes(256))), ("bias", ("F16", [64], bytes(128))),
    ("trellis", ("I16", [8, 7, 48], bytes(5376))),
    ("trellis", ("F16", [8, 8, 48], bytes(6144)))])
def test_physical_type_and_shape(tmp_path, suffix, bad):
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, dense() | {NAME + "." + suffix: bad}))


@pytest.mark.parametrize("bad", [
    dict(format_version="1.1"), dict(format_version=None), dict(codebook="mcg"),
    dict(quant_method="other"), dict(compat_profile="bad"), dict(must_understand=["unknown"]),
    dict(must_understand=["rtq2"]), dict(must_understand=True),
    dict(compat_profile=spec.COMPAT_STRICT, shard_alignment={"pad_tensors": True}),
    dict(compat_profile=spec.COMPAT_STRICT, must_understand=["pad_tensors"])])
def test_bad_config(tmp_path, bad):
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(write(tmp_path, extended=True, changes=bad))


def test_parity(tmp_path):
    change(write(tmp_path) / QCFG, lambda q: q.update(version="new"))
    with pytest.raises(ValueError, match="mismatch"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("extended", [False, True])
def test_hidden_pad(tmp_path, extended):
    write(tmp_path, dense() | {PAD: ("U8", [1], bytes(1))}, index=True, extended=extended)
    with pytest.raises(ValueError, match="pad"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("field", ["period16_mask", "bits_per_weight"])
def test_no_bool(tmp_path, field):
    write(tmp_path, dense(k=1), edit=lambda s: s[NAME].update({field: True}))
    with pytest.raises(ValueError, match=field):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("token", ["extended_half_rates", "period16_mask", "arbitrary_period16_mask", "custom_rotation",
                                   "bf16_scales", "split_gate_up_k", "per_expert_mixed_k",
                                   "native_fp8_fp4"])
def test_undeclared_extension(tmp_path, token):
    extra = token in ("period16_mask", "arbitrary_period16_mask", "extended_half_rates", "custom_rotation", "bf16_scales")
    data = dense(k=4.5 if token == "extended_half_rates" else 2.5, ext=extra)
    meta, changes = {}, {}
    if extra:
        meta.update(quant_format="rtq1")
        changes.update(must_understand=["rtq1"])
    if token.endswith("period16_mask"):
        meta.update(period16_mask=0x5555)
    if token == "arbitrary_period16_mask":
        changes["must_understand"].append("period16_mask")
    if token == "custom_rotation":
        changes.update(rotation_defaults={"exl3": {"sides": "in_only"}})
    if token == "bf16_scales":
        for scale in (".suh", ".svh"):
            data[NAME + scale] = ("BF16", [128], bytes(256))
        changes["must_understand"].append("custom_rotation")
        meta.update(rotation={"scale_dtype": "bf16"})
    if token in ("split_gate_up_k", "per_expert_mixed_k"):
        mixed = token == "per_expert_mixed_k"
        other = "1.gate_proj" if mixed else "0.up_proj"
        data |= dense("a.experts.0.gate_proj", ext=mixed) | dense("a.experts." + other, 4, ext=mixed)
    if token == "native_fp8_fp4":
        data = {NAME + ".weight": ("F8_E4M3", [128, 128], bytes(16384)),
                NAME + ".weight_scale": ("F32", [128, 1], bytes(512))}
        meta.update(quant_format="fp8_e4m3", scale_strategy="channel")
    write(tmp_path, data, extended=True, changes=changes, edit=lambda s: s[NAME].update(meta))
    with pytest.raises(ValueError, match=token):
        spec.load_and_validate_checkpoint(tmp_path, supported_tokens=spec.RESERVED_MUST_UNDERSTAND_TOKENS)


@pytest.mark.parametrize("extended", [False, True])
def test_wrong_trellis_suffix(tmp_path, extended):
    data = dense(k=4.5 if extended else 3)
    if not extended:
        data[NAME + ".trellis_ext"] = data.pop(NAME + ".trellis")
    write(tmp_path, data, extended=extended,
          changes=dict(must_understand=["extended_half_rates"] if extended else []))
    with pytest.raises(ValueError, match="trellis"):
        spec.load_and_validate_checkpoint(tmp_path, supported_tokens=spec.RESERVED_MUST_UNDERSTAND_TOKENS)


@pytest.mark.parametrize("config", [{"tie_word_embeddings": True}, {"text_config": {"tie_word_embeddings": True}}])
def test_tied_head(tmp_path, config):
    data = dense("lm_head") | {"a.embed_tokens.weight": ("BF16", [128, 128], bytes(32768))}
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        spec.load_and_validate_checkpoint(write(tmp_path, data, config=config))


def test_optional_checkpoint():
    path = os.getenv("VLLM_PQX_VALIDATE_CKPT")
    if not path:
        pytest.skip("VLLM_PQX_VALIDATE_CKPT not set")
    ck = spec.load_and_validate_checkpoint(path)
    assert not ck.is_superset and len(ck.leaves) == 311 and len(ck.physical_non_pad_keys) == 902
    assert ck.leaves["lm_head"].bits_per_weight == 6
    assert {s.bits_per_weight for s in ck.leaves.values() if s.has_mul1} == {2.5, 3, 3.5, 4, 6}


def test_hooks(runtime, tmp_path):
    import torch
    import vllm_pqx

    cls = runtime.config
    vllm_pqx.register()
    vllm_pqx.register()
    assert runtime.registered == [("pqx", cls)]
    assert "exllamav3" not in sys.modules
    assert cls.get_name() == "pqx" and cls.get_min_capability() == 80
    assert cls.get_supported_act_dtypes() == [torch.half, torch.bfloat16]
    assert cls.get_config_filenames() == [QCFG]
    q = dict(quant_method="pqx", format_version="1.0", bits=2.5)
    for user in (None, "pqx"):
        assert cls.override_quantization_method(q, user, hf_config={}) == "pqx"
    assert cls.override_quantization_method(q, "awq") is None
    assert cls.override_quantization_method(None, None) is None
    assert cls.from_config(q).raw_qcfg["bits"] == 2.5
    assert cls.from_config(dict(quant_method="exl3", avg_bits=2.5)).raw_qcfg["bits"] == 2.5
    with pytest.raises(ValueError, match="format_version"):
        cls.from_config(dict(q, format_version="2"))
    with pytest.raises(RuntimeError):
        cls.from_config(q).get_checkpoint_weight_mapper()
    cfg0 = configured(runtime, write(tmp_path))
    mapper = cfg0.get_checkpoint_weight_mapper()
    assert type(mapper) is runtime.mapper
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
    cfg = runtime.config.from_config(dict(quant_method="exl3", bits=3))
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
    mixed = dense("block." + names[0]) | {f"block.{n}.weight": ("BF16", [128, 128], bytes(32768)) for n in names[1:]}
    cfg = configured(runtime, write(tmp_path, mixed))
    with pytest.raises(ValueError, match="mixed"):
        cfg.get_quant_method(layer, prefix)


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


@pytest.mark.parametrize("case", ["metadata", "mask", "dtype", "bytes", "multiplier", "rotation",
                                  "logical", "shape", "padding", "tile_words", "ka", "bad_bias"])
def test_malformed_descriptors(tmp_path, case):
    data, options, meta = dense(), {}, {}
    if case == "metadata":
        options["shard_alignment"] = None
    elif case == "mask":
        meta["period16_mask"] = 65536
    elif case == "dtype":
        data = {"embed_tokens.weight": ("F8_E4M3", [128], bytes(128))}
    elif case == "bytes":
        data = {"embed_tokens.weight": ("I8", [128], bytes(128))}
    elif case == "multiplier":
        meta["mul1_multiplier"] = 2212286765.0
    elif case == "rotation":
        meta["rotation"] = []
    elif case == "logical":
        meta["logical_shape"] = [129, 128]
    elif case == "shape":
        data[NAME + ".trellis"] = ("I16", [8, 8, 48, 1], bytes(6144))
    elif case == "padding":
        data[PAD] = ("U8", [1], b"x")
        options["must_understand"] = ["pad_tensors"]
    elif case == "bad_bias":
        data = {"norm.weight": ("F16", [128], bytes(256)), "norm.bias": ("F16", [64], bytes(128))}
    else:
        meta[case] = 2
    write(tmp_path, data, extended=True, index=True, changes=options,
          edit=lambda s: next(iter(s.values())).update(meta))
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(tmp_path)


def test_legacy_signs_and_bias(tmp_path):
    data = dense()
    del data[NAME + ".suh"], data[NAME + ".svh"]
    for side in ("su", "sv"):
        data[NAME + "." + side] = ("I16", [8], bytes(16))
    data[NAME + ".bias"] = ("F16", [90], bytes(180))
    write(tmp_path, data, edit=lambda s: s[NAME].update(logical_shape=[110, 90]))
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert ck.leaves[NAME].has_bias and ck.leaves[NAME].logical_shape == (110, 90)
    assert ck.leaves[NAME].su_suffix == "su" and ck.leaves[NAME].sv_suffix == "sv"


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
    key = NAME + ".suh"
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
    if fmt == "pqx_ngram_trellis":
        ple(tmp_path, fmt=fmt, strict=True)
        with pytest.raises(ValueError, match="format"):
            spec.load_and_validate_checkpoint(tmp_path)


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


@pytest.mark.parametrize("fmt", ["mul1", "exl3", "rtq1"])
@pytest.mark.parametrize("k,mask", [(3, 0), (2.5, 0xAAAA)])
def test_pqx_trellis(runtime, tmp_path, fmt, k, mask):
    from vllm_pqx import ops

    ext = fmt == "rtq1"
    write(tmp_path, dense(k=k, ext=ext), extended=True, changes={"must_understand": [fmt] if ext else []},
          edit=lambda s: s[NAME].update(quant_format=fmt))
    cfg = configured(runtime, tmp_path)
    leaf = cfg.checkpoint.leaves[NAME]
    assert leaf.quant_format == fmt and leaf.plan.period16_mask == mask
    assert ops.wire_kinds(leaf)["trellis"] == "trellis"
    with pytest.raises(ValueError, match="unclaimed"):
        cfg.verify_complete_consumption()
    mapper = cfg.get_checkpoint_weight_mapper()
    combined = runtime.mapper() | mapper
    with pytest.raises(ValueError, match="unclaimed"):
        list(combined.apply([(NAME + ".ext.trellis", 1)]))
    cfg.apply_vllm_mapper(runtime.mapper({"model.": ""}))
    assert leaf.raw_name == NAME and leaf.name == NAME.removeprefix("model.")
    assert isinstance(cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), leaf.name), runtime.method)
    if ext:
        assert list(combined.apply([(NAME + ".ext.trellis", 1)])) == [(NAME + ".trellis", 1)]
    else:
        with pytest.raises(ValueError, match="unvalidated"):
            list(combined.apply([(NAME + ".ext.trellis", 1)]))
    cfg.verify_complete_consumption()


@pytest.mark.parametrize("role", ["w1", "w2", "w3", "gate_proj", "up_proj", "down_proj"])
def test_mixed_cohort(tmp_path, role):
    for prefix in ("experts", "layer.experts"):
        names = [f"{prefix}.{i}.{role}" for i in range(2)]
        for omit in (None, 0, 1):
            data = dense(names[0], 2, ext=omit != 0) | dense(names[1], 3, ext=omit != 1)
            write(tmp_path, data, extended=True, changes={"must_understand": ["per_expert_mixed_k"]})
            if omit is None:
                assert set(spec.load_and_validate_checkpoint(tmp_path).leaves) == set(names)
            else:
                with pytest.raises(ValueError, match="ext.trellis"):
                    spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("proj", ["foo", "gate_proj.linear"])
def test_bad_expert_role(tmp_path, proj):
    with pytest.raises(ValueError, match="expert"):
        spec.load_and_validate_checkpoint(write(tmp_path, dense("experts.0." + proj)))


@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_explicit_untied(tmp_path, extended, quantized):
    data = dense("lm_head") if quantized else {
        "lm_head.weight": ("BF16", [2, 128], bytes(512)), "embed_tokens.weight": ("BF16", [2, 128], bytes(512))}
    untied = {"tie_word_embeddings": False}
    for cfg in ({}, dict(untied, text_config={}), {"text_config": untied}):
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            spec.load_and_validate_checkpoint(write(tmp_path, data, config=cfg, extended=extended))
    write(tmp_path, data, config=dict(untied, text_config=untied), extended=extended)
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
    (dict(quant_method="pqx", format_version="1.0", bits=3, avg_bits=3), "avg_bits"),
    (dict(quant_method="exl3", bits=3, avg_bits=4), "avg_bits"),
    (dict(quant_method="pqx", bits=3), "format_version"),
    (dict(quant_method="pqx", compat_profile="pqx-1.0", bits=3), "format_version"),
    (dict(quant_method="exl3", compat_profile="exllamav3-1.7-strict", bits=3), "format_version"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, compat_profile="extended"), "compat_profile"),
    (dict(quant_method="exl3", format_version="1.0", bits=3, compat_profile="pqx-1.0"), "quant_method"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, shard_alignment=dict(header_align_bytes=128)), "header_align"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, shard_alignment=dict(tensor_align_bytes=128)), "tensor_align"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, shard_alignment=dict(tensor_ordering="other")), "tensor_ordering"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, compat_profile="pqx-1.0", codebook="rtq2"), "rtq2"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, compat_profile="pqx-1.0", must_understand=["rtq1", "rtq1"]), "duplicate"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, rotation_defaults={"trellis": {}, "exl3": {"sides": "in_only"}}), "conflicting"),
    (dict(quant_method="pqx", format_version="1.0", bits=3, rotation_defaults={"native": {"sides": "out_only"}}), "rotation"),
])
def test_config_rules(raw, match):
    with pytest.raises(ValueError, match=match):
        spec.validate_raw_quant_config(raw)


def test_pqx_missing_format_version_not_inferred(tmp_path):
    tensors = dense("experts.0.gate_proj", 2, ext=True) | dense("experts.1.gate_proj", 3, ext=True)
    write(tmp_path, tensors, extended=True,
          changes=dict(must_understand=["per_expert_mixed_k", "rtq1", "custom_rotation"]))
    change(tmp_path / "config.json", lambda c: c["quantization_config"].pop("format_version"))
    change(tmp_path / QCFG, lambda q: (q.pop("format_version"), q.pop("tensor_storage")))
    with pytest.raises(ValueError, match="format_version"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_strict_method_leaf(tmp_path):
    for method in ("pqx", "exl3"):
        write(tmp_path, changes={"quant_method": method}, edit=lambda s: s[NAME].update(quant_format="mul1"))
        if method == "pqx":
            assert spec.load_and_validate_checkpoint(tmp_path).leaves[NAME].quant_format == "mul1"
        else:
            with pytest.raises(ValueError, match="strict"):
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


def test_alias(runtime, monkeypatch):
    import vllm_pqx
    q = {"quant_method": "exl3"}
    override = runtime.config.override_quantization_method
    assert [override(q, opt) for opt in (None, "exl3", "pqx")] == [None, None, "pqx"]
    vllm_pqx.register()
    assert runtime.registered == [("pqx", runtime.config)]
    monkeypatch.setenv("PQX_REGISTER_EXL3_ALIAS", "1")
    for _ in range(2):
        vllm_pqx.register()
    assert [key for key, _ in runtime.registered] == ["pqx", "exl3"]
    assert [override(q, opt) for opt in (None, "exl3", "pqx", "other")] == ["pqx", "pqx", "pqx", None]


@pytest.mark.parametrize("exported", [True, False])
def test_alias_collision(runtime, monkeypatch, exported):
    import vllm_pqx
    from vllm.model_executor.layers import quantization
    monkeypatch.setenv("PQX_REGISTER_EXL3_ALIAS", "1")
    if exported:
        monkeypatch.setattr(quantization, "QUANTIZATION_METHODS", ["exl3"], raising=False)
    else:
        register = quantization.register_quantization_config

        def collision(name):
            if name == "exl3":
                raise ValueError("already registered")
            return register(name)

        monkeypatch.setattr(quantization, "register_quantization_config", collision)
    with pytest.warns(RuntimeWarning, match="exl3"):
        vllm_pqx.register()
    assert runtime.registered == [("pqx", runtime.config)]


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
        write(tmp_path, data, extended=True, edit=invalid)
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


def test_legacy_pad_marker(tmp_path):
    data = dense() | {"__exl3_pad__.000001": ("U8", [3], bytes(3))}
    changes = dict(must_understand=["pad_tensors"], shard_alignment=dict(pad_tensors=True))
    write(tmp_path, data, extended=True, index=True, changes=changes)
    assert spec.load_and_validate_checkpoint(tmp_path).pad_tensors == {"__exl3_pad__.000001"}
    data["__exl3_pad__.000002.mul1"] = ("U8", [4], bytes(4))
    write(tmp_path, data, extended=True, index=True, changes=changes)
    with pytest.raises(ValueError, match="mul1"):
        spec.load_and_validate_checkpoint(tmp_path)


@pytest.mark.parametrize("k", [2.25, 2.5, 4.5])
def test_rtq1_mask_is_not_implied_by_width(tmp_path, k):
    data = dense(k=k, ext=True)
    changes = dict(must_understand=["rtq1"])
    meta = dict(quant_format="rtq1")
    if k == 2.5:
        meta["period16_mask"] = 0x5555
    write(tmp_path, data, extended=True, changes=changes, edit=lambda s: s[NAME].update(meta))
    error = {2.25: "requires period16_mask", 2.5: "arbitrary_period16_mask", 4.5: "extended_half_rates"}
    with pytest.raises(ValueError, match=error[k]):
        spec.load_and_validate_checkpoint(tmp_path)


def test_full_key_rename(runtime, tmp_path):
    data = dense("head") | dense("model.backbone.part_abc", ext=True)
    cfg = configured(runtime, write(tmp_path, data, extended=True, changes={"must_understand": ["rtq1"]},
                                    edit=lambda s: s["model.backbone.part_abc"].update(quant_format="rtq1")))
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
    assert list(cfg.get_checkpoint_weight_mapper().apply([(key, 1)])) == [(leaf.raw_name + ".trellis", 1)]


def test_reject_partial_rename(runtime, tmp_path):
    ck = spec.load_and_validate_checkpoint(write(tmp_path, dense("drop") | dense("keep")))
    for rule in ({"drop.": None}, {"drop.": "keep."}, {"drop.suh": "a.suh"},
                 {"drop.suh": "drop.sv"}, {"drop.suh": "drop.svh"}, {"drop.": ""}):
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
    for suffix in ("weight", "mul1", "ext.trellis", "weight_scale", "", "a.b"):
        with pytest.raises(ValueError):
            spec.AuxiliaryGroupSpec("unit", {suffix: vector})
    for tag, shape in (("bad", (1,)), ("I64", (True,)), ("F32", (0,))):
        with pytest.raises(ValueError):
            spec.AuxiliaryTensorSpec(tag, shape)
    for bad in ({"unit.aux_a": data["unit.aux_a"]}, data | {"unit.aux_c": data["unit.aux_a"]},
                data | {"unit.aux_a": ("F16", [32], bytes(64))},
                data | {"unit.aux_a": ("BF16", [16], bytes(32))},
                data | {"unit.mul1": dense("unit")["unit.mul1"]}, dense("other")):
        with pytest.raises(ValueError, match="unit"):
            spec.load_and_validate_checkpoint(write(tmp_path, bad), auxiliary_groups=[group])
    with pytest.raises(ValueError, match="unit"):
        cfg.maybe_update_config(write(tmp_path, data, edit=lambda s: s["unit"].update(quant_format="mul1")))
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
    key = NAME + ".mul1"
    cfg.record_write(key, "mapped.mul1")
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
    for bad in ([], ["missing"], ["head.suh"]):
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
    # A proof by counting: the strict parse never ran, and the fast parser read each input once.
    assert not strict and len(fast_json) in (0, 3)
    # An escaped colon or UTF-16 text cannot count string colons, so each takes the strict parse.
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
    while depth <= 65536:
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
    # Equal to the default, or nearly, yet refused: the fast path still checks the block_size type.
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
    tensors, _, pads, locations = spec._physical(tmp_path, {})
    # Each shard is read once, on a pool thread, with serial marker reads.
    assert sorted(calls) == [(name, {"parallel_markers": False}) for name in data]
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
    spec._physical(write(one), {})
    assert calls == [(MODEL, {"parallel_markers": True})]


def test_parallel_shard_errors_keep_serial_order(tmp_path, monkeypatch):
    multi_shard(tmp_path)
    for name in ("m1.safetensors", "m2.safetensors"):
        raw = bytearray((tmp_path / name).read_bytes())
        raw[-1] ^= 0xFF  # The last tensor of each shard is its mul1 marker.
        (tmp_path / name).write_bytes(bytes(raw))
    finished, read = threading.Event(), spec._read_shard

    def ordered(path, **kw):
        # m1 reads only after m2 has failed, so a serial loop would stop here.
        if path.name == "m1.safetensors":
            assert finished.wait(60), "shard reads did not overlap"
        try:
            return read(path, **kw)
        finally:
            if path.name == "m2.safetensors":
                finished.set()

    monkeypatch.setattr(spec, "_read_shard", ordered)
    with pytest.raises(ValueError, match=r"^layer1\.mul1 invalid marker$"):
        spec._physical(tmp_path, {})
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
    # Non-lexicographic checkpoint order (10 before 2 before 1) plus "/" and "-" boundary siblings.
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

    # The cached index must retain O(total leaf chars) string storage, not O(components^2) prefix copies.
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
SUMMARY = dict(quant_method="pqx", bits=3, format_version="1.0", codebook="mul1", compat_profile="pqx-1.0",
               must_understand=[])
BAD_SIDECARS = ([], "a.safetensors", ["../a.safetensors"], ["/abs/a.safetensors"], ["e//a.safetensors"],
                ["./a.safetensors"], ["e/../a.safetensors"], ["e\\a.safetensors"], ["a.bin"], ["e/"],
                ["a.safetensors", "a.safetensors"], [1], ["a\x00.safetensors"],
                ["e\n/../a.safetensors"], ["a.safetensors\n"], ["a\rb.safetensors"], ["a\x7f.safetensors"])
BAD_COMPONENTS = ([], "vision", ["vision", "vision"], ["vis*"], ["vision[0]"], ["vision."], [".vision"], ["a..b"],
                  [" vision"], ["vi sion"], [1], ["vision\n"], ["vi\x00sion"], ["vi\x7fsion"])


def tables(root, paths=ENGRAM, *, strict=False, changes=None, main=None):
    """Write an indexed checkpoint whose ngram_sidecars lists paths, a dict of relative path to table prefix, with
    a PLE table at each path. Return the tensors of each table by prefix."""
    data = {rel: ple_table(prefix) for rel, prefix in paths.items()}

    def include(storage):
        for prefix, (tensors, _) in zip(paths.values(), data.values()):
            storage.update(descriptors(tensors))
            if not strict:
                storage[prefix]["quant_format"] = "mul1_ring"

    root.mkdir(exist_ok=True)
    write(root, dense() | (main or {}), index=True, extended=not strict, edit=include,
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
    ("strict", "require pqx-1.0"), ("prefix", "duplicate sidecar prefix"), ("key", "duplicate sidecar key"),
    ("folder", "stray safetensors in engram"), ("default", "stray safetensors shard"),
    ("missing", "missing or outside sidecar"), ("outside", "missing or outside sidecar"),
    ("unindexed", "ngram_sidecars require index"), ("weight_map", "sidecar in weight_map"),
    ("excluded", "excluded_components cover sidecars")])
def test_multi_sidecar_refusals(tmp_path, case, match):
    root = tmp_path / "root"
    paths = {"engram/L1.safetensors": "x.embed", "engram/L14.safetensors": "x.embed"} if case == "prefix" else ENGRAM
    main = {"layers.1.engram.embed.head_bias": ("F16", [1, 32], bytes(64))} if case == "key" else None
    changes = dict(excluded_components=["layers.1"]) if case == "excluded" else None
    tables(root, paths, strict=case == "strict", changes=changes, main=main)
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
        change(root / INDEX, lambda obj: obj["weight_map"].update({NAME + ".mul1": "engram/L1.safetensors"}))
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
    strict = dict(SUMMARY, compat_profile="exllamav3-1.7-strict")
    for bad in (dict(strict, ngram_sidecars=["a.safetensors"]), dict(strict, excluded_components=["vision"]),
                *(dict(SUMMARY, ngram_sidecars=p) for p in BAD_SIDECARS),
                *(dict(SUMMARY, excluded_components=c) for c in BAD_COMPONENTS)):
        assert not validator.is_valid(bad), bad
        with pytest.raises(ValueError, match="ngram_sidecars|excluded_components|component names"):
            spec.validate_raw_quant_config(bad)
    # The schema cannot state that no component lies below another; the reader refuses it.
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
    import dataclasses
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
    # A declared list of the default table reads as the default.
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
    root = write(tmp_path, dense() | ({} if stripped else extra), extended=True,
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
    write(tmp_path, dense() | extra, changes=dict(excluded_components=["vision"]))
    with pytest.raises(ValueError, match="require pqx-1.0"):
        spec.load_and_validate_checkpoint(tmp_path)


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
    # Single-table duck-typed checkpoint with only sidecar_spec (no sidecar_specs attribute).
    duck = SimpleNamespace(has_ngram_sidecar=True, sidecar_spec=ck.sidecar_spec, leaves=ck.leaves)
    assert _resolve_sidecar(str(tmp_path), duck, None) is None
    binding = SidecarBinding("ple", keys, name="compat")
    assert _resolve_sidecar(str(tmp_path), duck, binding) == binding
    # Writable _sidecar_binding compatibility and pre-rename bound sidecar write accounting.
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
    # Multi-table checkpoint refused by single-table wrapper.
    multi_root = tmp_path / "multi"
    tables(multi_root)
    multi = spec.load_and_validate_checkpoint(multi_root)
    with pytest.raises(ValueError, match="at most one sidecar"):
        _resolve_sidecar(str(multi_root), multi, None)
    # excluded_leaves read-only property and weight mapper drops excluded raw keys.
    extra = dense("vision.encoder.proj")
    ex_root = tmp_path / "ex"
    ex_root.mkdir()
    write(ex_root, dense() | extra, extended=True, changes=dict(excluded_components=["vision"]))
    ex_cfg = configured(runtime, ex_root)
    assert dict(ex_cfg.excluded_leaves) == {"vision.encoder.proj": "excluded_component:vision"}
    with pytest.raises(TypeError):
        ex_cfg.excluded_leaves["x"] = "y"
    ex_cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    stream = [(k, 1) for k in dense()] + [(k, 2) for k in extra]
    mapped = list(ex_cfg.get_checkpoint_weight_mapper().apply(stream))
    assert [k for k, _ in mapped] == list(dense())


@dataclasses.dataclass
class LegacyMapper:
    """The vLLM WeightsMapper of older releases, with no weights_transforms field: it maps a name by substring,
    then by prefix, and drops the name on a None value."""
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


def rtq1_checkpoint(root, extra):
    return write(root, dense(ext=True) | extra | {PAD: ("U8", [2], bytes(2))}, extended=True, index=True,
                 changes=dict(must_understand=["rtq1", "pad_tensors"], excluded_components=["vision"]),
                 edit=lambda s: s[NAME].update(quant_format="rtq1"))


@pytest.mark.parametrize("mapper", ["plain", "dataclass"])
def test_modern_weights_mapper(runtime, tmp_path, mapper):
    if mapper == "dataclass":
        runtime.module("vllm.model_executor.models.utils", WeightsMapper=TransformMapper)
    cfg = configured(runtime, rtq1_checkpoint(tmp_path, {}))
    # The transform checks consumption when the weights stream, so the mapper exists before the layers claim.
    weights_mapper = cfg.get_checkpoint_weight_mapper()
    assert len(weights_mapper.weights_transforms) == 1 and not weights_mapper.orig_to_new_substr
    assert weights_mapper.orig_to_new_prefix == {"__pqx_pad__.": None, "__exl3_pad__.": None}
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    stream = [(key, i) for i, key in enumerate([*dense(ext=True), PAD])]
    assert list(weights_mapper.apply(stream)) == [(key.replace(".ext.", "."), i) for key, i in stream[:4]]


def test_legacy_weights_mapper(runtime, tmp_path):
    runtime.module("vllm.model_executor.models.utils", WeightsMapper=LegacyMapper)
    extra = dense("vision.encoder.proj")
    cfg = configured(runtime, rtq1_checkpoint(tmp_path, extra))
    # With no transform to defer it, consumption is checked when the mapper is made.
    with pytest.raises(ValueError, match="unclaimed"):
        cfg.get_checkpoint_weight_mapper()
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), NAME)
    weights_mapper = cfg.get_checkpoint_weight_mapper()
    assert type(weights_mapper) is LegacyMapper
    assert weights_mapper.orig_to_new_substr == {NAME + ".ext.trellis": NAME + ".trellis", **dict.fromkeys(extra)}
    assert weights_mapper.orig_to_new_prefix == {"__pqx_pad__.": None, "__exl3_pad__.": None}
    # vLLM joins the mapper of the model and this one with |=.
    combined = LegacyMapper(orig_to_new_prefix={"model.": "language_model.model."})
    combined |= weights_mapper
    stream = [(key, i) for i, key in enumerate([*dense(ext=True), *extra, PAD])]
    renamed = [(key.replace(".ext.", ".").replace("model.", "language_model.model.", 1), i) for key, i in stream[:4]]
    assert combined.apply(stream) == renamed
    # An extension key that the reader did not check is refused before any weight loads.
    cfg._ext_key_map.clear()
    with pytest.raises(ValueError, match="unvalidated extension key " + NAME + ".ext.trellis"):
        cfg.get_checkpoint_weight_mapper()


@dataclasses.dataclass
class RegexMapper:
    """vLLM WeightsMapper without weights_transforms: applies orig_to_new_renaming, orig_to_new_regex,
    orig_to_new_substr, orig_to_new_prefix, and orig_to_new_suffix in vLLM's exact stage order."""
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
    # 1. Model with orig_to_new_substr (".attn." -> ".self_attn.") composing via `|=`: PQX anchored regex runs
    #    before substring processing so `.ext.trellis` is stripped before `.attn.` becomes `.self_attn.`.
    leaf_name = "model.L_module.layers.0.attn.o_proj"
    data = dense(leaf_name, ext=True) | dense("vision.encoder.proj", ext=True) | {PAD: ("U8", [2], bytes(2))}
    root1 = tmp_path / "substr"
    root1.mkdir()
    write(root1, data, extended=True, index=True,
          changes=dict(must_understand=["rtq1", "pad_tensors"], excluded_components=["vision"]),
          edit=lambda s: [s[n].update(quant_format="rtq1") for n in (leaf_name, "vision.encoder.proj")])
    cfg = configured(runtime, root1)
    model_mapper = RegexMapper(orig_to_new_substr={".attn.": ".self_attn."})
    cfg.apply_vllm_mapper(model_mapper)
    cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), leaf_name.replace(".attn.", ".self_attn."))
    pqx_mapper = cfg.get_checkpoint_weight_mapper()
    combined = model_mapper | pqx_mapper
    stream = [(k, i) for i, k in enumerate(data)]
    want = [(k.replace(".ext.", ".").replace(".attn.", ".self_attn."), i)
            for i, k in enumerate(data) if k.startswith(leaf_name + ".")]
    assert combined.apply(stream) == want
    assert type(pqx_mapper) is RegexMapper and not pqx_mapper.orig_to_new_substr and pqx_mapper.orig_to_new_regex
    # Regex rules are escaped and anchored: dots do not match arbitrary characters and trailing newlines do not match.
    assert pqx_mapper.map_name(leaf_name.replace(".", "X") + "XextXtrellis") == (
        leaf_name.replace(".", "X") + "XextXtrellis")
    assert pqx_mapper.map_name(leaf_name + ".ext.trellis\n") == leaf_name + ".ext.trellis\n"

    # 2. Preceding model orig_to_new_renaming + orig_to_new_regex + orig_to_new_substr + orig_to_new_prefix,
    #    plus pad tensor rewritten by model regex and excluded FP8 leaf with proj.weight & proj.weight_scale.
    root2 = tmp_path / "regex_and_fp8"
    root2.mkdir()
    fp8_excluded = {
        "vision.proj.weight": ("F8_E4M3", [128, 128], bytes(16384)),
        "vision.proj.weight_scale": ("F32", [128, 1], bytes(512)),
    }
    raw_leaf = "raw.backbone.layers.0.attn.o_proj"
    data2 = (dense(raw_leaf, ext=True) | dense("encoder.proj") | dense("vision.encoder.proj")
             | fp8_excluded | {PAD: ("U8", [2], bytes(2))})
    write(root2, data2, extended=True, index=True,
          changes=dict(must_understand=["rtq1", "pad_tensors", "native_fp8_fp4"], excluded_components=["vision"]),
          edit=lambda s: (s[raw_leaf].update(quant_format="rtq1"),
                          s["vision.proj"].update(quant_format="fp8_e4m3", scale_strategy="channel")))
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
              .replace(".ext.", "."), i)
             for i, k in enumerate(data2) if k.startswith(raw_leaf + ".")]
    assert got2 == want2

    # 3. Excluded encoder.proj alongside live vision.encoder.proj succeeds with anchored regex rules.
    root3 = tmp_path / "anchored_excl"
    root3.mkdir()
    data3 = dense(ext=True) | dense("encoder.proj") | dense("vision.encoder.proj")
    write(root3, data3, extended=True, changes=dict(must_understand=["rtq1"]),
          edit=lambda s: s[NAME].update(quant_format="rtq1"))
    cfg3 = configured(runtime, root3)
    cfg3.exclude_leaves(["encoder.proj"], reason="unused")
    for n in (NAME, "vision.encoder.proj"):
        cfg3.get_quant_method(runtime.linear.ColumnParallelLinear(), n)
    m3 = cfg3.get_checkpoint_weight_mapper()
    got3 = m3.apply([(k, i) for i, k in enumerate(data3)])
    assert [k for k, _ in got3] == [k.replace(".ext.", ".") for k in data3 if not k.startswith("encoder.proj.")]
    # Fail closed if a model regex drops a live extension key or collides an excluded key onto a live key.
    cfg3._vllm_mappers = [RegexMapper(orig_to_new_regex={re.compile(r"\.ext\.trellis$"): None})]
    with pytest.raises(ValueError, match="dropped extension key"):
        cfg3.get_checkpoint_weight_mapper()
    cfg3._vllm_mappers = [RegexMapper(orig_to_new_regex={re.compile(r"^encoder\.proj\."): "vision.encoder.proj."})]
    with pytest.raises(ValueError, match="ambiguous weight mapping"):
        cfg3.get_checkpoint_weight_mapper()


def test_legacy_weights_mapper_refuses_substrings(runtime, tmp_path):
    runtime.module("vllm.model_executor.models.utils", WeightsMapper=LegacyMapper)
    # The excluded key encoder.proj.suh is a substring of vision.encoder.proj.suh, which a substring map would drop.
    cfg = configured(runtime, write(tmp_path, dense(ext=True) | dense("encoder.proj") | dense("vision.encoder.proj"),
                                    extended=True, changes=dict(must_understand=["rtq1"]),
                                    edit=lambda s: s[NAME].update(quant_format="rtq1")))
    cfg.exclude_leaves(["encoder.proj"], reason="unused")
    for name in (NAME, "vision.encoder.proj"):
        cfg.get_quant_method(runtime.linear.ColumnParallelLinear(), name)
    with pytest.raises(ValueError, match="ambiguous substring weight mapping for encoder.proj"):
        cfg.get_checkpoint_weight_mapper()
