import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from safetensors.numpy import load_file

from _utq1 import ASSETS, RATES, byte_sum, checkpoint, cubic, decode, descriptor, payload, windows
from _checkpoint import dense, write
from vllm_pqx import spec, tp_spans
from vllm_pqx.runtime_contract import utq1_leaf_bytes

MANIFEST = json.loads((ASSETS / "fixtures.json").read_text())


@pytest.mark.parametrize("label", tuple(MANIFEST["rates"]))
def test_ws0_frozen_fixture(tmp_path, label):
    row = MANIFEST["rates"][label]
    rate = row["rate"]
    k2 = int(2 * rate)
    assert rate in RATES and MANIFEST["verdict"] == "PASS"
    with ZipFile(ASSETS / "ws0.zip") as archive:
        for filename, expected in row["sha256"].items():
            data = archive.read(f"{label}/{filename}")
            assert hashlib.sha256(data).hexdigest() == expected
            (tmp_path / filename).write_bytes(data)
    ck = spec.load_and_validate_checkpoint(tmp_path)
    leaf = ck.leaves["proj"]
    assert leaf.logical_shape == (16, 32) and leaf.plan.tile_words == 8 * k2
    assert ck.must_understand == {"utq1", "custom_rotation"}
    assert sum(r["n_bytes"] for r in leaf.stored_tensors.values()) == row["payload_bytes"]
    assert utq1_leaf_bytes(16, 32, k2, wire=True) == row["payload_bytes"]
    raw = load_file(tmp_path / "model.safetensors")
    assert raw["proj.utq1"].tobytes() == b"UTQ1"
    assert raw["proj.su"].view("<u2")[0] == 0x8000
    path = tmp_path / "expected.npz"
    trellis = raw["proj.ext.trellis"]
    with np.load(path, allow_pickle=False) as expected:
        for j, tile in enumerate(trellis[0]):
            np.testing.assert_array_equal(windows(tile.tobytes(), k2), expected["windows"][0, j])
        actual = decode(trellis, k2).numpy()
        assert actual.tobytes() == expected["z"].tobytes()
        scaled = actual.astype("f4") * raw["proj.su"][:, None] * raw["proj.sv"]
        assert scaled.tobytes() == expected["weight_fp32"].tobytes()
        swapped = trellis.byteswap()
        assert decode(swapped, k2).numpy().tobytes() != expected["z"].tobytes()


def test_all_cubic_states_match_frozen_half_table():
    book = cubic(np.arange(1021)).view("<u2")
    assert hashlib.sha256(book.tobytes()).hexdigest() == "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"
    sums = np.fromiter((byte_sum(s) for s in range(65536)), dtype=np.int32)
    hashed = np.arange(65536, dtype="<u4") * np.uint32(0x83DCD12D)
    expected = book[hashed.view(np.uint8).reshape(-1, 4).sum(axis=1)]
    np.testing.assert_array_equal(cubic(sums).view("<u2"), expected)


@pytest.mark.parametrize("rate", RATES)
def test_bf16_wire_and_schema(tmp_path, rate):
    desc = descriptor(rate, "bf16")
    data = payload("proj", rate=rate, scale="bf16")
    data["proj.bias"] = ("F32", [32], bytes(128))
    schema_path = Path(__file__).parents[1] / "docs" / "pqx_config.schema.json"
    validator = Draft202012Validator(json.loads(schema_path.read_text()))
    checkpoint(tmp_path, data, {"proj": desc})
    ck = spec.load_and_validate_checkpoint(tmp_path)
    assert ck.leaves["proj"].plan.scale_dtype == "bf16"
    assert ck.must_understand == {"utq1", "custom_rotation", "bf16_scales"}
    validator.validate(ck.raw_qcfg)
    default = {key: value for key, value in desc.items() if key != "bits_per_weight"}
    checkpoint(tmp_path, data, {"proj": {"bits_per_weight": rate}}, defaults=default, tokens=("bf16_scales",))
    validator.validate(json.loads((tmp_path / "quantization_config.json").read_text()))
    assert spec.load_and_validate_checkpoint(tmp_path).leaves["proj"].plan.k2 == int(2 * rate)
    bad = ck.raw_qcfg | {"tensor_storage": {"proj": dict(desc, bits_per_weight=7.5)}}
    assert not validator.is_valid(bad)


@pytest.mark.parametrize("case", ["rate", "low_rate", "bool_rate", "marker", "marker_shape", "legacy_alias", "legacy_marker",
                                  "alias_scale", "sign_dtype", "mismatched_scale", "bias_dtype", "bias_shape",
                                  "missing_rotation", "rotation_defaults", "bad_rotation", "padded", "mask",
                                  "unknown_token", "duplicate_token", "missing_token", "stripped", "extra_field",
                                  "wrong_book", "strict_profile", "index", "duplicate_sidecar", "excluded_bypass",
                                  "summary_calibration", "summary_unknown"])
def test_bad_utq1_rejected_before_mapping(tmp_path, case):
    leaf = descriptor(6.5)
    data = payload("proj")
    changes = {}
    if case in ("rate", "low_rate", "bool_rate"):
        leaf["bits_per_weight"] = {"rate": 7.5, "low_rate": 0.5, "bool_rate": True}[case]
    if case == "marker" or case == "excluded_bypass":
        data["proj.utq1"] = ("I32", [], b"ATG2")
    if case == "excluded_bypass":
        changes["excluded_components"] = ["proj"]
    if case == "marker_shape":
        data["proj.utq1"] = ("I32", [1], b"UTQ1")
    if case == "legacy_alias":
        data["proj.trellis"] = data.pop("proj.ext.trellis")
    if case == "legacy_marker":
        data["proj.mul1"] = ("I32", [], struct.pack("<I", 2212286765))
    if case == "alias_scale":
        data["proj.suh"] = data["proj.su"]
    if case in ("sign_dtype", "mismatched_scale"):
        _, shape, buf = data["proj.su"]
        data["proj.su"] = ("I16" if case == "sign_dtype" else "BF16", shape, buf)
    if case in ("bias_dtype", "bias_shape"):
        data["proj.bias"] = ("I16" if case == "bias_dtype" else "F16", [16], bytes(32))
    if case in ("missing_rotation", "rotation_defaults"):
        rot = leaf.pop("rotation")
        if case == "rotation_defaults":
            changes["rotation_defaults"] = {"trellis": rot}
    if case == "bad_rotation":
        leaf["rotation"]["block_size"] = False
    if case == "padded":
        leaf["logical_shape"] = [16, 31]
    if case == "mask":
        leaf["period16_mask"] = 0xAAAA
    if case in ("unknown_token", "duplicate_token", "missing_token"):
        changes["must_understand"] = {"unknown_token": ["utq1", "custom_rotation", "future"],
                                      "duplicate_token": ["utq1", "utq1", "custom_rotation"],
                                      "missing_token": ["utq1"]}[case]
    if case == "stripped":
        leaf = {}
        changes.update(codebook="mul1", must_understand=[])
    if case == "extra_field":
        leaf["calibration"] = {"seed": 2026}
    if case == "summary_calibration":
        changes["calibration"] = {"seq_len": 128}
    if case == "summary_unknown":
        changes["encoder"] = "unpublished"
    if case == "wrong_book":
        changes["codebook"] = "mul1"
    if case == "strict_profile":
        changes["compat_profile"] = "exllamav3-1.7-strict"
    checkpoint(tmp_path, data, {"proj": leaf}, changes=changes, index=case == "index")
    if case == "index":
        index = tmp_path / "model.safetensors.index.json"
        obj = json.loads(index.read_text())
        del obj["weight_map"]["proj.su"]
        index.write_text(json.dumps(obj))
    if case == "duplicate_sidecar":
        (tmp_path / "quantization_config.json.zst").touch()
    with pytest.raises(ValueError):
        spec.load_and_validate_checkpoint(tmp_path)


def test_exact_utq_spans_for_qwen_narrow_projection(tmp_path):
    data = payload("in_proj_a", k=5120, n=48, rate=6)
    checkpoint(tmp_path, data, {"in_proj_a": descriptor(6)})
    file = tmp_path / "model.safetensors"
    header, length = tp_spans.read_safetensors_header(file)
    leaf = spec.load_and_validate_checkpoint(tmp_path).leaves["in_proj_a"]
    assert sum(r["n_bytes"] for r in leaf.stored_tensors.values()) == 194_660
    for tp in (1, 3):
        for rank in range(tp):
            spans = tp_spans.plan_leaf_spans(leaf, header, length, axis="col", tp_rank=rank, tp_size=tp)
            with file.open("rb") as stream:
                result = tp_spans.assemble_span_bytes(stream, spans)
            trellis = np.frombuffer(data["in_proj_a.ext.trellis"][2], dtype="<i2").reshape(320, 3, 96)
            width = 3 // tp
            assert result["in_proj_a.ext.trellis"] == trellis[:, rank * width:(rank + 1) * width].tobytes()
            assert result["in_proj_a.su"] == data["in_proj_a.su"][2]
            assert result["in_proj_a.sv"] == data["in_proj_a.sv"][2][rank * width * 32:(rank + 1) * width * 32]
    for tp in (2, 4):
        with pytest.raises(ValueError, match="align=16"):
            tp_spans.plan_leaf_spans(leaf, header, length, axis="col", tp_rank=0, tp_size=tp)
    with pytest.raises(ValueError, match="utq1_unaligned_shard"):
        tp_spans.plan_leaf_spans(leaf, header, length, axis="col", segments=((0, 8), (8, 8)))


def test_pinned_reader_rejects_utq_even_under_optimization(tmp_path):
    reader = tmp_path / "pinned"
    with ZipFile(ASSETS / "pinned-reader.zip") as archive:
        assert archive.comment.decode() == "d7cc2a3c99a3cf20356691529a4d7bc4bfdf72e8"
        archive.extractall(reader)
    pure, mixed, stripped, mislabeled, swapped, legacy = (tmp_path / k for k in
        ("pure", "mixed", "stripped", "mislabeled", "swapped", "legacy"))
    for root in (pure, mixed, stripped, mislabeled, swapped, legacy):
        root.mkdir()
    utq = payload("proj", k=128, n=128, rate=3)
    normal = dense("plain")
    checkpoint(pure, utq, {"proj": descriptor(3)})
    checkpoint(mixed, utq | normal, {"proj": descriptor(3)}, legacy=True)
    checkpoint(stripped, utq, {"proj": descriptor(3)}, legacy=True, changes={"must_understand": []})
    legacy_desc = dict(quant_format="rtq1", codebook="mul1", bits_per_weight=3, mul1_multiplier=2212286765)
    changes = {"must_understand": ["rtq1"]}
    checkpoint(mislabeled, utq, {"proj": legacy_desc}, legacy=True, changes=changes)
    swapped_tensors = dict(utq)
    swapped_tensors.pop("proj.utq1")
    swapped_tensors["proj.mul1"] = ("I32", [], struct.pack("<I", 2212286765))
    checkpoint(swapped, swapped_tensors, {"proj": legacy_desc}, legacy=True, changes=changes)
    write(legacy)
    assert spec.load_and_validate_checkpoint(legacy).leaves
    code = """
import sys
from vllm_pqx.spec import load_and_validate_checkpoint
load_and_validate_checkpoint(sys.argv[1])
for path, expected in zip(sys.argv[2::2], sys.argv[3::2]):
    try:
        load_and_validate_checkpoint(path)
    except ValueError as error:
        if expected not in str(error):
            raise
    else:
        raise RuntimeError(f"old reader admitted {path}")
"""
    args = [os.fspath(v) for v in (legacy, pure, "codebook", mixed, "must_understand", stripped, "quant_format",
                                   mislabeled, ".mul1", swapped, "rtq1 requires suh and svh")]
    for flags in ([], ["-O"]):
        result = subprocess.run([sys.executable, "-B", *flags, "-c", code, *args], cwd=tmp_path,
                                env={**os.environ, "PYTHONPATH": f"{reader / 'src'}:{os.getenv('PYTHONPATH', '')}"},
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("declared,bits", [(dict(activation_format="fp8_e4m3"), 8), (dict(activation_format="int8", activation_bits=8), 8),
                                            (dict(activation_format="nvfp4"), 4), (dict(activation_format="iu4"), 4), (dict(activation_bits=16), 16)])
def test_utq1_leaf_loads_with_a_declared_activation_format(tmp_path, declared, bits):
    tokens = ("per_leaf_activation_precision_v2",) if bits < 16 else ()
    checkpoint(tmp_path, payload("proj"), {"proj": {**descriptor(6.5), **declared}}, tokens=tokens)
    schema = Path(__file__).parents[1] / "docs" / "pqx_config.schema.json"
    Draft202012Validator(json.loads(schema.read_text())).validate(json.loads((tmp_path / "quantization_config.json").read_text()))
    leaf = spec.load_and_validate_checkpoint(tmp_path).leaves["proj"]
    assert (leaf.activation_bits, leaf.activation_format) == (bits, declared.get("activation_format"))
    if tokens:                                                   # missing token or legacy v1 token alone is refused fail-closed
        for bad_name, bad_tokens in (("no_token", ()), ("legacy_v1_token", ("per_leaf_activation_precision",))):
            other = tmp_path / bad_name
            other.mkdir()
            checkpoint(other, payload("proj"), {"proj": {**descriptor(6.5), **declared}}, tokens=bad_tokens)
            with pytest.raises(ValueError):
                spec.load_and_validate_checkpoint(other)


@pytest.mark.parametrize("fmt", ["mxfp8_e4m3", "mxfp4", "nvfp4_static", "int4", "nonsense"])
def test_utq1_leaf_with_a_format_that_has_no_utq1_mode_is_refused_at_load(tmp_path, fmt):
    checkpoint(tmp_path, payload("proj"), {"proj": {**descriptor(6.5), "activation_format": fmt}}, tokens=("per_leaf_activation_precision_v2",))
    with pytest.raises(ValueError, match="activation_format"):
        spec.load_and_validate_checkpoint(tmp_path)
