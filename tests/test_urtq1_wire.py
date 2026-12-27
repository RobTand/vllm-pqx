import hashlib
import json
import struct
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from safetensors.numpy import load_file

from _urtq1 import ASSETS, RATES, byte_sum, checkpoint, cubic, decode, decode_k4, descriptor, payload, windows
from vllm_pqx import spec, tp_spans
from vllm_pqx.runtime_contract import URTQ1_RUNTIME_CONTRACT_V2, urtq1_leaf_bytes
from vllm_pqx.spec_ext import URTQ1_MARKER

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
    assert ck.must_understand == {"urtq1", "custom_rotation"}
    assert sum(r["n_bytes"] for r in leaf.stored_tensors.values()) == row["payload_bytes"]
    assert urtq1_leaf_bytes(16, 32, k2, wire=True) == row["payload_bytes"]
    raw = load_file(tmp_path / "model.safetensors")
    assert raw["proj.urtq1"].tobytes() == struct.pack("<I", URTQ1_MARKER) and raw["proj.urtq1"].item() == 0x31515455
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
    assert ck.must_understand == {"urtq1", "custom_rotation", "bf16_scales"}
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
def test_bad_urtq1_rejected_before_mapping(tmp_path, case):
    leaf = descriptor(6.5)
    data = payload("proj")
    changes = {}
    if case in ("rate", "low_rate", "bool_rate"):
        leaf["bits_per_weight"] = {"rate": 7.5, "low_rate": 0.5, "bool_rate": True}[case]
    if case == "marker" or case == "excluded_bypass":
        data["proj.urtq1"] = ("I32", [], b"ATG2")
    if case == "excluded_bypass":
        changes["excluded_components"] = ["proj"]
    if case == "marker_shape":
        data["proj.urtq1"] = ("I32", [1], struct.pack("<I", URTQ1_MARKER))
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
        changes["must_understand"] = {"unknown_token": ["urtq1", "custom_rotation", "future"],
                                      "duplicate_token": ["urtq1", "urtq1", "custom_rotation"],
                                      "missing_token": ["urtq1"]}[case]
    if case == "stripped":
        leaf = {}
        changes.update(codebook="none", must_understand=[])
    if case == "extra_field":
        leaf["calibration"] = {"seed": 2026}
    if case == "summary_calibration":
        changes["calibration"] = {"seq_len": 128}
    if case == "summary_unknown":
        changes["encoder"] = "unpublished"
    if case == "wrong_book":
        changes["codebook"] = "none"
    if case == "strict_profile":
        changes["compat_profile"] = "legacy-1.7-strict"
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


def test_exact_urtq_spans_for_qwen_narrow_projection(tmp_path):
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
    with pytest.raises(ValueError, match="urtq1_unaligned_shard"):
        tp_spans.plan_leaf_spans(leaf, header, length, axis="col", segments=((0, 8), (8, 8)))


@pytest.mark.parametrize("declared,bits", [(dict(activation_format="fp8_e4m3"), 8), (dict(activation_format="int8", activation_bits=8), 8),
                                            (dict(activation_format="nvfp4"), 4), (dict(activation_format="iu4"), 4), (dict(activation_bits=16), 16)])
def test_urtq1_leaf_loads_with_a_declared_activation_format(tmp_path, declared, bits):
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
def test_urtq1_leaf_with_a_format_that_has_no_urtq1_mode_is_refused_at_load(tmp_path, fmt):
    checkpoint(tmp_path, payload("proj"), {"proj": {**descriptor(6.5), "activation_format": fmt}}, tokens=("per_leaf_activation_precision_v2",))
    with pytest.raises(ValueError, match="activation_format"):
        spec.load_and_validate_checkpoint(tmp_path)


def test_urtq1_schema_constrains_stored_tensors_and_marker(tmp_path):
    schema_path = Path(__file__).parents[1] / "docs" / "pqx_config.schema.json"
    validator = Draft202012Validator(json.loads(schema_path.read_text()))
    desc = descriptor(6.5)
    checkpoint(tmp_path, payload("proj"), {"proj": desc})
    base = json.loads((tmp_path / "quantization_config.json").read_text())
    validator.validate(base)  # Omitted stored_tensors remains valid.

    for marker_dtype in ("I32", "torch.int32"):
        good = base | {"tensor_storage": {"proj": dict(desc, stored_tensors={
            "proj.urtq1": {"dtype": marker_dtype, "shape": [], "n_bytes": 4},
        })}}
        validator.validate(good)

    bad_stored = (
        None,
        {},
        {"proj.urtq1": {"dtype": "F32", "shape": [], "n_bytes": 4}},
        {"proj.urtq1": {"dtype": "I32", "shape": [1], "n_bytes": 4}},
        {"proj.urtq1": {"dtype": "I32", "shape": [], "n_bytes": 8}},
        {"proj.urtq1": {"dtype": "I32", "shape": [], "n_bytes": 4, "extra": 1}},
        {"proj.weight": {"dtype": "BF16", "shape": [16, 32], "n_bytes": 1024}},
    )
    for stored in bad_stored:
        bad = base | {"tensor_storage": {"proj": dict(desc, stored_tensors=stored)}}
        assert not validator.is_valid(bad), f"expected schema rejection for tensor_storage stored_tensors={stored!r}"

    # leaf_overrides must enforce the exact same .urtq1 marker and stored_tensors constraints
    # both when quant_format="urtq1" is explicit on the override and when inherited from leaf_defaults.
    default = {key: value for key, value in desc.items() if key != "bits_per_weight"}
    checkpoint(tmp_path, payload("proj"), {"proj": {"bits_per_weight": 6.5}}, defaults=default)
    ov_base = json.loads((tmp_path / "quantization_config.json").read_text())
    validator.validate(ov_base)

    for marker_dtype in ("I32", "torch.int32"):
        valid_marker = {"proj.urtq1": {"dtype": marker_dtype, "shape": [], "n_bytes": 4}}
        validator.validate(ov_base | {"leaf_overrides": {"proj": {"bits_per_weight": 6.5, "stored_tensors": valid_marker}}})
        validator.validate(ov_base | {"leaf_overrides": {"proj": {
            "quant_format": "urtq1", "bits_per_weight": 6.5, "stored_tensors": valid_marker,
        }}})

    # Non-URTQ1 leaf override (e.g., bf16 weight) remains valid under URTQ1 leaf_defaults.
    validator.validate(ov_base | {"leaf_overrides": {"norm": {
        "quant_format": "bf16",
        "stored_tensors": {"norm.weight": {"dtype": "BF16", "shape": [16], "n_bytes": 32}},
    }}})

    for stored in bad_stored:
        # Inherited quant_format="urtq1" from leaf_defaults:
        bad_inherited = ov_base | {"leaf_overrides": {"proj": {"bits_per_weight": 6.5, "stored_tensors": stored}}}
        assert not validator.is_valid(bad_inherited), f"expected inherited leaf_overrides rejection for {stored!r}"
        # Explicit quant_format="urtq1" on the override:
        bad_explicit = ov_base | {
            "leaf_defaults": {"quant_format": "bf16"},
            "leaf_overrides": {"proj": {"quant_format": "urtq1", "bits_per_weight": 6.5, "stored_tensors": stored}},
        }
        assert not validator.is_valid(bad_explicit), f"expected explicit leaf_overrides rejection for {stored!r}"
    # Even on a non-URTQ1 override, a malformed .urtq1 marker descriptor is rejected.
    bad_marker_other = ov_base | {"leaf_overrides": {"norm": {
        "quant_format": "bf16",
        "stored_tensors": {"norm.urtq1": {"dtype": "F32", "shape": [], "n_bytes": 4}},
    }}}
    assert not validator.is_valid(bad_marker_other)


GOLDEN = json.loads((ASSETS / "v11.json").read_text())


def _encode(target, widths):
    """Two passes in stream order. Use an exact double intermediate for each binary16 FMA."""
    widths = widths * 64
    slots = [p for p, w in enumerate(widths) if w]
    raw = np.arange(65536, dtype=np.uint32)
    book = cubic(np.fromiter(map(byte_sum, raw), dtype=np.int32)).astype("f8")
    phase = book[(((raw << 5) | (raw >> 11)) & 65535) ^ 0xa5c3]
    history = {}
    cost = np.zeros(1 << (16 - widths[0]), dtype="f8")

    def forward(order):
        nonlocal cost
        for p in order:
            a, b = widths[p], widths[(p + (1 if widths[(p + 1) % 256] else 2)) % 256]
            scores = np.repeat(cost, 1 << a)
            for slot, emission in [(p, book)] + ([(p + 1, phase)] if not widths[(p + 1) % 256] else []):
                d = (emission - target[slot]).astype("f2").astype("f8")
                scores = (scores + d * d).astype("f2").astype("f8")
            # Ascending rows enforce the smaller-candidate tie rule.
            by_candidate = scores.reshape(1 << b, -1)
            history[p] = by_candidate.argmin(axis=0).astype("u1")
            cost = by_candidate.min(axis=0)

    def traceback(state, order):
        for p in reversed(order):
            s = state + int(history[p][state]) * len(history[p])
            trace[p] = s
            if not widths[(p + 1) % 256]:
                trace[p + 1] = s
            state = s >> widths[p]
        return state

    trace = np.empty(256, dtype="<u2")
    half = len(slots) // 2
    forward(slots[half:] + slots[:half])
    rev = [int(f"{i:05b}"[::-1], 2) for i in range(32)]
    terminal = min(np.flatnonzero(cost == cost.min()).tolist(),
                   key=lambda e: (rev[(e >> 5) & 31], rev[e & 31], e >> 10))
    boundary = traceback(terminal, slots[:half])
    cost.fill(np.inf)
    cost[boundary] = 0
    forward(slots)
    assert np.isfinite(cost[boundary]) and traceback(boundary, slots) == boundary
    bits = "".join(f"{int(trace[p]) & ((1 << widths[p]) - 1):0{widths[p]}b}" for p in slots)
    return trace, b"".join(struct.pack("<I", int(bits[j:j + 32], 2)) for j in range(0, len(bits), 32))


@pytest.mark.parametrize("q", [2, 3, 4, 5, 7])
def test_v11_golden_wire(q):
    actual = {}
    widths = URTQ1_RUNTIME_CONTRACT_V2["schedules"][str(q)]
    words = ((np.arange(1, 8 * q + 1, dtype="<u4") * 0x9E3779B9) ^ 0x243F6A88).reshape(2, 2, 2 * q)
    su = np.array([(-1)**i * (i + 1) / 32 for i in range(32)], dtype="<f2")
    sv = np.array([(48 - j) / 32 for j in range(32)], dtype="<f2")
    z = np.block([[decode_k4(tile.tobytes(), widths)[0] for tile in row] for row in words])
    nk = (z.astype("<f4") * su[:, None] * sv).T
    target = np.array([((137 * p + 29) % 1021 - 510) / 512 for p in range(256)], dtype="<f4")
    trace, wire = _encode(target, widths)
    tile, recovered = decode_k4(wire, widths)
    assert trace.tobytes() == recovered.tobytes()
    if q == 4:
        assert z.tobytes() == decode(words.view("<i2"), 2).numpy().tobytes()
    for key, array in dict(raw=words[0, 0], tile_f16=z[:16, :16], multi_raw=words, su=su, sv=sv,
                           multi_nk_f32=nk, target_f32=target, trace_u16=trace, roundtrip_f16=tile).items():
        actual[key] = hashlib.sha256(array.tobytes()).hexdigest()
    actual.update(encoded=hashlib.sha256(wire).hexdigest(), encoded_hex=wire.hex())
    assert actual == GOLDEN["vectors"][str(q)]
    assert hashlib.sha256(cubic(np.arange(1021)).tobytes()).hexdigest() == GOLDEN["book"]
