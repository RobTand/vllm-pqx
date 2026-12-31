"""Validate effective PQX metadata against physical tensor descriptors."""

import io
import json
import math
import os
import re
import struct
from dataclasses import dataclass

QUANT_METHOD = "pqx"
QUANT_METHODS = frozenset({QUANT_METHOD})
QUANT_FORMAT_URTQ1 = "urtq1"
URTQ1_CODEBOOK = "urtq1_cubic"
NONE_CODEBOOK = "none"
RING_CODEBOOK = "mul1"
CODEBOOK = RING_CODEBOOK
URTQ1_MARKER = 0x31515455
URTQ1_WEIGHT = "urtq1_trellis"
URTQ1_K2 = (*range(2, 15), 16)
URTQ1_K4_V1 = tuple(2 * k2 for k2 in URTQ1_K2)
QUARTER_TOKEN = "urtq1_quarter_rates_v1"
QUARTER_SCHEDULES = {2: [1, 0, 1, 0], 3: [1, 1, 1, 0], 5: [2, 1, 1, 1], 7: [2, 2, 2, 1]}
QUARTER_RATES = tuple(q / 4 for q in QUARTER_SCHEDULES)
URTQ1_K4 = tuple(sorted((*URTQ1_K4_V1, *QUARTER_SCHEDULES)))
_BPW_TO_K4 = {q / 4: q for q in URTQ1_K4}
URTQ1_SUFFIXES = ("ext.trellis", QUANT_FORMAT_URTQ1, "su", "sv")
CODEBOOKS = frozenset({URTQ1_CODEBOOK, NONE_CODEBOOK})
LEAF_TRELLIS_FORMATS = frozenset({QUANT_FORMAT_URTQ1})
FORMAT_VERSION = "1.0"
COMPAT_PQX = "pqx-1.0"
COMPAT_PQX_11 = "pqx-1.1"
PROFILES = {FORMAT_VERSION: COMPAT_PQX, "1.1": COMPAT_PQX_11}
PAD_TENSOR_PREFIX = "__pqx_pad__."
PAD_TENSOR_PREFIXES = (PAD_TENSOR_PREFIX,)
SIDECAR_NGRAM = "ngram_embedding.safetensors"
PLE_SIDECAR_OWNER = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"  # Qwen4
MIN_ALIGN_BYTES, RECOMMENDED_ALIGN_BYTES = 4096, 16384
ALLOWED_HEADER_ALIGNS = (MIN_ALIGN_BYTES, RECOMMENDED_ALIGN_BYTES, 65536)
ALLOWED_TENSOR_ALIGNS = (128, *ALLOWED_HEADER_ALIGNS)
MUL1_MULTIPLIER = 0x83DCD12D
STRICT_INT_RATES = tuple(range(1, 9))
STRICT_HALF_RATES = (1.5, 2.5, 3.5)
STRICT_RATES = STRICT_INT_RATES + STRICT_HALF_RATES
PAD_TO = 128
TILE = 16
URTQ1_ACTIVATION_PRECISION_TOKEN = "per_leaf_activation_precision_v2"
# Where routed experts round. In both, down reads RN_BF16(w * act), w is not applied again, and the sums are FP32. The first
# is the reference model: each complete expert output is cast to BF16. The second casts no expert output, so a TP rank can
# hold a part of one. It is another function, so an artifact must ask for it by name.
MOE_REFERENCE_TOKEN = "moe_reference_boundaries"
MOE_FP32_PARTIAL_TOKEN = "moe_tp_fp32_partial"
MOE_BOUNDARY_TOKENS = frozenset({MOE_REFERENCE_TOKEN, MOE_FP32_PARTIAL_TOKEN})
MX_TOKEN = "dsv41_native_mx_v1"
MXL1, MXL1_TOKEN = "mxl1", "dsv41_mxl1_v1"
MXL1_RATES = (2.5, 3, 3.25, 3.5, 3.75)
MXFP4, MXFP8 = "mxfp4", "mxfp8_32x32"
MX_FORMATS = (MXFP4, MXFP8)
RESERVED_MUST_UNDERSTAND_TOKENS = frozenset({
    "per_expert_mixed_k", "split_gate_up_k", "custom_rotation", "native_fp8_fp4",
    "bf16_scales", "pad_tensors", "urtq1",
    "per_leaf_activation_precision", URTQ1_ACTIVATION_PRECISION_TOKEN, *MOE_BOUNDARY_TOKENS, MX_TOKEN, MXL1_TOKEN,
})
SUPPORTED_TOKENS = RESERVED_MUST_UNDERSTAND_TOKENS | {QUARTER_TOKEN}
ACTIVATION_PRECISION_BITS = (4, 8, 16)
DEFAULT_ACTIVATION_BITS = 16
DEFAULT_DECODE_M_THRESHOLD = 8
# Activation formats of a URTQ1 leaf per precision. The trellis bytes are the same in every mode.
URTQ1_ACTIVATION_FORMATS = {16: (None, "bf16", "fp16"), 8: (None, "fp8_e4m3", "int8"), 4: (None, "nvfp4", "iu4")}
ACTIVATION_FORMAT_BITS = {
    "nvfp4": 4,  # runtime activation mode only (1x16, UE4M3 scale); never a weight format
    "iu4": 4,  # the gfx1201 4-bit activation mode of URTQ1 leaves; never a weight format
    "fp8_e4m3": 8,
    "int8": 8,  # activation mode of URTQ1 leaves
    "bf16": 16,
    "fp16": 16,
}
DEFAULT_TRELLIS_ROTATION = dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16")
DEFAULT_NATIVE_ROTATION = dict(kind="none", block_size=0, sides="none", scale_dtype="none")
NATIVE_FORMATS = ("fp8_e4m3",)
FLOAT_DTYPES = ("F16", "BF16", "F32")
SIDES = ("in_out", "in_only", "out_only", "none")
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
MAX_METADATA_BYTES = 256 * 1024 * 1024
TORCH_TO_WIRE_DTYPE = {
    "torch.int8": "I8", "torch.uint8": "U8", "torch.int16": "I16", "torch.int32": "I32",
    "torch.int64": "I64", "torch.float16": "F16", "torch.bfloat16": "BF16",
    "torch.float32": "F32", "torch.float8_e4m3fn": "F8_E4M3", "torch.float8_e5m2": "F8_E5M2", "torch.float8_e8m0fnu": "F8_E8M0",
}
WIRE_WIDTH = dict(I8=1, U8=1, I16=2, I32=4, I64=8, F16=2, BF16=2, F32=4, F8_E4M3=1, F8_E5M2=1, F8_E8M0=1)
_MULTI_SUFFIX = re.compile(r"\.(ext\.(?:trellis|weight|weight_packed)|shard_[0-9]+\.trellis)\Z")
_SHARD_TRELLIS = re.compile(r"(?:^|\.)shard_\d+\.trellis\Z")
_TRELLIS_PARTS = {(tr, su, sv, bias): frozenset({tr, su, sv, "mul1"} | ({"bias"} if bias else set()))
                  for tr in ("trellis", "ext.trellis") for su in ("suh", "su") for sv in ("svh", "sv")
                  for bias in (False, True)}
_UNSET = object()
_ORJSON = _UNSET  # orjson.loads, or None without orjson: resolved on first use, never at import
_INT64_FLOAT = 2.0 ** 63

# The per-tensor and per-leaf checks below raise directly instead of through require(), so a passing
# check never formats its message.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_pad_key(key):
    return key.startswith(PAD_TENSOR_PREFIXES)


def split_tensor_key(key):
    if (".ext." in key or ".shard_" in key) and (match := _MULTI_SUFFIX.search(key)):
        leaf, suffix = key[:match.start()], match[1]
    else:
        leaf, _, suffix = key.rpartition(".")
    if not (leaf and suffix and leaf != "ext" and not leaf.endswith(".ext")):
        raise ValueError(f"invalid tensor key {key}")
    return leaf, suffix


def extract_leaf_suffix(leaf_name, key):
    name, suffix = split_tensor_key(key)
    if name != leaf_name:
        raise ValueError(f"{key} does not belong to leaf {leaf_name}")
    return suffix


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        seen = set()
        for key, _ in pairs:
            require(key not in seen, f"duplicate key {key}")
            seen.add(key)
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _fast_loads(data):
    """Parse data with no per-object hook, with orjson when it is installed. Return _UNSET for any
    error, so that only the strict parse decides what to raise."""
    global _ORJSON
    if _ORJSON is _UNSET:
        try:
            from orjson import loads
        except ImportError:
            loads = None
        _ORJSON = loads
    try:
        return json.loads(data, parse_constant=_reject_constant) if _ORJSON is None else _ORJSON(data)
    except (ValueError, RecursionError):
        return _UNSET


def _members(obj, check_float=False):
    """Count the members of every object in a parsed JSON value. When check_float is true,
    return -1 for a float of magnitude 2**63 or more: orjson can return a float for an integer
    beyond 64 bits, where json returns an int."""
    count = 0
    stack = [obj]
    pop = stack.pop
    append = stack.append
    _dict = dict
    _list = list
    if not check_float:
        while stack:
            cur = pop()
            if type(cur) is _dict:
                count += len(cur)
                for v in cur.values():
                    t = type(v)
                    if t is _dict:
                        count += len(v)
                        for vv in v.values():
                            tt = type(vv)
                            if tt is _dict:
                                count += len(vv)
                                for vvv in vv.values():
                                    ttt = type(vvv)
                                    if ttt is _dict or ttt is _list:
                                        append(vvv)
                            elif tt is _list:
                                for vvv in vv:
                                    ttt = type(vvv)
                                    if ttt is _dict or ttt is _list:
                                        append(vvv)
                    elif t is _list:
                        for vv in v:
                            tt = type(vv)
                            if tt is _dict or tt is _list:
                                append(vv)
            else:
                for v in cur:
                    t = type(v)
                    if t is _dict or t is _list:
                        append(v)
        return count
    _float = float
    limit = _INT64_FLOAT
    while stack:
        cur = pop()
        if type(cur) is _dict:
            count += len(cur)
            cur = cur.values()
        for v in cur:
            t = type(v)
            if t is _dict or t is _list:
                append(v)
            elif t is _float and not -limit < v < limit:
                return -1
    return count


def _string_colons(obj):
    """Count the ':' characters in the keys and string values of a parsed JSON value."""
    count, stack = 0, [[obj]]
    while stack:
        cur = stack.pop()
        if type(cur) is dict:
            count += "".join(cur).count(":")
            cur = cur.values()
        for v in cur:
            t = type(v)
            if t is str:
                count += v.count(":")
            elif t is dict or t is list:
                stack.append(v)
    return count


def _single_colons(data, text):
    """True if each ':' in a parsed string of data comes from one raw ':' of data: str or UTF-8 data
    without a \\u003a escape. This byte search cannot see an escape in UTF-16 or UTF-32 data."""
    if text:
        return "\\u003a" not in data and "\\u003A" not in data
    return (json.detect_encoding(data) in ("utf-8", "utf-8-sig")
            and b"\\u003a" not in data and b"\\u003A" not in data)


def _json(data):
    """Parse one JSON object. Refuse a duplicate key at any depth, NaN and Infinity.

    The parse with no per-object hook is proved free of duplicate keys by counting. Each member of each
    object in the text has one structural ':' (byte 0x3A in UTF-8, UTF-16 or UTF-32), and a duplicate
    key drops a member from the parsed result. So the parsed member count equals the ':' count only
    when no member was dropped and no string holds a ':'. With str or UTF-8 data and no escaped colon,
    the colons in the parsed strings are added back, which proves the same for strings that hold ':'.
    Every other case takes the strict parse, which raises exactly what it always raised."""
    text = isinstance(data, str)
    colons = data.count(":" if text else b":")
    obj = _fast_loads(data)
    if obj is not _UNSET:
        members = _members(obj, _ORJSON is not None) if type(obj) is dict or type(obj) is list else 0
        if 0 <= members != colons and _single_colons(data, text):
            members += _string_colons(obj)
        if members != colons:
            obj = _UNSET
    if obj is _UNSET:
        obj = json.loads(data, object_pairs_hook=_unique, parse_constant=_reject_constant)
    require(isinstance(obj, dict), "invalid JSON object")
    return obj


def _rate_json(data):
    """Validate decimal rate tokens before a binary64 conversion can round them to a supported rate."""
    from decimal import Decimal

    def numbers(value):
        if type(value) is list:
            return [numbers(item) for item in value]
        return float(value) if type(value) is Decimal else value

    def exact(pairs):
        obj = _unique(pairs)
        rate = obj.get("bits_per_weight")
        if type(rate) is Decimal:
            require(rate in _BPW_TO_K4 or rate in MXL1_RATES, "invalid urtq1 bits_per_weight")
        for key, value in pairs:
            if type(value) in (list, Decimal):
                obj[key] = numbers(value)
        return obj

    obj = json.loads(data, parse_float=Decimal, object_pairs_hook=exact, parse_constant=_reject_constant)
    require(isinstance(obj, dict), "invalid JSON object")
    return obj


def read_metadata(path, data=None, *, exact_rates=False):
    """Parse a metadata file. data holds its bytes when the caller has hashed them, so nobody reads the path twice."""
    parse = _rate_json if exact_rates else _json
    limit = MAX_METADATA_BYTES
    message = f"{path.name} exceeds metadata limit of {limit} bytes"
    with (path.open("rb") if data is None else io.BytesIO(data)) as raw:
        require((os.fstat(raw.fileno()).st_size if data is None else len(data)) <= limit, message)
        if path.suffix == ".json":
            data = raw.read(limit + 1)
            require(len(data) <= limit, message)
            return parse(data)
        errors = (OSError, EOFError)
        if path.suffix == ".gz":
            import gzip
            import zlib

            reader = gzip.open
            errors += (zlib.error,)
        elif path.suffix == ".zst":
            try:
                from compression import zstd
                reader = zstd.open
            except ImportError:
                try:
                    import zstandard as zstd
                except ImportError as exc:
                    raise ImportError("Zstandard requires Python 3.14+ (compression.zstd) or pip install zstandard") from exc
                decompressor = zstd.ZstdDecompressor()

                def reader(source):
                    return decompressor.stream_reader(source, read_across_frames=True)
            errors += (getattr(zstd, "ZstdError", OSError),)
        else:
            raise ValueError(f"unsupported metadata file {path.name}")
        buf = bytearray()
        try:
            with reader(raw) as stream:
                while chunk := stream.read(min(65536, limit + 1 - len(buf))):
                    buf.extend(chunk)
                    require(len(buf) <= limit, message)
        except errors as exc:
            raise ValueError(f"invalid compressed metadata {path.name}") from exc
    return parse(buf)


def valid_shape(shape):
    if not isinstance(shape, list):
        return False
    for s in shape:
        if type(s) is not int or s < 0:
            return False
    return True


def _read_exact(file, length, message):
    data = file.read(length)
    if len(data) == length:
        return data
    buf = bytearray(data)
    while buf and len(buf) < length and (chunk := file.read(length - len(buf))):
        buf.extend(chunk)
    require(len(buf) == length, message)
    return bytes(buf)


def _read_header(file, size):
    message = "short safetensors header"
    length, = struct.unpack("<Q", _read_exact(file, 8, message))
    require(0 < length <= min(MAX_SAFETENSORS_HEADER_BYTES, size - 8), "invalid header length")
    raw = _read_exact(file, length, message)
    return _json(raw.decode("utf-8")), length


def _tensor_bounds(key, desc):
    if not isinstance(desc, dict):
        raise ValueError(f"missing or invalid tensor {key}")
    bounds = desc.get("data_offsets")
    if not (isinstance(bounds, list) and len(bounds) == 2 and type(start := bounds[0]) is int
            and type(end := bounds[1]) is int and start >= 0 and end >= 0):
        raise ValueError(f"{key} offsets")
    dtype, shape = desc.get("dtype"), desc.get("shape")
    if not (valid_shape(shape) and isinstance(dtype, str) and dtype in WIRE_WIDTH):
        raise ValueError(f"{key} shape or dtype")
    rank = len(shape)
    if rank == 1:
        count = shape[0]
    elif rank == 3:
        count = shape[0] * shape[1] * shape[2]
    elif rank == 0:
        count = 1
    elif rank == 2:
        count = shape[0] * shape[1]
    else:
        count = math.prod(shape)
    if end - start != count * WIRE_WIDTH[dtype]:
        raise ValueError(f"{key} non-contiguous offsets or byte width")
    return bounds


def read_header(file, size=None, widths=WIRE_WIDTH):
    """Return descriptors in physical order without reading any tensor data.

    Check each descriptor in header order, then the contiguity of the spans in offset order. size is the length of the
    whole file when file holds only its header. widths names the accepted dtypes and their bytes."""
    size = os.fstat(file.fileno()).st_size if size is None else size
    header, length = _read_header(file, size)
    metadata = header.pop("__metadata__", {})
    require(isinstance(metadata, dict) and all(isinstance(v, str) for v in metadata.values()), "invalid metadata")
    spans = []
    for key, desc in header.items():
        if not isinstance(desc, dict):
            raise ValueError(f"missing or invalid tensor {key}")
        bounds = desc.get("data_offsets")
        if not (isinstance(bounds, list) and len(bounds) == 2 and type(start := bounds[0]) is int
                and type(end := bounds[1]) is int and start >= 0 and end >= 0):
            raise ValueError(f"{key} offsets")
        dtype, shape = desc.get("dtype"), desc.get("shape")
        if not (valid_shape(shape) and isinstance(dtype, str) and dtype in widths):
            raise ValueError(f"{key} shape or dtype")
        rank = len(shape)
        if rank == 1:
            count = shape[0]
        elif rank == 3:
            count = shape[0] * shape[1] * shape[2]
        elif rank == 0:
            count = 1
        elif rank == 2:
            count = shape[0] * shape[1]
        else:
            count = math.prod(shape)
        if end - start != count * widths[dtype]:
            raise ValueError(f"{key} non-contiguous offsets or byte width")
        spans.append((start, end, key, dtype, shape))
    spans.sort()  # Keys are unique, so the sort never compares dtype or shape.
    tensors, cursor = {}, 0
    for start, end, key, dtype, shape in spans:
        if cursor != start:
            raise ValueError(f"{key} non-contiguous offsets or byte width")
        tensors[key] = {"dtype": dtype, "shape": shape, "n_bytes": end - start}
        cursor = end
    require(cursor == size - 8 - length, "truncated shard or trailing bytes")
    return metadata, tensors, 8 + length


def validate_extended_tokens(must_understand, required_tokens, supported_tokens, compat_profile):
    require(compat_profile in PROFILES.values(), "invalid compat_profile")
    for group in (must_understand, required_tokens, supported_tokens):
        require(isinstance(group, (list, tuple, set, frozenset)) and
                all(isinstance(t, str) for t in group), "invalid must_understand tokens")
    tokens = frozenset(must_understand)
    require(len(tokens) == len(must_understand), "duplicate must_understand tokens")
    require((QUARTER_TOKEN in tokens) == (compat_profile == COMPAT_PQX_11),
            f"{QUARTER_TOKEN} requires exactly {COMPAT_PQX_11}")
    unknown = (tokens | set(required_tokens)) - SUPPORTED_TOKENS
    missing = set(required_tokens) - tokens
    unsupported = tokens - set(supported_tokens)
    require(not unknown, f"unknown must_understand {sorted(unknown)}")
    require(not missing, f"undeclared must_understand {sorted(missing)}")
    require(not unsupported, f"unsupported must_understand {sorted(unsupported)}")
    require(not MOE_BOUNDARY_TOKENS <= tokens, f"{sorted(MOE_BOUNDARY_TOKENS)} are two functions; an artifact declares one")
    require(MXL1_TOKEN not in tokens or MOE_BOUNDARY_TOKENS & tokens, f"{MXL1_TOKEN} needs a DSV4.1 MoE boundary")
    require(MX_TOKEN not in tokens or MOE_BOUNDARY_TOKENS & tokens, f"{MX_TOKEN} needs a DSV4.1 MoE boundary")
    return tokens


def rotation_tokens(name, rotation, default):
    # A built-in default is valid, so a rotation equal to it needs no token. Equality alone also accepts
    # block_size 128.0 or False, which the full check refuses.
    if ((default is DEFAULT_TRELLIS_ROTATION or default is DEFAULT_NATIVE_ROTATION) and isinstance(rotation, dict)
            and rotation == default and type(rotation["block_size"]) is int):
        return set()
    if not (isinstance(rotation, dict) and rotation.keys() == default.keys()):
        raise ValueError(f"{name} rotation keys")
    kind, block = rotation["kind"], rotation["block_size"]
    if not (kind in ("hadamard", "none") and type(block) is int and block == (PAD_TO if kind == "hadamard" else 0)):
        raise ValueError(f"{name} rotation kind or block_size")
    sides, dtype = rotation["sides"], rotation["scale_dtype"]
    if not (sides in SIDES and ((kind == "none") == (sides == "none"))):
        raise ValueError(f"{name} rotation sides")
    allowed_dtypes = ("fp16", "bf16", "none") if default["scale_dtype"] == "none" else ("fp16", "bf16")
    if dtype not in allowed_dtypes:
        raise ValueError(f"{name} rotation scale_dtype")
    tokens = {"custom_rotation"} if rotation != default else set()
    if dtype == "bf16":
        tokens.add("bf16_scales")
    return tokens


def bpw_to_k4(rate, *, canonical=True):
    """Look up an exact rate. Only PQX 1.0 permits a float for a whole rate."""
    require(type(rate) in (int, float) and rate in _BPW_TO_K4
            and (not canonical or type(rate) is int or not rate.is_integer()), "invalid urtq1 bits_per_weight")
    return _BPW_TO_K4[rate]


def k2_of(k4):
    require(type(k4) is int and k4 in URTQ1_K4_V1, "URTQ1 ABI 1 cannot represent this k4")
    return k4 // 2


def check_plan_words(k, n, k4):
    require(max(k, n) < 2**31 and (k // TILE) * (n // TILE) * (2 * k4) < 2**31,
            "URTQ1 dimensions and trellis word count must fit int32")


@dataclass(frozen=True)
class Urtq1LeafPlan:
    in_features: int
    out_features: int
    k2: int
    tile_words: int
    scale_dtype: str
    required_tokens: frozenset[str]

    @property
    def k4(self):
        return 2 * self.k2


@dataclass(frozen=True)
class Urtq1LeafPlanV2:
    in_features: int
    out_features: int
    k4: int
    tile_words: int
    scale_dtype: str
    required_tokens: frozenset[str]

    @property
    def k2(self):
        return k2_of(self.k4)


def validate_urtq1_leaf(name, parts, rate, rotation, *, logical=None, tile_words=None, compat_profile=COMPAT_PQX):
    require(compat_profile in PROFILES.values(), "invalid compat_profile")
    k4 = bpw_to_k4(rate, canonical=compat_profile == COMPAT_PQX_11)
    tokens = rotation_tokens(name, rotation, DEFAULT_TRELLIS_ROTATION)
    require(rotation["kind"] == "none", f"{name} urtq1 rotation must be none")
    expected = set(URTQ1_SUFFIXES)
    require(parts.keys() in (expected, expected | {"bias"}), f"{name} urtq1 tensor suffixes")
    dtype, dims = parts["ext.trellis"]
    if k4 in QUARTER_SCHEDULES:
        require(compat_profile == COMPAT_PQX_11, f"{name} urtq1 bits_per_weight requires {COMPAT_PQX_11}")
        tokens.add(QUARTER_TOKEN)
    words = 4 * k4
    require(dtype == "I16" and len(dims) == 3 and all(type(v) is int and v > 0 for v in dims)
            and dims[2] == words and (tile_words is None or type(tile_words) is int and tile_words == words),
            f"{name} urtq1 trellis dtype, shape or tile_words")
    k, n = TILE * dims[0], TILE * dims[1]
    require(logical is None or valid_shape(logical) and logical == [k, n], f"{name} urtq1 logical_shape")
    require(parts["urtq1"] == ("I32", []), f"{name} urtq1 marker dtype or shape")
    scale_dtype = rotation["scale_dtype"]
    tag = "F16" if scale_dtype == "fp16" else "BF16"
    require(parts["su"] == (tag, [k]) and parts["sv"] == (tag, [n]), f"{name} urtq1 scale dtype or shape")
    if "bias" in parts:
        tag, dims = parts["bias"]
        require(tag in FLOAT_DTYPES and dims == [n], f"{name} urtq1 bias dtype or shape")
    required = frozenset(tokens | {"urtq1"})
    if compat_profile == COMPAT_PQX_11:
        check_plan_words(k, n, k4)
        return Urtq1LeafPlanV2(k, n, k4, words, scale_dtype, required)
    return Urtq1LeafPlan(k, n, k2_of(k4), words, scale_dtype, required)


def validate_pad_tensors(ordered_keys, has_index, compat_profile, must_understand):
    pads, seen_shard, pad_after_shard = set(), False, False
    for key in ordered_keys:
        if is_pad_key(key):
            require(compat_profile in PROFILES.values(), "pad_tensors require a PQX profile")
            require(isinstance(must_understand, (list, tuple, set, frozenset))
                    and "pad_tensors" in must_understand, "undeclared pad_tensors")
            require(has_index is True, "pad_tensors require index")
            pad_after_shard = seen_shard
            pads.add(key)
        elif "shard_" in key and _SHARD_TRELLIS.search(key):
            if pad_after_shard:
                raise ValueError(f"pad between PLE shards at {key}")
            seen_shard = True
    return frozenset(pads)


def validate_trellis_layout(leaf, parts, logical):
    """Validate physical 128-aligned 3D trellis wire layout descriptors."""
    name, tr = leaf.name, leaf.trellis_suffix
    su, sv = leaf.su_suffix, leaf.sv_suffix
    if not (tr in ("trellis", "ext.trellis") and su in ("suh", "su") and sv in ("svh", "sv")):
        raise ValueError(f"{name} invalid trellis suffixes")
    expected = _TRELLIS_PARTS[tr, su, sv, bool(leaf.has_bias)]
    if parts.keys() != expected:
        raise ValueError(f"{name} unexpected suffix {parts.keys() ^ expected}")
    if parts["mul1"] != ("I32", []):
        raise ValueError(f"{name}.mul1 shape or dtype")
    dtype, shape = parts[tr]
    if not (dtype == "I16" and len(shape) == 3 and all(shape)):
        raise ValueError(f"{name}.{tr} shape or dtype")
    rows, cols, words = shape
    pads = rows * TILE, cols * TILE
    if pads[0] % PAD_TO or pads[1] % PAD_TO:
        raise ValueError(f"{name}.{tr} alignment")
    if logical is not None and not (valid_shape(logical) and len(logical) == 2 and
                                    all(p - PAD_TO < n <= p for n, p in zip(logical, pads))):
        raise ValueError(f"{name} logical_shape")
    scale_dtype = "BF16" if leaf.rotation.get("scale_dtype") == "bf16" else "F16"
    for suffix, length in zip((su, sv), pads):
        expected = (scale_dtype, [length]) if suffix.endswith("h") else ("I16", [length // TILE])
        if parts[suffix] != expected:
            raise ValueError(f"{name}.{suffix} shape or dtype")
    if leaf.has_bias:
        d, s = parts["bias"]
        if not (d == "F16" and s in ([pads[1]], [(logical or pads)[1]])):
            raise ValueError(f"{name}.bias")
    return pads, words


def mx_shape(name, fmt, parts):
    """Return (K, N) from the unmodified DSV4.1 weight and scale planes."""
    packed = fmt == MXFP4
    tag, dims = parts.get("weight", (None, ()))
    require(tag == ("I8" if packed else "F8_E4M3") and len(dims) == 2 and min(dims) > 0, f"{name} invalid {fmt} weight")
    n, k = dims[0], dims[1] * (2 if packed else 1)
    require(k % 32 == 0 and n % 32 == 0 and parts.keys() == {"weight", "scale"}
            and parts["scale"] == ("F8_E8M0", [n if packed else n // 32, k // 32]), f"{name} invalid {fmt} scale grid")
    return k, n


def mx_layout(fmt, row):
    """For each plane, give the physical TP axis and the logical elements in one stored unit."""
    packed = fmt == MXFP4
    return {"weight": (int(row), 2 if row and packed else 1), "scale": (int(row), 1 if not row and packed else 32)}


def validate_native_layout(fmt, strategy, group, block, scale):
    require(fmt in NATIVE_FORMATS, f"unknown quant_format {fmt}")
    require(strategy in ("block", "channel") and group is None, f"{fmt} scale_strategy or group_size")
    expected_scale = "weight_scale_inv" if strategy == "block" else "weight_scale"
    require(scale == expected_scale, f"{fmt} {strategy} requires {expected_scale}")
    if strategy == "block":
        require(isinstance(block, (list, tuple)) and tuple(block) == (PAD_TO, PAD_TO)
                and all(type(n) is int for n in block), f"{fmt} block_structure")
    else:
        require(block is None, f"{fmt} unexpected block_structure")


def native_rotation_tokens(name, rotation, d, n):
    tokens = rotation_tokens(name, rotation, DEFAULT_NATIVE_ROTATION)
    if tokens:
        require(rotation["block_size"] == PAD_TO and rotation["scale_dtype"] != "none",
                f"{name} custom_rotation requires block_size 128 and scales")
        sides = rotation["sides"]
        require(sides not in ("in_out", "in_only") or d % PAD_TO == 0, f"{name} input alignment")
        require(sides not in ("in_out", "out_only") or n % PAD_TO == 0, f"{name} output alignment")
    return tokens | {"native_fp8_fp4"}


@dataclass(frozen=True)
class NativeLeafPlan:
    in_features: int
    out_features: int
    weight_name: str
    weight_scale_name: str
    is_rotated: bool
    required_tokens: frozenset


def validate_native_leaf(name, quant_format, parts, scale_strategy, group_size, block_structure, rotation):
    """Use the plugin's suffix -> (wire dtype, shape) map."""
    fmt = quant_format
    scale = "weight_scale_inv" if "weight_scale_inv" in parts else "weight_scale"
    validate_native_layout(fmt, scale_strategy, group_size, block_structure, scale)
    weight = "weight" if rotation == DEFAULT_NATIVE_ROTATION else "ext.weight"
    actual = {}
    for key, (tag, shape) in parts.items():
        require(isinstance(shape, (list, tuple)) and all(type(i) is int and i > 0 for i in shape),
                f"{name}.{key} shape")
        actual[key] = (tag, tuple(shape))
    require(weight in actual and len(actual[weight][1]) == 2, f"{name}.{weight} shape")
    n, d = actual[weight][1]
    shape = (n, 1) if scale_strategy == "channel" else (-(-n // PAD_TO), -(-d // PAD_TO))
    expected = {weight: ("F8_E4M3", (n, d)), scale: ("F32", shape)}
    tokens = native_rotation_tokens(name, rotation, d, n)
    if "custom_rotation" in tokens:
        dtype = "BF16" if rotation["scale_dtype"] == "bf16" else "F16"
        if rotation["sides"] in ("in_only", "in_out"):
            expected["suh"] = (dtype, (d,))
        if rotation["sides"] in ("out_only", "in_out"):
            expected["svh"] = (dtype, (n,))
    if "bias" in actual:
        b_dtype, b_shape = actual["bias"]
        require(b_dtype in FLOAT_DTYPES and b_shape == (n,),
                f"{name}.bias expected one of {FLOAT_DTYPES} ({n},), got {actual['bias']}")
        expected["bias"] = (b_dtype, (n,))
    require(actual.keys() == expected.keys(), f"{name} invalid suffixes {actual.keys() ^ expected.keys()}")
    for key, desc in expected.items():
        require(actual[key] == desc, f"{name}.{key} expected {desc}, got {actual[key]}")
    return NativeLeafPlan(d, n, weight, scale, "custom_rotation" in tokens, frozenset(tokens))


def validate_leaf_activation_precision(
    name,
    activation_bits=None,
    activation_format=None,
):
    """Validate optional per-leaf activation_bits (4 | 8 | 16) and activation_format.

    Returns ``(resolved_bits, resolved_format, required_tokens)``.
    Fails closed on bool/non-int bit widths, unknown formats and bit/format mismatch.
    """
    if activation_bits is None and activation_format is None:
        return DEFAULT_ACTIVATION_BITS, None, frozenset()
    if activation_format is not None:
        require(isinstance(activation_format, str) and activation_format in ACTIVATION_FORMAT_BITS,
                f"{name} unknown activation_format {activation_format!r}")
        fmt_bits = ACTIVATION_FORMAT_BITS[activation_format]
    else:
        fmt_bits = None
    if activation_bits is not None:
        require(type(activation_bits) is int and activation_bits in ACTIVATION_PRECISION_BITS,
                f"{name} invalid activation_bits {activation_bits!r}; expected one of {ACTIVATION_PRECISION_BITS}")
        if fmt_bits is not None:
            require(activation_bits == fmt_bits,
                    f"{name} activation_bits={activation_bits} conflicts with activation_format={activation_format!r}")
        bits = activation_bits
    else:
        bits = fmt_bits
    tokens = frozenset({"per_leaf_activation_precision"}) if bits < DEFAULT_ACTIVATION_BITS else frozenset()
    return bits, activation_format, tokens


def resolve_effective_activation_bits(
    leaf_activation_bits,
    *,
    hw_min_supported_act_bits,
    is_decode=False,
):
    """Fail-closed monotonic runtime safety invariant: NEVER silently demote precision.

    - Decode (M <= decode_m_threshold) ALWAYS executes at A16 (>= leaf_activation_bits).
    - Prefill executes at ``max(leaf_activation_bits, hw_min_supported_act_bits)``.
    """
    require(type(leaf_activation_bits) is int and leaf_activation_bits in ACTIVATION_PRECISION_BITS,
            f"invalid leaf_activation_bits {leaf_activation_bits!r}")
    require(type(hw_min_supported_act_bits) is int and hw_min_supported_act_bits in ACTIVATION_PRECISION_BITS,
            f"invalid hw_min_supported_act_bits {hw_min_supported_act_bits!r}")
    if is_decode:
        return DEFAULT_ACTIVATION_BITS
    return max(leaf_activation_bits, hw_min_supported_act_bits)


def resolve_fused_group_activation_bits(
    leaf_activation_bits_seq,
    *,
    hw_min_supported_act_bits,
    is_decode=False,
):
    """Monotonic join across fused siblings (q/k/v or gate/up): max(leaf_bits) then max(..., hw_min)."""
    bits_list = list(leaf_activation_bits_seq)
    require(bool(bits_list), "empty fused leaf activation_bits sequence")
    for b in bits_list:
        require(type(b) is int and b in ACTIVATION_PRECISION_BITS, f"invalid leaf activation_bits {b!r}")
    return resolve_effective_activation_bits(
        max(bits_list),
        hw_min_supported_act_bits=hw_min_supported_act_bits,
        is_decode=is_decode,
    )


def assert_activation_precision_monotonic(leaf_activation_bits, executed_activation_bits, *, name=""):
    """Fail-closed guard refusing any runtime dispatch that demotes below PACT's assigned precision."""
    require(type(leaf_activation_bits) is int and leaf_activation_bits in ACTIVATION_PRECISION_BITS,
            f"{name} invalid leaf_activation_bits {leaf_activation_bits!r}")
    require(type(executed_activation_bits) is int and executed_activation_bits in ACTIVATION_PRECISION_BITS,
            f"{name} invalid executed_activation_bits {executed_activation_bits!r}")
    if executed_activation_bits < leaf_activation_bits:
        prefix = f"{name}: " if name else ""
        raise RuntimeError(
            f"{prefix}monotonic activation safety violation: refused to demote "
            f"leaf activation_bits={leaf_activation_bits} to executed A{executed_activation_bits}"
        )
