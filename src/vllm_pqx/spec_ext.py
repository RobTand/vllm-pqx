"""Validate effective PQX metadata against physical tensor descriptors."""

import json
import math
import os
import re
import struct
from dataclasses import dataclass

from ._runtime import get_ext

QUANT_METHOD, COMPAT_QUANT_METHOD = "pqx", "exl3"
QUANT_METHODS = frozenset({QUANT_METHOD, COMPAT_QUANT_METHOD})
QUANT_FORMAT_EXL3, QUANT_FORMAT_MUL1 = "exl3", "mul1"
QUANT_FORMAT_RTQ1, QUANT_FORMAT_RTQ2 = "rtq1", "rtq2"
QUANT_FORMAT_UTQ1 = "utq1"
UTQ1_CODEBOOK = "utq1_cubic"
UTQ1_MARKER = 0x31515455
UTQ1_WEIGHT = "utq1_trellis"
UTQ1_K2 = (*range(4, 15), 16)
UTQ1_SUFFIXES = ("ext.trellis", QUANT_FORMAT_UTQ1, "su", "sv")
CODEBOOK = QUANT_FORMAT_MUL1
LEGACY_TRELLIS_FORMATS = frozenset({CODEBOOK, QUANT_FORMAT_RTQ1, QUANT_FORMAT_RTQ2, QUANT_FORMAT_EXL3})
CODEBOOKS = (LEGACY_TRELLIS_FORMATS - {QUANT_FORMAT_EXL3}) | {UTQ1_CODEBOOK}
LEAF_TRELLIS_FORMATS = LEGACY_TRELLIS_FORMATS | {QUANT_FORMAT_UTQ1}
FORMAT_VERSION = "1.0"
COMPAT_STRICT, COMPAT_PQX = "exllamav3-1.7-strict", "pqx-1.0"
PAD_TENSOR_PREFIX, LEGACY_PAD_TENSOR_PREFIX = "__pqx_pad__.", "__exl3_pad__."
PAD_TENSOR_PREFIXES = (PAD_TENSOR_PREFIX, LEGACY_PAD_TENSOR_PREFIX)
SIDECAR_NGRAM = "ngram_embedding.safetensors"
MIN_ALIGN_BYTES, RECOMMENDED_ALIGN_BYTES = 4096, 16384
ALLOWED_HEADER_ALIGNS = (MIN_ALIGN_BYTES, RECOMMENDED_ALIGN_BYTES, 65536)
ALLOWED_TENSOR_ALIGNS = (128, *ALLOWED_HEADER_ALIGNS)
MUL1_MULTIPLIER = 0x83DCD12D
STRICT_INT_RATES = tuple(range(1, 9))
STRICT_HALF_RATES = (1.5, 2.5, 3.5)
STRICT_RATES = STRICT_INT_RATES + STRICT_HALF_RATES
EXTENDED_HALF_RATES = (4.5, 5.5, 6.5)
CANONICAL_PERIOD16_MASKS = (
    0x0000, 0x8000, 0x8080, 0x8420, 0x8888, 0x9248, 0xA4A4, 0xAA54,
    0xAAAA, 0xD5AA, 0xDADA, 0xEDB6, 0xEEEE, 0xFBDE, 0xFEFE, 0xFFFE,
)
HALF_MASK = CANONICAL_PERIOD16_MASKS[8]
PAD_TO = 128
TILE = 16
F16_MIN_NORMAL = 2.0 ** -14
F16_MAX = 65504.0
M_MID = math.sqrt(F16_MAX * F16_MIN_NORMAL)
RESERVED_MUST_UNDERSTAND_TOKENS = frozenset({
    "per_expert_mixed_k", "split_gate_up_k", "extended_half_rates", "period16_mask",
    "arbitrary_period16_mask", "custom_rotation", "native_fp8_fp4", "bf16_scales", "pad_tensors", "rtq1", "rtq2", "utq1",
    "per_leaf_activation_precision",
})
ACTIVATION_PRECISION_BITS = (4, 8, 16)
DEFAULT_ACTIVATION_BITS = 16
DEFAULT_DECODE_M_THRESHOLD = 8
ACTIVATION_FORMAT_BITS = {
    "nvfp4": 4,
    "nvfp4_static": 4,
    "mxfp4": 4,
    "fp8_e4m3": 8,
    "mxfp8_e4m3": 8,
    "bf16": 16,
    "fp16": 16,
}
DEFAULT_TRELLIS_ROTATION = dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16")
DEFAULT_NATIVE_ROTATION = dict(kind="none", block_size=0, sides="none", scale_dtype="none")
NATIVE_FORMATS = ("fp8_e4m3", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4", "nvfp4")
FLOAT_DTYPES = ("F16", "BF16", "F32")
SIDES = ("in_out", "in_only", "out_only", "none")
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
MAX_METADATA_BYTES = 256 * 1024 * 1024
TORCH_TO_WIRE_DTYPE = {
    "torch.int8": "I8", "torch.uint8": "U8", "torch.int16": "I16", "torch.int32": "I32",
    "torch.int64": "I64", "torch.float16": "F16", "torch.bfloat16": "BF16",
    "torch.float32": "F32", "torch.float8_e4m3fn": "F8_E4M3", "torch.float8_e5m2": "F8_E5M2",
}
WIRE_WIDTH = dict(I8=1, U8=1, I16=2, I32=4, I64=8, F16=2, BF16=2, F32=4, F8_E4M3=1, F8_E5M2=1)
STRICT_DTYPES = frozenset({"I8", "U8", "I16", "I32", "I64", *FLOAT_DTYPES})
_MULTI_SUFFIX = re.compile(r"\.(ext\.(?:trellis|weight|weight_packed)|shard_[0-9]+\.trellis)\Z")
_SHARD_TRELLIS = re.compile(r"(?:^|\.)shard_\d+\.trellis\Z")
# The exact tensor suffixes of a trellis leaf, by (trellis, su, sv, has_bias) suffix.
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


def read_metadata(path):
    limit = MAX_METADATA_BYTES
    message = f"{path.name} exceeds metadata limit of {limit} bytes"
    with path.open("rb") as raw:
        if path.suffix == ".json":
            require(os.fstat(raw.fileno()).st_size <= limit, message)
            data = raw.read(limit + 1)
            require(len(data) <= limit, message)
            return _json(data)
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
    return _json(buf)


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


def read_header(file):
    """Return descriptors in physical order without reading any tensor data.

    Check each descriptor in header order, then the contiguity of the spans in offset order."""
    size = os.fstat(file.fileno()).st_size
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
    require(compat_profile in (COMPAT_STRICT, COMPAT_PQX), "invalid compat_profile")
    for group in (must_understand, required_tokens, supported_tokens):
        require(isinstance(group, (list, tuple, set, frozenset)) and
                all(isinstance(t, str) for t in group), "invalid must_understand tokens")
    tokens = frozenset(must_understand)
    require(len(tokens) == len(must_understand), "duplicate must_understand tokens")
    require(compat_profile == COMPAT_PQX or not tokens, "strict forbids must_understand")
    unknown = (tokens | set(required_tokens)) - RESERVED_MUST_UNDERSTAND_TOKENS
    missing = set(required_tokens) - tokens
    unsupported = tokens - set(supported_tokens)
    require(not unknown, f"unknown must_understand {sorted(unknown)}")
    require(not missing, f"undeclared must_understand {sorted(missing)}")
    require(not unsupported, f"unsupported must_understand {sorted(unsupported)}")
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


@dataclass(frozen=True)
class Utq1LeafPlan:
    in_features: int
    out_features: int
    k2: int
    tile_words: int
    scale_dtype: str
    required_tokens: frozenset[str]


def validate_utq1_leaf(name, parts, rate, rotation, *, logical=None, tile_words=None):
    require(type(rate) in (int, float) and rate * 2 in UTQ1_K2, f"{name} utq1 bits_per_weight")
    tokens = rotation_tokens(name, rotation, DEFAULT_TRELLIS_ROTATION)
    require(rotation["kind"] == "none", f"{name} utq1 rotation must be none")
    expected = set(UTQ1_SUFFIXES)
    require(parts.keys() in (expected, expected | {"bias"}), f"{name} utq1 tensor suffixes")
    dtype, dims = parts["ext.trellis"]
    k2 = int(rate * 2)
    words = 8 * k2
    require(dtype == "I16" and len(dims) == 3 and all(type(v) is int and v > 0 for v in dims)
            and dims[2] == words and (tile_words is None or type(tile_words) is int and tile_words == words),
            f"{name} utq1 trellis dtype, shape or tile_words")
    k, n = TILE * dims[0], TILE * dims[1]
    require(logical is None or valid_shape(logical) and logical == [k, n], f"{name} utq1 logical_shape")
    require(parts["utq1"] == ("I32", []), f"{name} utq1 marker dtype or shape")
    scale_dtype = rotation["scale_dtype"]
    tag = "F16" if scale_dtype == "fp16" else "BF16"
    require(parts["su"] == (tag, [k]) and parts["sv"] == (tag, [n]), f"{name} utq1 scale dtype or shape")
    if "bias" in parts:
        tag, dims = parts["bias"]
        require(tag in FLOAT_DTYPES and dims == [n], f"{name} utq1 bias dtype or shape")
    return Utq1LeafPlan(k, n, k2, words, scale_dtype, frozenset(tokens | {"utq1"}))


@dataclass(frozen=True)
class ExtendedLeafPlan:
    bits_per_weight: float
    ka: int
    period16_mask: int
    tile_words: int
    trellis_suffix: str
    required_tokens: frozenset
    execution_path: str
    needs_bf16_scale_factoring: bool


def validate_period16_mask(name, mask, tokens):
    if not (type(mask) is int and 0 <= mask <= 0xFFFE):
        raise ValueError(f"{name} period16_mask")
    p = mask.bit_count()
    if mask != CANONICAL_PERIOD16_MASKS[p]:
        tokens.update(("period16_mask", "arbitrary_period16_mask"))
    return p


def validate_trellis_ext_leaf(name, bits_per_weight, ka, period16_mask, rotation,
                              trellis_suffix, tile_words, *, quant_format=QUANT_FORMAT_MUL1,
                              in_mixed_k_cohort=False, available_backends=frozenset()):
    if not (quant_format in LEGACY_TRELLIS_FORMATS and quant_format != QUANT_FORMAT_RTQ2):
        raise ValueError(f"{name} unsupported quant_format")
    if not (type(ka) is int and 1 <= ka <= 8):
        raise ValueError(f"{name} ka")
    tokens = rotation_tokens(name, rotation, DEFAULT_TRELLIS_ROTATION)
    words = TILE * ka + validate_period16_mask(name, period16_mask, tokens)
    if not (ka < 8 or period16_mask == 0):
        raise ValueError(f"{name} period16_mask")
    if not (type(tile_words) is int and tile_words == words):
        raise ValueError(f"{name} tile_words or period16_mask")
    k = bits_per_weight
    if not (type(k) in (int, float) and k == words / TILE):
        raise ValueError(f"{name} bits_per_weight")
    if quant_format == QUANT_FORMAT_RTQ1:
        tokens.add("rtq1")
    if k in EXTENDED_HALF_RATES and period16_mask == HALF_MASK:
        tokens.add("extended_half_rates")
    elif period16_mask and (k not in STRICT_HALF_RATES or period16_mask != HALF_MASK):
        tokens.add("period16_mask")
    suffix = "ext.trellis" if tokens or in_mixed_k_cohort else "trellis"
    if trellis_suffix not in (suffix, "." + suffix):
        raise ValueError(f"{name} requires .{suffix}")
    for capability in ("extended_half_rates", "period16_mask", "arbitrary_period16_mask"):
        if capability in tokens and capability not in available_backends:
            raise NotImplementedError(f"{name} needs backend capability {capability}")
    sides = rotation["sides"]
    path = "fused" if sides == "in_out" else "reconstruct_" + sides
    return ExtendedLeafPlan(k, ka, period16_mask, words, suffix, frozenset(tokens), path,
                            "bf16_scales" in tokens)


def validate_pad_tensors(ordered_keys, has_index, compat_profile, must_understand):
    pads, seen_shard, pad_after_shard = set(), False, False
    for key in ordered_keys:
        if is_pad_key(key):
            require(compat_profile == COMPAT_PQX, "pad_tensors require pqx-1.0 profile")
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
    name, tr = leaf.name, leaf.trellis_suffix
    su, sv = leaf.su_suffix, leaf.sv_suffix
    rtq1 = leaf.quant_format == QUANT_FORMAT_RTQ1
    if not (tr in ("trellis", "ext.trellis") and su in ("suh", "su") and sv in ("svh", "sv")):
        raise ValueError(f"{name} invalid trellis suffixes")
    if rtq1 and (su, sv) != ("suh", "svh"):
        raise ValueError(f"{name} rtq1 requires suh and svh")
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
        if not (d in (("F16", "BF16") if rtq1 else ("F16",)) and s in ([pads[1]], [(logical or pads)[1]])):
            raise ValueError(f"{name}.bias")
    return pads, words


def validate_native_layout(fmt, strategy, group, block, scale, has_input):
    require(fmt in NATIVE_FORMATS, f"unknown quant_format {fmt}")
    require(type(has_input) is bool and (not has_input or fmt == "nvfp4"), "input_global_scale")
    expected_scale = "weight_scale_inv" if fmt == "fp8_e4m3" and strategy == "block" else "weight_scale"
    require(scale == expected_scale, f"{fmt} {strategy} requires {expected_scale}")
    if fmt == "fp8_e4m3":
        require(strategy in ("block", "channel") and group is None, f"{fmt} scale_strategy or group_size")
    else:
        expected = ("tensor_group", 16) if fmt == "nvfp4" else ("group", 32)
        require(type(group) is int and (strategy, group) == expected, f"{fmt} scale_strategy or group_size")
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
    has_input_global_scale: bool
    is_rotated: bool
    required_tokens: frozenset


def validate_native_leaf(name, quant_format, parts, scale_strategy, group_size, block_structure, rotation):
    """Use the plugin's suffix -> (wire dtype, shape) map."""
    fmt = quant_format
    scale = "weight_scale_inv" if "weight_scale_inv" in parts else "weight_scale"
    has_input = "input_global_scale" in parts
    validate_native_layout(fmt, scale_strategy, group_size, block_structure, scale, has_input)
    packed = fmt in ("nvfp4", "mxfp4")
    weight = "weight_packed" if packed else "weight"
    if rotation != DEFAULT_NATIVE_ROTATION:
        weight = "ext." + weight
    actual = {}
    for key, (tag, shape) in parts.items():
        require(isinstance(shape, (list, tuple)) and all(type(i) is int and i > 0 for i in shape),
                f"{name}.{key} shape")
        actual[key] = (tag, tuple(shape))
    require(weight in actual and len(actual[weight][1]) == 2, f"{name}.{weight} shape")
    n, cols = actual[weight][1]
    d = cols * 2 if packed else cols
    tag = "U8" if packed else ("F8_E5M2" if fmt == "mxfp8_e5m2" else "F8_E4M3")
    expected = {weight: (tag, (n, cols))}
    if fmt == "fp8_e4m3":
        shape = (n, 1) if scale_strategy == "channel" else (-(-n // PAD_TO), -(-d // PAD_TO))
        expected[scale] = ("F32", shape)
    else:
        require(d % group_size == 0, f"{name} input width must divide into groups of {group_size}")
        expected[scale] = ("F8_E4M3" if fmt == "nvfp4" else "U8", (n, d // group_size))
        if fmt == "nvfp4":
            expected["weight_global_scale"] = ("F32", (1,))
            if has_input:
                expected["input_global_scale"] = ("F32", (1,))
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
    return NativeLeafPlan(d, n, weight, scale, has_input, "custom_rotation" in tokens, frozenset(tokens))


def validate_input_global_scale_value(value, *, name=""):
    """Fail-closed validation that a static NVFP4 input_global_scale value is finite and strictly positive."""
    prefix = f"{name} " if name else ""
    if hasattr(value, "numel"):
        require(int(value.numel()) == 1, f"{prefix}input_global_scale must have 1 element")
        val = float(value.detach().double().reshape(()).item())
    else:
        require(type(value) is not bool and isinstance(value, (int, float)),
                f"{prefix}input_global_scale must be numeric, got {value!r}")
        val = float(value)
    require(math.isfinite(val) and val > 0.0,
            f"{prefix}invalid input_global_scale={val!r}; must be finite and > 0")
    return val


def validate_leaf_activation_precision(
    name,
    activation_bits=None,
    activation_format=None,
    *,
    has_input_global_scale=False,
    input_global_scale_value=None,
):
    """Validate optional per-leaf activation_bits (4 | 8 | 16) and activation_format.

    Returns ``(resolved_bits, resolved_format, required_tokens)``.
    Fails closed on bool/non-int bit widths, unknown formats, bit/format mismatch,
    or ``nvfp4_static`` without a valid finite positive ``input_global_scale``.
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
    if activation_format == "nvfp4_static":
        require(bool(has_input_global_scale),
                f"{name} activation_format='nvfp4_static' requires input_global_scale tensor")
        if input_global_scale_value is not None:
            validate_input_global_scale_value(input_global_scale_value, name=name)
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


@dataclass(frozen=True)
class ScaleFactorResult:
    mode: str
    suh_f16: object | None
    svh_f16: object | None
    alpha_u: float | None
    alpha_v: float | None
    is_zero: bool


def factor_bf16_scales(suh, svh):
    """Factor at load time. Keep both compensation factors in binary64."""
    import torch

    sides = []
    for name, scale in (("suh", suh), ("svh", svh)):
        require(scale.dtype == torch.bfloat16 and scale.ndim == 1 and scale.numel(), f"{name} BF16 vector")
        values = scale.double()
        require(torch.isfinite(values).all(), f"{name} non-finite scale")
        nonzero = values != 0
        sides.append((values, nonzero, values[nonzero].abs()))
    if any(not mag.numel() for _, _, mag in sides):
        u, v = (torch.zeros_like(t, dtype=torch.float16) for t in (suh, svh))
        return ScaleFactorResult("factored", u, v, 1.0, 1.0, True)
    fallback = ScaleFactorResult("fp32_fallback", None, None, None, None, False)
    factors = []
    for values, nonzero, mag in sides:
        low, high = (float(t) for t in torch.aminmax(mag))
        if high / low > F16_MAX / F16_MIN_NORMAL:
            return fallback
        alpha = math.sqrt(high * low) / M_MID
        half = (values / alpha).half().contiguous()
        check = half[nonzero]
        if not (torch.isfinite(check).all() and (check.abs() >= F16_MIN_NORMAL).all()
                and torch.equal(check.signbit(), values[nonzero].signbit())):
            return fallback
        factors.append((half, alpha))
    (u, a), (v, b) = factors
    return ScaleFactorResult("factored", u, v, a, b, False)


def reconstruct_rotated_forward(x, trellis, suh, svh, *, sides, ext=None,
                                period16_mask=None, slice_width=32768):
    """Return padded FP32 rows. Use original BF16 scales for the wide-range fallback."""
    import torch

    require(sides in SIDES and type(slice_width) is int and slice_width > 0 and
            slice_width % PAD_TO == 0, "invalid sides or slice_width")
    require(trellis.ndim == 3 and trellis.dtype == torch.int16, "invalid trellis")
    rows, cols, words = trellis.shape
    d, n, k = rows * TILE, cols * TILE, words / TILE
    if period16_mask is not None and (type(period16_mask) is not int or
                                      period16_mask != (0 if k.is_integer() else HALF_MASK)):
        raise NotImplementedError("reconstruct_slice lacks period16_mask")
    if k not in STRICT_RATES:
        raise NotImplementedError(f"reconstruct_slice lacks extended_half_rates for K={k}")
    require(d and n and d % PAD_TO == n % PAD_TO == 0 and x.ndim == 2 and x.size(1) == d,
            "invalid padded dimensions")
    # The kernel indexes packed words and output int4 vectors with signed 32-bit offsets.
    require(rows <= 65535 and trellis.numel() <= 2**31 and d * min(n, slice_width) // 8 <= 2**31
            and max(x.size(0), n) < 2**31, "reconstruct_slice exceeds native index limits")
    require(suh.shape == (d,) and svh.shape == (n,) and suh.dtype == svh.dtype
            and suh.dtype in (torch.half, torch.bfloat16), "invalid suh or svh")
    wide = suh.dtype == torch.bfloat16
    require(x.dtype == torch.half or (wide and x.dtype in (torch.bfloat16, torch.float)), "invalid x dtype")
    for t in (x, trellis, suh, svh):
        require(t.device == x.device and t.is_contiguous() and not t.is_neg() and t.data_ptr() % 16 == 0,
                "reconstruction requires aligned contiguous tensors on one device")
    if ext is None:
        require(x.is_cuda, "reconstruction requires CUDA")
        ext = get_ext()
    if not hasattr(ext, "reconstruct_slice"):
        raise NotImplementedError("reconstruct_slice is not exposed by the active native extension")

    def had(t, pre=None, post=None):
        result = torch.empty_like(t)
        ext.had_r_128(t, result, pre, post, 1.0)
        return result

    output = x.new_empty((x.size(0), n), dtype=torch.float32)
    if not x.size(0):
        return output
    if wide:
        x = x.float() * suh.float()
    if sides in ("in_out", "in_only"):
        x = had(x, None if wide else suh)
    elif not wide:
        x = x * suh
    for start in range(0, n, slice_width):
        width = min(slice_width, n - start)
        w = x.new_empty((d, width), dtype=torch.float16)
        ext.reconstruct_slice(w, trellis, k, False, True, start)
        if wide:
            y = x @ w.float()
        else:
            y = output.new_empty((x.size(0), width))
            ext.hgemm_recon(x, w, y)
        v = svh[start:start + width]
        if sides in ("in_out", "out_only"):
            y = had(y, post=None if wide else v)
        if wide or sides in ("in_only", "none"):
            y = y * v.float()
        output[:, start:start + width] = y
        del w
    return output
