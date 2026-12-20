"""Map logical tensor-parallel slices to byte ranges in a safetensors shard."""

import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .spec_ext import (
    ATGQ1_SUFFIXES, DEFAULT_NATIVE_ROTATION, DEFAULT_TRELLIS_ROTATION, LEAF_TRELLIS_FORMATS,
    MAX_SAFETENSORS_HEADER_BYTES, NATIVE_FORMATS, PAD_TO, QUANT_FORMAT_ATGQ1, QUANT_FORMAT_RTQ2, TILE,
    WIRE_WIDTH, _read_header, _tensor_bounds, require, rotation_tokens, split_tensor_key,
    validate_atgq1_leaf, validate_native_leaf, validate_trellis_layout,
)


@dataclass(frozen=True)
class ByteSpan:
    tensor_key: str
    offset_bytes: int
    length_bytes: int


def read_safetensors_header(path) -> tuple[dict, int]:
    with open(path, "rb") as file:
        return _read_header(file, os.fstat(file.fileno()).st_size)


def pad_128(n):
    return (n + PAD_TO - 1) // PAD_TO * PAD_TO


def validate_shard_groups(groups, num_leaves, num_partitions):
    require(isinstance(groups, Sequence) and len(groups) == num_leaves > 0 and
            all(isinstance(g, Sequence) and g and all(type(j) is int for j in g) for g in groups),
            "expected one nonempty integer shard group per leaf")
    groups = tuple(map(tuple, groups))
    require(tuple(j for g in groups for j in g) == tuple(range(num_partitions)),
            "shard_groups must cover all partitions in order")
    return groups


def infer_shard_groups(full_widths, leaf_specs):
    require(full_widths and leaf_specs and all(type(n) is int and n > 0 for n in full_widths),
            "invalid shard widths or leaves")
    # Each reachable end has a unique predecessor, or None for multiple paths.
    paths = [{0: 0}]
    for leaf in leaf_specs:
        ends = {}
        for start, previous in paths[-1].items():
            total = 0
            for end in range(start + 1, len(full_widths) + 1):
                total += full_widths[end - 1]
                if (total == leaf.logical_shape[1] if leaf.logical_shape else pad_128(total) == leaf.out_pad):
                    ends[end] = start if previous is not None and end not in ends else None
        paths.append(ends)
    end = len(full_widths)
    require(end in paths[-1], "no shard_groups match the checkpoint widths")
    require(paths[-1][end] is not None, "ambiguous widths, specify shard_groups")
    groups = []
    for ends in reversed(paths[1:]):
        start = ends[end]
        groups.append(tuple(range(start, end)))
        end = start
    return tuple(reversed(groups))


def require_tp(rank, size):
    require(type(size) is int and size >= 1 and type(rank) is int and 0 <= rank < size,
            f"invalid tp_rank={rank} tp_size={size}")


def partition_count(mode, size, replicas):
    require(mode in ("column", "kv", "replicated", "row"), f"invalid partition mode {mode}")
    if mode == "kv":
        require(type(replicas) is int and replicas >= 1 and size % replicas == 0, "invalid KV replicas")
        return size // replicas
    return 1 if mode == "replicated" else size


def partition_segments(full_widths, modes, tp_rank, tp_size, *,
                       num_kv_head_replicas=1) -> tuple[tuple[int, int], ...]:
    """Return (offset, width) in checkpoint order, before any padding."""
    require_tp(tp_rank, tp_size)
    replicas = num_kv_head_replicas
    require(type(replicas) is int, "invalid KV replicas")
    require(isinstance(full_widths, Sequence) and isinstance(modes, Sequence)
            and len(full_widths) == len(modes) >= 1, "invalid segment count")
    base, result = 0, []
    for full, mode in zip(full_widths, modes):
        count = partition_count(mode, tp_size, replicas)
        require(type(full) is int and full > 0 and full % count == 0,
                f"invalid {mode} width {full} for {count} partitions")
        width = full // count
        rank = tp_rank // (tp_size // count)
        result.append((base + rank * width, width))
        base += full
    return tuple(result)


def coalesce_segments(segments) -> tuple[tuple[int, int], ...]:
    """Merge adjacent ranges. Reject overlaps and changes in physical order."""
    require(isinstance(segments, Iterable), "invalid segments")
    result = []
    end = 0
    for pair in segments:
        require(isinstance(pair, Sequence) and len(pair) == 2, "expected (offset, width)")
        off, width = pair
        require(type(off) is int and off >= end and type(width) is int and width > 0,
                f"invalid or overlapping segment offset={off} width={width}")
        if result and off == end:
            start, prev = result[-1]
            result[-1] = start, prev + width
        else:
            result.append((off, width))
        end = off + width
    require(result, "empty segments")
    return tuple(result)


def _select(axis, dim, offset, width, rank, size, segments):
    explicit = offset is not None or width is not None
    parallel = rank is not None or size is not None
    if axis == "replicated":
        require(not explicit and segments is None, "replicated forbids offset, width and segments")
        if parallel:
            require_tp(rank, size)
        return ()
    require(explicit + parallel + (segments is not None) == 1,
            "select exactly one of (offset, width), (tp_rank, tp_size) or segments")
    if parallel:
        segments = partition_segments((dim,), ("row" if axis == "row" else "column",), rank, size)
    elif explicit:
        segments = ((offset, width),)
    require(isinstance(segments, Sequence), "expected a sequence of segments")
    slices = coalesce_segments(segments)
    require(sum(slices[-1]) <= dim, f"segment exceeds dim={dim}")
    return () if slices == ((0, dim),) else slices


def atgq1_ranges(segments):
    require(all(first % TILE == 0 and width % TILE == 0 for first, width in segments),
            f"atgq1_unaligned_shard: {segments} needs align={TILE}")
    return tuple((first, first + width) for first, width in coalesce_segments(segments))


def _atgq1(leaf, parts, row):
    logical = None if leaf.logical_shape is None else list(leaf.logical_shape)
    plan = validate_atgq1_leaf(leaf.name, parts, leaf.bits_per_weight, leaf.rotation, logical=logical)
    require(leaf.plan is None or leaf.plan == plan, f"{leaf.name} atgq1 plan mismatch")
    return (plan.in_features if row else plan.out_features), TILE, {
        "ext.trellis": (0 if row else 1, TILE), "su" if row else "sv": (0, 1),
    }


def _trellis(leaf, parts, row, rotation):
    rotation_tokens(leaf.name, rotation, DEFAULT_TRELLIS_ROTATION)
    logical = leaf.logical_shape
    pads, words = validate_trellis_layout(leaf, parts, None if logical is None else list(logical))
    require(all(not n or n == p for n, p in zip((leaf.in_pad, leaf.out_pad), pads)),
            f"{leaf.name} trellis shape does not match padding")
    k = leaf.bits_per_weight
    require(k is None or (type(k) in (float, int) and words == TILE * k), f"{leaf.name} tile_words")
    axis = 0 if row else 1
    scale = leaf.su_suffix if row else leaf.sv_suffix
    layout = {leaf.trellis_suffix: (axis, TILE), scale: (0, 1 if scale.endswith("h") else TILE)}
    return (logical or pads)[axis], TILE, layout


def _native(leaf, parts, row, rotation):
    fmt = leaf.quant_format
    block = "weight_scale_inv" in parts
    if fmt == "fp8_e4m3":
        strategy, group = ("block" if block else "channel"), None
    else:
        strategy, group = ("tensor_group", 16) if fmt == "nvfp4" else ("group", 32)
    plan = validate_native_leaf(leaf.name, fmt, parts, strategy, group,
                                (PAD_TO, PAD_TO) if block else None, rotation)
    for attr in ("weight_name", "weight_scale_name", "in_features", "out_features", "has_input_global_scale"):
        value = getattr(plan, attr)
        require(getattr(leaf.plan, attr, value) == value, f"{leaf.name} {attr} mismatch")
    require(bool(leaf.has_bias) == ("bias" in parts), f"{leaf.name} bias mismatch")
    pack = 2 if fmt in ("mxfp4", "nvfp4") else 1
    axis = 1 if row else 0
    layout = {plan.weight_name: (axis, pack if row else 1), "suh" if row else "svh": (0, 1)}
    unit = PAD_TO if block else (group if row else 1)
    if unit:
        layout[plan.weight_scale_name] = axis, unit
    return (plan.in_features if row else plan.out_features), unit or 1, layout


def _ranges(shape, itemsize, axis, unit, segments):
    stride = math.prod(shape[axis + 1:]) * itemsize
    for r in range(math.prod(shape[:axis])):
        base = r * shape[axis]
        for off, width in segments:
            yield (base + off // unit) * stride, width // unit * stride


def plan_leaf_spans(leaf, header, header_len, *, axis="replicated", offset=None, width=None,
                    tp_rank=None, tp_size=None, segments=None) -> tuple[ByteSpan, ...]:
    """Plan absolute reads. A full logical slice includes the physical tail padding."""
    require(isinstance(header, dict) and type(header_len) is int and
            0 < header_len <= MAX_SAFETENSORS_HEADER_BYTES, "invalid header or header length")
    require(axis in ("row", "col", "replicated"), f"invalid axis {axis}")
    prefix, fmt = leaf.raw_name or leaf.name, leaf.quant_format
    native, atgq1 = fmt in NATIVE_FORMATS, fmt == QUANT_FORMAT_ATGQ1
    require(not leaf.is_ring_embedding, f"{prefix} unsupported ring embedding")
    require(native or (isinstance(fmt, str) and fmt in LEAF_TRELLIS_FORMATS and fmt != QUANT_FORMAT_RTQ2),
            f"{prefix} unsupported quant_format {fmt}")
    keys = leaf.stored_tensors
    if not keys:
        if native:
            keys = [key for key in header if key.startswith(prefix + ".") and split_tensor_key(key)[0] == prefix]
        else:
            suffixes = list(ATGQ1_SUFFIXES) if atgq1 else [leaf.trellis_suffix, leaf.su_suffix, leaf.sv_suffix, "mul1"]
            if leaf.has_bias:
                suffixes.append("bias")
            keys = [prefix + "." + suffix for suffix in suffixes]
    parts, bounds = {}, []
    for key in keys:
        name, suffix = split_tensor_key(key)
        require(name == prefix, f"{key} does not belong to {prefix}")
        desc = header.get(key)
        start, end = _tensor_bounds(key, desc)
        parts[suffix] = desc["dtype"], desc["shape"]
        bounds.append((start, end, key, suffix))

    row = axis == "row"
    require(isinstance(leaf.rotation, dict), f"{prefix} invalid rotation")
    plain = native and leaf.rotation.get("kind", "none") == "none"
    rotation = (DEFAULT_NATIVE_ROTATION if plain else DEFAULT_TRELLIS_ROTATION) | leaf.rotation
    if atgq1:
        dim, align, layout = _atgq1(leaf, parts, row)
    else:
        dim, align, layout = _native(leaf, parts, row, rotation) if native else _trellis(leaf, parts, row, rotation)
    if not row:
        layout["bias"] = (0, 1)
    if rotation["kind"] != "none" and rotation["sides"] in ("in_out", "in_only" if row else "out_only"):
        align = max(align, rotation["block_size"])
    if atgq1 and segments is not None:
        coalesce_segments(segments)
        atgq1_ranges(segments)
    slices = _select(axis, dim, offset, width, tp_rank, tp_size, segments)
    padded_slices = []
    for off, length in slices:
        tail = not (native or atgq1) and off + length == dim
        require(off % align == 0 and (length % align == 0 or tail),
                f"{prefix} needs align={align} axis={axis} offset={off} width={length} dim={dim}")
        padded_slices.append((off, pad_128(dim) - off if tail else length))
    padded_slices = tuple(padded_slices)

    spans, cursor = [], 0
    for start, end, key, suffix in sorted(bounds):
        require(cursor <= start < end, f"{key} invalid or overlapping offsets")
        cursor = end
        base = 8 + header_len + start
        if slices and suffix in layout:
            dtype, shape = parts[suffix]
            active = slices if suffix == "bias" and shape[0] == dim else padded_slices
            ranges = _ranges(shape, WIRE_WIDTH[dtype], *layout[suffix], active)
            spans.extend(ByteSpan(key, base + off, n) for off, n in coalesce_segments(ranges))
        else:
            spans.append(ByteSpan(key, base, end - start))
    return tuple(spans)


def assemble_span_bytes(source, spans) -> dict[str, bytes]:
    """Concatenate each tensor's bytes in caller order, without closing borrowed streams."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb", buffering=0) as file:
            return assemble_span_bytes(file, spans)
    try:
        fd = source.fileno() if hasattr(os, "pread") else None
    except (AttributeError, OSError):
        fd = None
    buffers = {}
    for span in spans:
        off, left = span.offset_bytes, span.length_bytes
        require(type(off) is int and off >= 0 and type(left) is int and left >= 0, "invalid byte span")
        buf = buffers.setdefault(span.tensor_key, bytearray())
        if fd is None:
            source.seek(off)
        while left:
            block = source.read(left) if fd is None else os.pread(fd, left, off)
            if not block:
                raise EOFError(f"short read for {span.tensor_key} at {off}")
            buf.extend(block)
            off += len(block)
            left -= len(block)
    return {key: bytes(buf) for key, buf in buffers.items()}
