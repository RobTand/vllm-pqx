"""Check local PQX metadata and physical safetensors before name mapping."""

import hashlib
import json
import math
import os
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from . import ring
from .delegate import DelegateKey
from .spec_ext import (
    ALLOWED_HEADER_ALIGNS, ALLOWED_TENSOR_ALIGNS, UTQ1_CODEBOOK, UTQ1_MARKER, UTQ1_WEIGHT, CODEBOOK, CODEBOOKS, COMPAT_PQX,
    COMPAT_QUANT_METHOD, COMPAT_STRICT, DEFAULT_NATIVE_ROTATION, DEFAULT_TRELLIS_ROTATION,
    FLOAT_DTYPES, FORMAT_VERSION, HALF_MASK, LEAF_TRELLIS_FORMATS, MUL1_MULTIPLIER,
    NATIVE_FORMATS, PAD_TO, QUANT_FORMAT_UTQ1, QUANT_FORMAT_EXL3, QUANT_FORMAT_MUL1, QUANT_FORMAT_RTQ1,
    QUANT_FORMAT_RTQ2, QUANT_METHOD, QUANT_METHODS, RESERVED_MUST_UNDERSTAND_TOKENS,
    SIDECAR_NGRAM, STRICT_DTYPES, TILE, TORCH_TO_WIRE_DTYPE, WIRE_WIDTH, extract_leaf_suffix, is_pad_key,
    native_rotation_tokens, read_header, read_metadata, require, rotation_tokens, split_tensor_key,
    valid_shape, validate_utq1_leaf, validate_extended_tokens, validate_leaf_activation_precision,
    validate_native_leaf, validate_pad_tensors,
    validate_period16_mask, validate_trellis_ext_leaf, validate_trellis_layout,
)

SUPPORTED_TOKENS = frozenset({"pad_tensors", "per_expert_mixed_k", "native_fp8_fp4",
                              "custom_rotation", "bf16_scales", "rtq1", "extended_half_rates", "utq1",
                              "split_gate_up_k", "per_leaf_activation_precision"})
SIDECAR_ONLY_KEYS = frozenset({"tensor_storage", "leaf_defaults", "leaf_overrides"})
_UTQ1_SUMMARY_KEYS = frozenset({
    "quant_method", "format_version", "compat_profile", "bits", "codebook", "must_understand", "version",
    "head_bits", "out_scales", "mtp_bits", "rotation_defaults", "shard_alignment", "compute_hint",
    "ngram_sidecars", "excluded_components",
}) | SIDECAR_ONLY_KEYS
SIDECAR_CONFIG_NAMES = ("quantization_config.json", "quantization_config.json.zst", "quantization_config.json.gz")
_EXPERT_LEAF = re.compile(r"((?:.*\.)?experts)\.([0-9]+)\.(.*)")
_MARKERS = {".mul1": struct.pack("<I", MUL1_MULTIPLIER), ".utq1": struct.pack("<I", UTQ1_MARKER)}
_MARKER_DESC = {"dtype": "I32", "shape": [], "n_bytes": 4}
_MARKER_PREAD_WORKERS = 16
_MARKER_PREAD_MIN_MARKERS = 256
_SHARD_READ_WORKERS = 8
# docs/pqx_config.schema.json repeats both patterns. A sidecar path is a relative POSIX path of a .safetensors
# file with no empty, "." or ".." segment, backslash or ASCII control character. A component is a dotted name
# with no empty segment, whitespace, ASCII control character or glob character.
SIDECAR_PATH_PATTERN = (
    r"^(?!(?:[^/\\\x00-\x1f\x7f]+/)*\.{1,2}/)(?:[^/\\\x00-\x1f\x7f]+/)*[^/\\\x00-\x1f\x7f]*\.safetensors$(?!\n)"
)
COMPONENT_PATTERN = r"^[^\s\x00-\x1f\x7f.*?\[\]]+(?:\.[^\s\x00-\x1f\x7f.*?\[\]]+)*$(?!\n)"

_RESERVED_SUFFIXES = frozenset({
    "weight", "bias", "trellis", "suh", "svh", "su", "sv", "mul1", "signs", "weight_packed",
    "weight_scale", "weight_scale_inv", "input_scale", "input_global_scale", "weight_global_scale",
    "head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers", QUANT_FORMAT_UTQ1, UTQ1_WEIGHT,
})


class AuxiliaryTensorSpec:
    dtypes: tuple[str, ...] | str
    shape: tuple[int, ...]

    def __post_init__(self):
        tags = (self.dtypes,) if isinstance(self.dtypes, str) else self.dtypes
        require(isinstance(tags, tuple) and tags and all(isinstance(t, str) for t in tags), "auxiliary dtypes")
        tags = tuple(TORCH_TO_WIRE_DTYPE.get(t, t) for t in tags)
        require(all(t in WIRE_WIDTH for t in tags), "unknown auxiliary dtype")
        require(isinstance(self.shape, tuple) and self.shape and all(type(n) is int and n > 0 for n in self.shape),
                "invalid auxiliary shape")
        object.__setattr__(self, "dtypes", tags)


dataclass(AuxiliaryTensorSpec, frozen=True)


class AuxiliaryGroupSpec:
    owner: str
    tensors: Mapping[str, AuxiliaryTensorSpec]

    def __post_init__(self):
        require(isinstance(self.owner, str) and self.owner.strip(), "empty auxiliary owner")
        require(isinstance(self.tensors, Mapping) and self.tensors, "empty auxiliary group")
        for key, tensor in self.tensors.items():
            require(isinstance(key, str) and key.strip() and "." not in key and key not in _RESERVED_SUFFIXES
                    and isinstance(tensor, AuxiliaryTensorSpec), f"{self.owner} invalid auxiliary tensor {key}")
        object.__setattr__(self, "tensors", MappingProxyType(dict(self.tensors)))

    def validate(self, leaf, parts):
        require(leaf.quant_format in (None, "fp16", "bf16") and parts.keys() == self.tensors.keys(),
                f"{self.owner} invalid auxiliary format or tensors")
        for key, (dtype, shape) in parts.items():
            expected = self.tensors[key]
            require(dtype in expected.dtypes and tuple(shape) == expected.shape, f"{self.owner}.{key} dtype or shape")


dataclass(AuxiliaryGroupSpec, frozen=True)
_AUXILIARY_GROUPS = {}


def register_auxiliary_group(spec, *, registry=None):
    groups = _AUXILIARY_GROUPS if registry is None else registry
    require(isinstance(spec, AuxiliaryGroupSpec), "expected AuxiliaryGroupSpec")
    require(spec.owner not in groups, f"duplicate auxiliary owner {spec.owner}")
    groups[spec.owner] = spec


@dataclass
class LeafSpec:
    name: str
    quant_format: str | None = None
    bits_per_weight: float | None = None
    in_pad: int = 0
    out_pad: int = 0
    logical_shape: tuple | None = None
    trellis_suffix: str = "trellis"
    su_suffix: str = "suh"
    sv_suffix: str = "svh"
    has_bias: bool = False
    rotation: dict = field(default_factory=DEFAULT_TRELLIS_ROTATION.copy)
    compute_hint: dict = field(default_factory=dict)
    stored_tensors: dict = field(default_factory=dict)
    is_ring_embedding: bool = False
    has_mul1: bool = False
    raw_name: str = ""
    is_ple_sidecar: bool = False
    plan: object | None = None
    delegate_key: object | None = None
    needs_ext_trellis_deferred: bool = False
    activation_bits: int = 16
    activation_format: str | None = None
    activation_precision_explicit: bool = False


@dataclass
class CheckpointSpec:
    compat_profile: str
    format_version: str | None
    is_superset: bool
    must_understand: frozenset
    bits: float | None
    leaves: dict[str, LeafSpec]
    pad_tensors: frozenset
    physical_non_pad_keys: frozenset
    has_ngram_sidecar: bool
    raw_qcfg: dict
    tie_word_embeddings: bool = False
    sidecar_spec: object | None = None
    sidecar_specs: tuple = ()
    sidecar_files: dict[str, str] = field(default_factory=dict)
    excluded_components: tuple[str, ...] = ()
    sidecar_sha256: str = ""

    def __post_init__(self):
        """sidecar_specs holds every n-gram table in declared order. sidecar_spec is the only table, or None with
        two or more, so that a reader of one table cannot miss the others."""
        specs = tuple(self.sidecar_specs) or ((self.sidecar_spec,) if self.sidecar_spec is not None else ())
        require(self.sidecar_spec is None or specs == (self.sidecar_spec,), "sidecar_spec is not the only sidecar")
        self.sidecar_specs, self.sidecar_spec = specs, specs[0] if len(specs) == 1 else None

    def apply_rename_mapper(self, mapper):
        mapped = {}
        for name, leaf in self.leaves.items():
            suffixes = [extract_leaf_suffix(leaf.raw_name, key) for key in leaf.stored_tensors] or ["weight"]
            renamed = mapper.apply_dict({f"{name}.{s}": s for s in suffixes})
            require(len(renamed) == len(suffixes), f"{name} mapper dropped or merged keys")
            parents = set()
            for key, suffix in renamed.items():
                require(key.endswith("." + suffix) and len(key) > len(suffix) + 1,
                        f"{name} mapper changed suffix {suffix}")
                parents.add(key.removesuffix("." + suffix))
            require(len(parents) == 1, f"{name} mapper split leaf")
            parent, = parents
            require(parent not in mapped, f"mapper merged leaves at {parent}")
            mapped[parent] = leaf
        for name, leaf in mapped.items():
            leaf.name = name
        self.leaves = mapped


def in_component(name, component):
    return name == component or name.startswith(component + ".")


def component_names(values):
    """Return a collection of dotted component names as a tuple. Refuse a duplicate, and a name below another."""
    require(not isinstance(values, str), "expected a collection of component names")
    names = tuple(values)
    require(names and all(isinstance(n, str) and re.fullmatch(COMPONENT_PATTERN, n) for n in names)
            and len(set(names)) == len(names) and not any(a != b and in_component(b, a) for a in names for b in names),
            f"invalid or nested component names {names!r}")
    return names


def _object(value, field):
    require(isinstance(value, dict), f"invalid {field}")
    return value


def validate_raw_quant_config(cfg_qcfg, *, supported_tokens=SUPPORTED_TOKENS):
    q = _object(cfg_qcfg, "quantization_config").copy()
    method = q.get("quant_method")
    require(isinstance(method, str) and method in QUANT_METHODS, "invalid quant_method")
    legacy = method == COMPAT_QUANT_METHOD and "compat_profile" not in q and "format_version" not in q
    require(legacy or q.get("format_version") == FORMAT_VERSION, "invalid format_version")
    profile = q.get("compat_profile", COMPAT_STRICT)
    strict = profile == COMPAT_STRICT
    require(profile in (COMPAT_STRICT, COMPAT_PQX), "invalid compat_profile")
    require(strict or method == QUANT_METHOD, "pqx-1.0 requires quant_method pqx")
    if "leaf_defaults" in q or "leaf_overrides" in q:
        require(not strict, "leaf_defaults and leaf_overrides require pqx-1.0")
        require("leaf_defaults" in q and "tensor_storage" not in q,
                "leaf_overrides require leaf_defaults, which excludes tensor_storage")
    if "avg_bits" in q:
        require(legacy, "avg_bits forbidden with format_version")
        avg = q.pop("avg_bits")
        require(type(avg) in (int, float) and q.setdefault("bits", avg) == avg, "avg_bits mismatch")
    if "bits" in q:
        bits = q["bits"]
        require(type(bits) in (int, float) and 0 < bits < math.inf, "invalid bits")
    codebook = q.get("codebook", CODEBOOK)
    require(isinstance(codebook, str) and codebook in CODEBOOKS, "invalid codebook")
    require(not strict or codebook == CODEBOOK, "strict requires mul1 codebook")
    tokens = q.get("must_understand", [])
    require(isinstance(tokens, list), "invalid must_understand")
    required = {"rtq2"} if codebook == QUANT_FORMAT_RTQ2 else (
        {"utq1", "custom_rotation"} if codebook == UTQ1_CODEBOOK else set())
    require("split_gate_up_k" not in tokens or "utq1" in tokens, "unsupported split_gate_up_k without utq1")
    if "utq1" in tokens:
        require(q.keys() <= _UTQ1_SUMMARY_KEYS, f"invalid UTQ1 metadata fields {q.keys() - _UTQ1_SUMMARY_KEYS}")
    if "leaf_defaults" in q:
        leaf_defaults = _object(q["leaf_defaults"], "leaf_defaults")
        require(not {"stored_tensors", "logical_shape"}.intersection(leaf_defaults),
                "leaf_defaults forbids stored_tensors and logical_shape")
        if "period16_mask" in leaf_defaults:
            validate_period16_mask("leaf_defaults", leaf_defaults["period16_mask"], required)
    defaults = _object(q.get("rotation_defaults", {}), "rotation_defaults")
    require(defaults.keys() <= {"trellis", "exl3", "native"}, "unknown rotation_defaults group")
    if "exl3" in defaults and "trellis" in defaults:
        require(defaults["exl3"] == defaults["trellis"], "conflicting rotation_defaults")
    for group, rotation in defaults.items():
        base = DEFAULT_NATIVE_ROTATION if group == "native" else DEFAULT_TRELLIS_ROTATION
        effective = base | _object(rotation, "rotation_defaults")
        if group == "native":
            native_rotation_tokens(group, effective, PAD_TO, PAD_TO)
        else:
            rotation_tokens(group, effective, base)
        require(not strict or effective == base, "strict rotation_defaults")
    _object(q.get("compute_hint", {}), "compute_hint")
    align = _object(q.get("shard_alignment", {}), "shard_alignment")
    pad = align.get("pad_tensors", False)
    require(type(pad) is bool and not (strict and pad), "invalid pad_tensors")
    if pad:
        required.add("pad_tensors")
    for key, allowed in (("header_align_bytes", ALLOWED_HEADER_ALIGNS),
                         ("tensor_align_bytes", ALLOWED_TENSOR_ALIGNS)):
        if key in align:
            require(type(align[key]) is int and align[key] in allowed and
                    (key != "tensor_align_bytes" or pad), f"invalid {key}")
    require(align.get("tensor_ordering", "unspecified") in ("tiered_desc", "padded_aligned", "unspecified"),
            "invalid tensor_ordering")
    require(not strict or not {"ngram_sidecars", "excluded_components"} & q.keys(),
            "ngram_sidecars and excluded_components require pqx-1.0")
    if "ngram_sidecars" in q:
        paths = q["ngram_sidecars"]
        require(isinstance(paths, list) and paths and all(isinstance(p, str) and re.fullmatch(SIDECAR_PATH_PATTERN, p)
                                                          for p in paths) and len(set(paths)) == len(paths),
                "invalid ngram_sidecars")
    if "excluded_components" in q:
        require(isinstance(q["excluded_components"], list), "invalid excluded_components")
        component_names(q["excluded_components"])
    validate_extended_tokens(tokens, required, supported_tokens, profile)
    return q


def check_parity(a, b):
    def summary(q):
        return json.dumps({k: v for k, v in q.items() if k not in SIDECAR_ONLY_KEYS}, sort_keys=True)
    require(summary(a) == summary(b), "quantization_config mismatch")


def _config(root, cfg, supported_tokens):
    paths = [root / name for name in SIDECAR_CONFIG_NAMES]
    found = [p for p in paths if p.exists() or p.is_symlink()]
    require(len(found) <= 1, f"ambiguous quantization_config sidecar files: {', '.join(p.name for p in found)}")
    summary = cfg.get("quantization_config")
    if summary is not None:
        extra = SIDECAR_ONLY_KEYS.intersection(_object(summary, "quantization_config"))
        require(not extra, f"config.json summary forbids {sorted(extra)}")
        summary = validate_raw_quant_config(summary, supported_tokens=supported_tokens)
    q = summary
    sidecar_sha256 = ""
    if found:
        path, = found
        require(path.is_file(), f"invalid sidecar {path.name}")
        if path.suffix != ".json":
            require(summary and summary.get("compat_profile") == COMPAT_PQX,
                    "compressed sidecars require pqx-1.0")
        sidecar_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        q = validate_raw_quant_config(read_metadata(path), supported_tokens=supported_tokens)
        if summary is not None:
            check_parity(summary, q)
    require(q is not None, "missing quantization_config")
    if not sidecar_sha256:
        sidecar_sha256 = hashlib.sha256(
            json.dumps(q, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    if "format_version" in q:
        require(summary is not None and found and ("tensor_storage" in q or "leaf_defaults" in q),
                "PQX requires config.json and a sidecar with tensor_storage or leaf_defaults")
    return q, sidecar_sha256


def _blocks(file, offset, length):
    file.seek(offset)
    while length:
        block = file.read(min(length, 65536))
        require(block, "truncated tensor")
        yield block
        length -= len(block)


def _pread_exact(fd, length, offset):
    data = os.pread(fd, length, offset)
    if not data or len(data) == length:
        return data
    buf = bytearray(data)
    while len(buf) < length and (chunk := os.pread(fd, length - len(buf), offset + len(buf))):
        buf.extend(chunk)
    return bytes(buf)


def _read_at(file, length, offset):
    file.seek(offset)
    data = b""
    while len(data) < length and (chunk := file.read(length - len(data))):
        data += chunk
    return data


def _check_markers(file, markers, parallel=True):
    if not markers:
        return
    if not hasattr(os, "pread"):
        for offset, key, expected in markers:
            if _read_at(file, 4, offset) != expected:
                raise ValueError(f"{key} invalid marker")
        return
    fd = file.fileno()
    count = len(markers)
    if count < _MARKER_PREAD_MIN_MARKERS or not parallel:
        for offset, key, expected in markers:
            if _pread_exact(fd, 4, offset) != expected:
                raise ValueError(f"{key} invalid marker")
        return

    from concurrent.futures import ThreadPoolExecutor

    def _scan(start, stop):
        for i in range(start, stop):
            offset, key, expected = markers[i]
            if _pread_exact(fd, 4, offset) != expected:
                return i, key
        return None

    workers = min(_MARKER_PREAD_WORKERS, (count + _MARKER_PREAD_MIN_MARKERS - 1) // _MARKER_PREAD_MIN_MARKERS)
    step = (count + workers - 1) // workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scans = [pool.submit(_scan, i, min(i + step, count)) for i in range(0, count, step)]
        first = min(filter(None, (scan.result() for scan in scans)), default=None)
    if first:
        raise ValueError(f"{first[1]} invalid marker")


def _read_shard(path, *, parallel_markers=True):
    require(path.is_file(), f"missing shard {path.name}")
    with path.open("rb", buffering=0) as file:
        _, tensors, header_end = read_header(file)
        cursor = header_end
        pads, markers = [], []
        for key, tensor in tensors.items():
            if is_pad_key(key):
                if not (tensor["dtype"] == "U8" and len(tensor["shape"]) == 1):
                    raise ValueError(f"invalid pad {key}")
                pads.append((cursor, key, tensor["n_bytes"]))
            if key.endswith((".mul1", ".utq1")):
                if tensor != _MARKER_DESC:
                    raise ValueError(f"{key} invalid marker descriptor")
                markers.append((cursor, key, _MARKERS[key[key.rfind("."):]]))
            cursor += tensor["n_bytes"]
        for offset, key, n_bytes in pads:
            for block in _blocks(file, offset, n_bytes):
                require(not block.strip(b"\0"), f"{key} nonzero pad")
        _check_markers(file, markers, parallel_markers)
    return tensors, header_end


def _read_named_shard(root, filename, parallel_markers=True):
    require(Path(filename).name == filename and filename.endswith(".safetensors"), "invalid shard name")
    return _read_shard(root / filename, parallel_markers=parallel_markers)


def _sidecar_paths(root, q, indexed):
    """Return the relative path of each n-gram sidecar: ngram_sidecars when declared, else the default table when
    it exists."""
    declared = q.get("ngram_sidecars")
    if declared is None:
        # Legacy root filename allows symlinks (e.g. snapshot/derived views); declared paths enforce containment below.
        default = root / SIDECAR_NGRAM
        require(indexed or not default.exists(), "ngram sidecar requires index")
        return [SIDECAR_NGRAM] if default.is_file() else []
    require(indexed, "ngram_sidecars require index")
    base = root.resolve()
    for rel in declared:
        path = root / rel
        require(path.is_file() and path.resolve().is_relative_to(base), f"missing or outside sidecar {rel}")
    return declared


def _physical(root, q):
    index = root / "model.safetensors.index.json"
    indexed = index.is_file()
    sidecars = _sidecar_paths(root, q, indexed)
    profile = q.get("compat_profile", COMPAT_STRICT)
    align = q.get("shard_alignment", {})
    if indexed:
        obj = read_metadata(index)
        weights = obj.get("weight_map")
        require(isinstance(weights, dict) and weights, "invalid weight_map")
        require(all(isinstance(s, str) for s in weights.values()), "invalid shard names")
        files = set(weights.values())
        require(files.isdisjoint((SIDECAR_NGRAM, *sidecars)), "sidecar in weight_map")
        metadata = _object(obj.get("metadata"), "index metadata")
        if "shard_sha256" in metadata:
            hashes = _object(metadata["shard_sha256"], "shard_sha256")
            require(hashes.keys() == files, "shard_sha256 must cover exactly the indexed shards")
            for name, digest in hashes.items():
                require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
                        f"invalid shard_sha256 for {name}")
    else:
        require(not align.get("pad_tensors"), "pad_tensors require index")
        files = {"model.safetensors"}
    folders = {"": set()}
    for rel in sidecars:
        folder, _, name = rel.rpartition("/")
        folders.setdefault(folder, set()).add(name)
    top = {p.name for p in root.glob("*.safetensors")}
    require(top == files | folders.pop(""), "missing or stray safetensors shard")
    for folder, names in folders.items():
        require({p.name for p in (root / folder).glob("*.safetensors")} == names, f"stray safetensors in {folder}")
    tensors, pads, locations = {}, set(), {}
    names = sorted(files)
    # Several shards are read on threads, each with serial marker reads. Results are taken in name
    # order and each shard's checks run before the next result is taken, so the first error is the one
    # a serial read raises.
    pool = None
    if len(names) > 1:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(max_workers=min(_SHARD_READ_WORKERS, len(names)))
    try:
        reads = (pool.map(lambda name: _read_named_shard(root, name, False), names) if pool
                 else map(lambda name: _read_named_shard(root, name), names))
        for filename, (new, cursor) in zip(names, reads):
            path = root / filename
            require(cursor % align.get("header_align_bytes", 1) == 0, f"{filename} header_align_bytes")
            require(not tensors.keys() & new.keys(), f"duplicate shard key in {filename}")
            if indexed and any(weights.get(k) != filename for k in new):
                raise ValueError(f"weight_map mismatch in {filename}")
            pads.update(validate_pad_tensors(new, indexed, profile, q.get("must_understand", [])))
            tensors.update(new)
            for key, desc in new.items():
                locations[key] = (path, cursor)
                cursor += desc["n_bytes"]
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    if indexed:
        require(weights.keys() == tensors.keys(), "incomplete weight_map")
        total = metadata.get("total_size")
        require(type(total) is int and total == sum(t["n_bytes"] for t in tensors.values()), "total_size")
    tables = {}
    for rel in sidecars:
        table, new = ring.inspect_ple_sidecar_with_tensors(root / rel, require_strict_format=profile == COMPAT_STRICT)
        require(table.prefix not in tables, f"duplicate sidecar prefix {table.prefix}")
        require(all(t.keys().isdisjoint(new) for t in (tensors, *(t for _, _, t in tables.values()))),
                "duplicate sidecar key")
        tables[table.prefix] = rel, table, new
    for key in pads:
        del tensors[key]
    return tensors, tables, frozenset(pads), locations


def _merge_leaf(defaults, override):
    if override is None:
        return dict(defaults)
    if "quant_format" in override and override["quant_format"] != defaults.get("quant_format"):
        return dict(override)
    merged = defaults | override
    for key in ("rotation", "compute_hint"):
        if isinstance(defaults.get(key), dict) and isinstance(override.get(key), dict):
            merged[key] = defaults[key] | override[key]
    return merged


def _storage(q, grouped, shards):
    if "leaf_defaults" in q:
        overrides = _object(q.get("leaf_overrides", {}), "leaf_overrides")
        for name, override in overrides.items():
            require(name in grouped and isinstance(override, dict), f"invalid leaf_overrides entry {name!r}")
        return {name: _merge_leaf(q["leaf_defaults"], overrides.get(name)) for name in grouped}
    if "tensor_storage" not in q:  # Legacy metadata without descriptors.
        storage = q["tensor_storage"] = {}
        for name, tensors in grouped.items():
            entry = storage[name] = {"stored_tensors": tensors}
            for key, t in tensors.items():
                if key.endswith(".trellis") and len(t["shape"]) == 3:
                    entry.update(quant_format=QUANT_FORMAT_EXL3, bits_per_weight=t["shape"][2] / TILE,
                                 mul1_multiplier=MUL1_MULTIPLIER)
    storage = dict(_object(q["tensor_storage"], "tensor_storage"))
    require(storage, "invalid tensor_storage")
    if "format_version" not in q:
        # Stock 1.7.4 omits these parent-owned tensors from tensor_storage.
        def is_parent(key, tensor):
            return (key in shards and key.endswith(("conv.conv.weight", ".expert_bias"))
                    and tensor["dtype"] in FLOAT_DTYPES and bool(tensor["shape"]))

        for name in storage.keys() & grouped.keys():
            stored = _object(storage[name], name).get("stored_tensors")
            if isinstance(stored, dict):
                require(not any(is_parent(k, grouped[name][k]) for k in grouped[name].keys() - stored.keys()),
                        f"{name} legacy leaf collision")
        for name in grouped.keys() - storage.keys():
            if all(is_parent(k, t) for k, t in grouped[name].items()):
                storage[name] = {"stored_tensors": grouped[name]}
    return storage


def _one_suffix(name, parts, a, b):
    if (a in parts) == (b in parts):
        raise ValueError(f"{name} needs exactly one of {a}, {b}")
    return a if a in parts else b


def _trellis(leaf, meta, parts):
    name = leaf.name
    rtq1 = leaf.quant_format == QUANT_FORMAT_RTQ1
    if leaf.quant_format == QUANT_FORMAT_RTQ2:
        raise ValueError(f"{name} unsupported rtq2")
    if meta.get("codebook", CODEBOOK) not in ((CODEBOOK, QUANT_FORMAT_RTQ1) if rtq1 else (CODEBOOK,)):
        raise ValueError(f"{name} codebook")
    leaf.trellis_suffix = _one_suffix(name, parts, "trellis", "ext.trellis")
    leaf.su_suffix = _one_suffix(name, parts, "suh", "su")
    leaf.sv_suffix = _one_suffix(name, parts, "svh", "sv")
    multiplier = meta.get("mul1_multiplier")
    if not (leaf.has_mul1 and type(multiplier) is int and multiplier == MUL1_MULTIPLIER):
        raise ValueError(f"{name}.mul1")
    logical = meta.get("logical_shape")
    (leaf.in_pad, leaf.out_pad), words = validate_trellis_layout(leaf, parts, logical)
    if logical is not None:
        leaf.logical_shape = tuple(logical)
    k = leaf.bits_per_weight
    if not (type(k) in (int, float) and 1 <= k <= 8):
        raise ValueError(f"{name} bits_per_weight")
    width = meta.get("tile_words", words)
    if not (type(width) is int and width == words == TILE * k):
        raise ValueError(f"{name} trellis tile_words")
    leaf.needs_ext_trellis_deferred = True


def _utq1(leaf, meta, parts):
    name = leaf.name
    require(meta.keys() <= {"quant_format", "codebook", "bits_per_weight", "rotation", "tile_words",
                            "logical_shape", "stored_tensors", "compute_hint",
                            "activation_bits", "activation_format"}, f"{name} invalid utq1 fields")
    require(meta.get("codebook") == UTQ1_CODEBOOK, f"{name} invalid utq1 codebook")
    require(all(key not in meta or meta[key] is not None for key in ("logical_shape", "tile_words")),
            f"{name} null utq1 logical_shape or tile_words")
    plan = leaf.plan = validate_utq1_leaf(name, parts, leaf.bits_per_weight, leaf.rotation,
                                          logical=meta.get("logical_shape"), tile_words=meta.get("tile_words"))
    leaf.logical_shape = leaf.in_pad, leaf.out_pad = (plan.in_features, plan.out_features)
    leaf.trellis_suffix, leaf.su_suffix, leaf.sv_suffix = "ext.trellis", "su", "sv"
    return plan.required_tokens


def _finish_trellis(leaf, meta, mixed):
    k = leaf.bits_per_weight
    mask = meta.get("period16_mask")
    if "period16_mask" not in meta:
        if k - int(k) not in (0, 0.5):
            raise ValueError(f"{leaf.name} requires period16_mask")
        mask = 0 if k == int(k) else HALF_MASK
    leaf.plan = validate_trellis_ext_leaf(
        leaf.name, k, meta.get("ka", int(k)), mask, leaf.rotation, leaf.trellis_suffix, int(k * TILE),
        quant_format=leaf.quant_format, in_mixed_k_cohort=mixed,
        available_backends=RESERVED_MUST_UNDERSTAND_TOKENS)
    if not (leaf.quant_format == QUANT_FORMAT_RTQ1 or not leaf.plan.required_tokens):
        raise ValueError(f"{leaf.name} requires rtq1 for {leaf.plan.required_tokens}")
    leaf.needs_ext_trellis_deferred = False
    return leaf.plan.required_tokens


def _ring_metadata(meta, name, kind, k):
    require(meta.get("ring_kind", kind) == kind, f"{name} ring_kind does not match storage")
    require(meta.get("codebook", CODEBOOK) == CODEBOOK, f"{name} ring codebook")
    bits = meta.get("bits_per_weight", k)
    require(type(bits) is int and bits == k, f"{name} ring bits_per_weight")


def _plain(leaf, parts, meta):
    name, fmt = leaf.name, leaf.quant_format
    require(fmt in (None, "fp16", "bf16", "mul1_ring"), f"{name} quant_format")
    if parts.keys() == {"trellis", "signs"}:
        require(fmt in (None, "mul1_ring"), f"{name} ring quant_format")
        d, t = parts["trellis"]
        sd, signs = parts["signs"]
        require(len(signs) == 2, f"{name}.signs")
        plan = ring.validate_embed_ring_spec(name, t, d, signs, sd, signs[0] * ring.EMBED_GROUP_DIM)
        _ring_metadata(meta, name, "embed", plan.k)
        leaf.is_ring_embedding = True
        return
    require(fmt != "mul1_ring", f"{name} invalid ring embedding or misplaced PLE sidecar")
    if parts.keys() in ({"expert_bias"}, {"e_score_correction_bias"}, {"bias"}):
        suffix, = parts
        dtype, shape = parts[suffix]
        require(dtype in FLOAT_DTYPES and len(shape) == 1, f"{name}.{suffix}")
        return
    require("weight" in parts and parts.keys() <= {"weight", "bias", "e_score_correction_bias"},
            f"{name} unexpected tensors {parts.keys()}")
    dtype, shape = parts["weight"]
    require(dtype in FLOAT_DTYPES and shape, f"{name}.weight invalid dtype or shape")
    for suffix in parts.keys() - {"weight"}:
        d, dims = parts[suffix]
        require(d in FLOAT_DTYPES and dims == shape[:1], f"{name}.{suffix}")


def _leaf_defaults(q):
    """Return the trellis rotation, native rotation and compute_hint that every leaf starts from."""
    groups = q.get("rotation_defaults", {})
    return (DEFAULT_TRELLIS_ROTATION | groups.get("trellis", groups.get("exl3", {})),
            DEFAULT_NATIVE_ROTATION | groups.get("native", {}), q.get("compute_hint", {}))


def _leaf(name, meta, q, tensors, sidecars, required, auxiliary, *, defaults=None):
    """sidecars maps each sidecar key to the (PleSidecarSpec, keys) of its table. defaults, when given, is
    _leaf_defaults(q), computed once for all leaves."""
    _object(meta, name)
    if "stored_tensors" not in meta:
        require(q.get("compat_profile") == COMPAT_PQX, f"{name} missing stored_tensors")
        stored = tensors
    else:
        stored = _object(meta["stored_tensors"], f"{name} stored_tensors")
        if stored.keys() != tensors.keys():
            raise ValueError(f"{name} stored_tensors mismatch {stored.keys() ^ tensors.keys()}")
    parts = {}
    prefix_len = len(name) + 1
    if stored is tensors:
        for key, tensor in tensors.items():
            parts[key[prefix_len:]] = (tensor["dtype"], tensor["shape"])
    else:
        for key, tensor in tensors.items():
            desc = stored[key]
            if not isinstance(desc, dict):
                raise ValueError(f"invalid {key}")
            tag = desc.get("dtype")
            shape = desc.get("shape")
            n_bytes = desc.get("n_bytes")
            if not (isinstance(tag, str) and len(desc) == 3 and valid_shape(shape)
                    and type(n_bytes) is int and TORCH_TO_WIRE_DTYPE.get(tag, tag) == tensor["dtype"]
                    and shape == tensor["shape"] and n_bytes == tensor["n_bytes"]):
                raise ValueError(f"{key} stored_tensors mismatch")
            parts[key[prefix_len:]] = (tensor["dtype"], tensor["shape"])
    fmt = meta.get("quant_format")
    if not (fmt is None or isinstance(fmt, str)):
        raise ValueError(f"{name} quant_format")
    trellis = fmt in LEAF_TRELLIS_FORMATS
    if not trellis and "period16_mask" in meta:
        raise ValueError(f"{name} period16_mask requires trellis")
    trellis_rot, native_rot, hint = defaults or _leaf_defaults(q)
    rot = {} if fmt == QUANT_FORMAT_UTQ1 else trellis_rot if trellis else native_rot
    rot = rot | _object(meta["rotation"], f"{name} rotation") if "rotation" in meta else rot.copy()
    hints = (hint | _object(meta["compute_hint"], f"{name} compute_hint") if "compute_hint" in meta
             else hint.copy())
    leaf = LeafSpec(name, fmt, meta.get("bits_per_weight"), raw_name=name, rotation=rot, compute_hint=hints,
                    has_bias="bias" in parts, stored_tensors=stored, has_mul1="mul1" in parts)
    table = sidecars and next((sidecars[key] for key in tensors if key in sidecars), None)
    if auxiliary is not None:
        if table:
            raise ValueError(f"{name} auxiliary group overlaps sidecar")
        auxiliary.validate(leaf, parts)
    elif table:
        table, keys = table
        require(fmt in (None, "mul1_ring") and table.prefix == name and tensors.keys() == keys,
                f"{name} PLE sidecar tensor_storage mismatch")
        _ring_metadata(meta, name, "ple", table.k)
        leaf.is_ple_sidecar = True
        leaf.plan = table
    elif fmt in NATIVE_FORMATS:
        layout = (meta.get("scale_strategy"), meta.get("group_size"), meta.get("block_structure"))
        plan = leaf.plan = validate_native_leaf(name, fmt, parts, *layout, rot)
        leaf.delegate_key = DelegateKey(fmt, *layout, plan.weight_scale_name, plan.has_input_global_scale)
        required.update(plan.required_tokens)
    elif fmt == QUANT_FORMAT_UTQ1:
        required.update(_utq1(leaf, meta, parts))
    elif trellis:
        _trellis(leaf, meta, parts)
    else:
        _plain(leaf, parts, meta)
    if "activation_bits" in meta or "activation_format" in meta:
        if "activation_bits" in meta:
            require(meta["activation_bits"] is not None, f"{name} explicit null activation_bits is invalid")
        if "activation_format" in meta:
            require(meta["activation_format"] is not None, f"{name} explicit null activation_format is invalid")
        act_bits, act_fmt, act_tokens = validate_leaf_activation_precision(
            name,
            meta.get("activation_bits"),
            meta.get("activation_format"),
            has_input_global_scale="input_global_scale" in parts,
        )
        leaf.activation_bits = act_bits
        leaf.activation_format = act_fmt
        leaf.activation_precision_explicit = True
        required.update(act_tokens)
    return leaf


def _cohorts(leaves, required):
    rates, pairs, cohorts, utq_groups = {}, {}, {}, set()
    roles = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2", "w1": "w1", "w2": "w2", "w3": "w3"}
    for name, leaf in leaves.items():
        if "experts." not in name:
            continue
        expert = _EXPERT_LEAF.fullmatch(name)
        if not expert:
            continue
        group, number, proj = expert.groups()
        require(proj in roles, f"{name} unknown expert projection")
        proj = roles[proj]
        if leaf.quant_format == QUANT_FORMAT_UTQ1:
            utq_groups.add(group)
        if leaf.quant_format in LEAF_TRELLIS_FORMATS:
            cohorts[name] = (group, proj)
            rates.setdefault((group, proj), set()).add(leaf.bits_per_weight)
            if proj in ("w1", "w3"):
                pairs.setdefault((group, int(number)), set()).add(leaf.bits_per_weight)
    for (group, _), values in pairs.items():
        if len(values) > 1:
            require(group in utq_groups, f"{group} unsupported split_gate_up_k without utq1")
            required.add("split_gate_up_k")
    mixed = {name for name, cohort in cohorts.items() if len(rates[cohort]) > 1}
    if mixed:
        required.add("per_expert_mixed_k")
    return mixed


def _check_mx_scales(leaves, physical, locations):
    by_file = {}
    for leaf in leaves.values():
        if leaf.quant_format in ("mxfp8_e4m3", "mxfp8_e5m2", "mxfp4"):
            key = leaf.raw_name + ".weight_scale"
            path, offset = locations[key]
            by_file.setdefault(path, []).append((offset, key))
    for path, scales in by_file.items():
        with path.open("rb", buffering=0) as file:
            for offset, key in sorted(scales):
                for block in _blocks(file, offset, physical[key]["n_bytes"]):
                    require(b"\xff" not in block, f"{key} invalid E8M0 byte 0xFF")


def _tied(cfg, hf_config, leaves):
    def read(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    nested = cfg.get("text_config")
    values = [read(scope, "tie_word_embeddings")
              for scope in (cfg, nested, hf_config, read(hf_config, "text_config"))]
    heads = [s for n, s in leaves.items() if n.rsplit(".", 1)[-1] == "lm_head"]
    if heads and (any(s.quant_format in LEAF_TRELLIS_FORMATS or s.quant_format in NATIVE_FORMATS
                      or s.is_ring_embedding for s in heads) or
                  any(n.rsplit(".", 1)[-1] == "embed_tokens" for n in leaves)):
        require(values[0] is False and (not isinstance(nested, dict) or values[1] is False)
                and not any(v is True for v in values[2:]),
                "tie_word_embeddings must be explicitly false with a separate lm_head")
    return any(values)


def load_and_validate_checkpoint(model_dir, hf_config=None, *, supported_tokens=SUPPORTED_TOKENS,
                                 auxiliary_groups=None) -> CheckpointSpec:
    root = Path(model_dir)
    cfg = read_metadata(root / "config.json")
    q, sidecar_sha256 = _config(root, cfg, supported_tokens)
    current = "format_version" in q
    shards, tables, pads, locations = _physical(root, q)
    excluded = tuple(q.get("excluded_components", ()))
    covered = sorted(p for p in tables for c in excluded if in_component(p, c))
    require(not covered, f"excluded_components cover sidecars {covered}")
    sidecars = {key: (table, new.keys()) for _, table, new in tables.values() for key in new}
    physical = shards | {key: t for _, _, new in tables.values() for key, t in new.items()}
    grouped = {}
    for key, tensor in physical.items():
        name, suffix = split_tensor_key(key)
        require(suffix != UTQ1_WEIGHT, f"{key} reserved internal tensor suffix")
        grouped.setdefault(name, {})[key] = tensor
    require(grouped, "no non-pad physical leaves")
    storage = _storage(q, grouped, shards)
    if storage.keys() != grouped.keys():
        raise ValueError(f"tensor_storage mismatch {storage.keys() ^ grouped.keys()}")
    required = {"pad_tensors"} if pads else set()
    auxiliary = _AUXILIARY_GROUPS.copy()
    for group in auxiliary_groups or ():
        register_auxiliary_group(group, registry=auxiliary)
        require(group.owner in grouped, f"missing auxiliary owner {group.owner}")
    defaults = _leaf_defaults(q)
    leaves = {n: _leaf(n, t, q, grouped[n], sidecars, required, auxiliary.get(n), defaults=defaults)
              for n, t in storage.items()}
    formats = {leaf.quant_format for leaf in leaves.values()} & LEAF_TRELLIS_FORMATS
    summary_book = q.get("codebook", CODEBOOK)
    if QUANT_FORMAT_UTQ1 in formats or summary_book == UTQ1_CODEBOOK:
        expected = UTQ1_CODEBOOK if formats == {QUANT_FORMAT_UTQ1} else CODEBOOK
        require(summary_book == expected, f"utq1 checkpoint requires summary codebook {expected}")
    profile = q.get("compat_profile", COMPAT_STRICT)
    mixed = _cohorts(leaves, required)
    tokens = q.get("must_understand", [])
    validate_extended_tokens(tokens, required, supported_tokens, profile)
    for name, leaf in leaves.items():
        if leaf.needs_ext_trellis_deferred:
            required.update(_finish_trellis(leaf, storage[name], name in mixed))
    tokens = validate_extended_tokens(tokens, required, supported_tokens, profile)
    if profile == COMPAT_STRICT:
        formats = (None, QUANT_FORMAT_EXL3) if q["quant_method"] == COMPAT_QUANT_METHOD else (
            None, QUANT_FORMAT_EXL3, QUANT_FORMAT_MUL1)
        require(all(t["dtype"] in STRICT_DTYPES for t in physical.values()), "strict dtype")
        require(all(s.quant_format in formats for s in leaves.values()), "strict quant_format")
        require(not any(key.startswith(s.raw_name + ".ext.")
                        for s in leaves.values() for key in s.stored_tensors), "strict forbids .ext.*")
    tied = _tied(cfg, hf_config, leaves)
    _check_mx_scales(leaves, physical, locations)
    return CheckpointSpec(profile, q.get("format_version"), current, tokens, q.get("bits"), leaves,
                          pads, frozenset(physical), bool(tables), q, tied,
                          sidecar_specs=tuple(table for _, table, _ in tables.values()),
                          sidecar_files={prefix: rel for prefix, (rel, _, _) in tables.items()},
                          excluded_components=excluded,
                          sidecar_sha256=sidecar_sha256)
