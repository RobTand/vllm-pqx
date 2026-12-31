"""Check local PQX metadata and physical safetensors before name mapping."""

import hashlib
import json
import math
import os
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from types import MappingProxyType

from . import mxl1, ring
from .delegate import DelegateKey
from .spec_ext import (
    ALLOWED_HEADER_ALIGNS, ALLOWED_TENSOR_ALIGNS, CODEBOOKS, COMPAT_PQX, COMPAT_PQX_11, DEFAULT_ACTIVATION_BITS,
    DEFAULT_NATIVE_ROTATION, DEFAULT_TRELLIS_ROTATION, FLOAT_DTYPES, FORMAT_VERSION, LEAF_TRELLIS_FORMATS,
    MAX_METADATA_BYTES, MOE_BOUNDARY_TOKENS, MX_FORMATS, MX_TOKEN, MXFP4, MXL1, MXL1_RATES, MXL1_TOKEN, NATIVE_FORMATS, NONE_CODEBOOK, PAD_TO, QUANT_FORMAT_URTQ1, QUANT_METHOD,
    PROFILES, QUARTER_RATES, QUARTER_SCHEDULES, QUARTER_TOKEN, RESERVED_MUST_UNDERSTAND_TOKENS, RING_CODEBOOK,
    SIDECAR_NGRAM, SUPPORTED_TOKENS, TORCH_TO_WIRE_DTYPE, bpw_to_k4,
    URTQ1_ACTIVATION_FORMATS, URTQ1_ACTIVATION_PRECISION_TOKEN, URTQ1_CODEBOOK, URTQ1_MARKER, URTQ1_WEIGHT,
    WIRE_WIDTH, extract_leaf_suffix, is_pad_key, mx_shape, native_rotation_tokens, read_header, read_metadata,
    require, rotation_tokens, split_tensor_key, valid_shape, validate_extended_tokens,
    validate_leaf_activation_precision, validate_native_leaf, validate_pad_tensors, validate_urtq1_leaf,
)

SIDECAR_ONLY_KEYS = frozenset({"tensor_storage", "leaf_defaults", "leaf_overrides"})
_URTQ1_SUMMARY_KEYS = frozenset({
    "quant_method", "format_version", "compat_profile", "bits", "codebook", "must_understand", "version",
    "head_bits", "out_scales", "mtp_bits", "rotation_defaults", "shard_alignment", "compute_hint",
    "ngram_sidecars", "excluded_components",
}) | SIDECAR_ONLY_KEYS
SIDECAR_CONFIG_NAMES = ("quantization_config.json", "quantization_config.json.zst", "quantization_config.json.gz")
_EXPERT_LEAF = re.compile(r"((?:.*\.)?experts)\.([0-9]+)\.(.*)")
_URTQ1_MARKER_BYTES = struct.pack("<I", URTQ1_MARKER)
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
    "weight", "scale", "bias", "trellis", "suh", "svh", "su", "sv", "mul1", "signs", "weight_packed",
    "weight_scale", "weight_scale_inv", "input_scale", "input_global_scale", "weight_global_scale",
    "head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers", QUANT_FORMAT_URTQ1, URTQ1_WEIGHT, *mxl1.KINDS,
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


_MODEL_AUXILIARY = {}


def register_model_auxiliary(model_type, build):
    """build(text_config) yields the auxiliary groups of one model_type. A checkpoint of that model must hold every group."""
    require(isinstance(model_type, str) and model_type and callable(build) and _MODEL_AUXILIARY.get(model_type, build) is build,
            f"invalid or duplicate model auxiliary {model_type!r}")
    _MODEL_AUXILIARY[model_type] = build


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
    raw_name: str = ""
    is_ple_sidecar: bool = False
    plan: object | None = None
    delegate_key: object | None = None
    activation_bits: int = 16
    activation_format: str | None = None
    activation_precision_explicit: bool = False
    mapped_key: str | None = None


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
    key_files: dict[str, str] = field(default_factory=dict, repr=False)  # Tensor key -> shard name.

    def __post_init__(self):
        """sidecar_specs holds every n-gram table in declared order. sidecar_spec is the only table, or None with
        two or more, so that a reader of one table cannot miss the others."""
        specs = tuple(self.sidecar_specs) or ((self.sidecar_spec,) if self.sidecar_spec is not None else ())
        require(self.sidecar_spec is None or specs == (self.sidecar_spec,), "sidecar_spec is not the only sidecar")
        self.sidecar_specs, self.sidecar_spec = specs, specs[0] if len(specs) == 1 else None

    def declares_bf16(self, leaf):
        """An inherited default does not select a projection for PQX execution."""
        entries = self.raw_qcfg.get("tensor_storage", self.raw_qcfg.get("leaf_overrides", {}))
        return entries.get(leaf.raw_name, {}).get("quant_format") == "bf16"

    def apply_rename_mapper(self, mapper):
        mapped = {}
        new_mapped_keys = {}
        seen_keys = {}
        for name, leaf in self.leaves.items():
            suffixes = [extract_leaf_suffix(leaf.raw_name, key) for key in leaf.stored_tensors] or ["weight"]
            is_plain_singleton = (
                leaf.quant_format in (None, "fp16", "bf16")
                and not leaf.is_ring_embedding
                and not leaf.is_ple_sidecar
                and len(suffixes) == 1
            )
            if leaf.mapped_key is not None and is_plain_singleton:
                inp = {leaf.mapped_key: suffixes[0]}
            else:
                inp = {f"{name}.{s}": s for s in suffixes}
            renamed = mapper.apply_dict(inp)
            require(len(renamed) == len(suffixes), f"{name} mapper dropped or merged keys")
            parents = set()
            new_mapped_key = None
            for key, suffix in renamed.items():
                if key in seen_keys:
                    raise ValueError(f"mapper collided tensor destination {key} ({seen_keys[key]} and {name})")
                seen_keys[key] = name
                if key.endswith("." + suffix) and len(key) > len(suffix) + 1:
                    parents.add(key.removesuffix("." + suffix))
                elif is_plain_singleton and isinstance(key, str) and key and not key.startswith(".") and not key.endswith("."):
                    parents.add(key)
                    new_mapped_key = key
                else:
                    raise ValueError(f"{name} mapper changed suffix {suffix}")
            require(len(parents) == 1, f"{name} mapper split leaf")
            parent, = parents
            require(parent not in mapped, f"mapper merged leaves at {parent}")
            mapped[parent] = leaf
            new_mapped_keys[parent] = new_mapped_key
        for name, leaf in mapped.items():
            leaf.name = name
            leaf.mapped_key = new_mapped_keys[name]
        self.leaves = mapped


def mapped_tensor_key(leaf: LeafSpec, key: str, *, ext_key_map=None) -> str:
    """Resolve the post-mapper destination key for one physical tensor of a leaf."""
    if leaf.mapped_key is not None and len(leaf.stored_tensors) == 1:
        require(key in leaf.stored_tensors, f"{key} does not belong to leaf {leaf.raw_name}")
        return leaf.mapped_key
    raw = ext_key_map.get(key, key) if ext_key_map else key
    return leaf.name + "." + extract_leaf_suffix(leaf.raw_name, raw)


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
    require(q.get("quant_method") == QUANT_METHOD, "invalid quant_method")
    version, profile = q.get("format_version"), q.get("compat_profile")
    require(type(version) is str and version in PROFILES, "invalid format_version")
    require(profile == PROFILES[version], "invalid compat_profile")
    require("avg_bits" not in q, "avg_bits forbidden with format_version")
    if "leaf_defaults" in q or "leaf_overrides" in q:
        require("leaf_defaults" in q and "tensor_storage" not in q,
                "leaf_overrides require leaf_defaults, which excludes tensor_storage")
    if "bits" in q:
        bits = q["bits"]
        require(type(bits) in (int, float) and 0 < bits < math.inf, "invalid bits")
    codebook = q.get("codebook", NONE_CODEBOOK)
    require(isinstance(codebook, str) and codebook in CODEBOOKS, "invalid codebook")
    tokens = q.get("must_understand", [])
    require(isinstance(tokens, list), "invalid must_understand")
    if profile == COMPAT_PQX_11:
        require(codebook == URTQ1_CODEBOOK and "bits" in q and q["bits"] <= 32, "invalid PQX 1.1 codebook or bits")
        for key in ("head_bits", "mtp_bits"):
            require(key not in q or type(q[key]) in (int, float) and 1 <= q[key] <= 16, f"invalid {key}")
    required = {"urtq1", "custom_rotation"} if codebook == URTQ1_CODEBOOK else set()
    require("split_gate_up_k" not in tokens or "urtq1" in tokens or MXL1_TOKEN in tokens, "unsupported split_gate_up_k without urtq1")
    if MXL1_TOKEN in tokens:
        require("rotation_defaults" not in q and ("custom_rotation" in tokens) == (codebook == URTQ1_CODEBOOK),
                "invalid MXL1 rotation declaration")
    if "urtq1" in tokens:
        require(q.keys() <= _URTQ1_SUMMARY_KEYS, f"invalid URTQ1 metadata fields {q.keys() - _URTQ1_SUMMARY_KEYS}")
    if "leaf_defaults" in q:
        leaf_defaults = _object(q["leaf_defaults"], "leaf_defaults")
        require(not {"stored_tensors", "logical_shape"}.intersection(leaf_defaults),
                "leaf_defaults forbids stored_tensors and logical_shape")
    defaults = _object(q.get("rotation_defaults", {}), "rotation_defaults")
    require(defaults.keys() <= {"trellis", "native"}, "unknown rotation_defaults group")
    for group, rotation in defaults.items():
        base = DEFAULT_NATIVE_ROTATION if group == "native" else DEFAULT_TRELLIS_ROTATION
        effective = base | _object(rotation, "rotation_defaults")
        if group == "native":
            native_rotation_tokens(group, effective, PAD_TO, PAD_TO)
        else:
            rotation_tokens(group, effective, base)
    _object(q.get("compute_hint", {}), "compute_hint")
    align = _object(q.get("shard_alignment", {}), "shard_alignment")
    pad = align.get("pad_tensors", False)
    require(type(pad) is bool, "invalid pad_tensors")
    if pad:
        required.add("pad_tensors")
    for key, allowed in (("header_align_bytes", ALLOWED_HEADER_ALIGNS),
                         ("tensor_align_bytes", ALLOWED_TENSOR_ALIGNS)):
        if key in align:
            require(type(align[key]) is int and align[key] in allowed and
                    (key != "tensor_align_bytes" or pad), f"invalid {key}")
    require(align.get("tensor_ordering", "unspecified") in ("tiered_desc", "padded_aligned", "unspecified"),
            "invalid tensor_ordering")
    if "ngram_sidecars" in q:
        paths = q["ngram_sidecars"]
        require(isinstance(paths, list) and paths and all(isinstance(p, str) and re.fullmatch(SIDECAR_PATH_PATTERN, p)
                                                          for p in paths) and len(set(paths)) == len(paths),
                "invalid ngram_sidecars")
    if "excluded_components" in q:
        require(isinstance(q["excluded_components"], list), "invalid excluded_components")
        component_names(q["excluded_components"])
    validate_extended_tokens(tokens, required, supported_tokens, profile)
    if SIDECAR_ONLY_KEYS.intersection(q):
        _check_declared_rates(q)
    return q


def _check_declared_rates(q):
    """Reject incompatible rates before opening a shard. Headers determine which leaves inherit a default."""
    v11 = q["compat_profile"] == COMPAT_PQX_11
    default = q.get("leaf_defaults", {})
    field = "leaf_overrides" if "leaf_defaults" in q else "tensor_storage"
    entries = _object(q.get(field, {}), field)
    found = False
    for name, desc in chain(((None, default),), entries.items()):
        if not isinstance(desc, dict):
            raise ValueError(f"invalid {field} entry {name!r}")
        fmt = desc.get("quant_format", default.get("quant_format"))
        if fmt == MXL1:
            require(MXL1_TOKEN in q.get("must_understand", ()), f"{name} undeclared {MXL1_TOKEN}")
            rate = desc.get("bits_per_weight", default.get("bits_per_weight") if default.get("quant_format") == fmt else None)
            require(type(rate) in (int, float) and rate in MXL1_RATES, f"{name} invalid MXL1 bits_per_weight")
            continue
        if "bits_per_weight" not in desc:
            continue
        rate = desc["bits_per_weight"]
        if not v11:
            require(rate not in QUARTER_RATES and rate not in (3.25, 3.75), f"{name} invalid bits_per_weight")
        elif fmt == QUANT_FORMAT_URTQ1:
            found |= bpw_to_k4(rate) in QUARTER_SCHEDULES
        else:
            require(fmt is None or isinstance(fmt, str), f"{name} quant_format")
            valid = (8,) if fmt in NATIVE_FORMATS else range(1, 9) if fmt == "mul1_ring" else (16, 32)
            require(type(rate) is int and rate in valid, f"{name} invalid bits_per_weight")
    require(found or not v11, "PQX 1.1 requires a quarter-rate URTQ1 leaf")


def check_parity(a, b):
    def summary(q):
        return json.dumps({k: v for k, v in q.items() if k not in SIDECAR_ONLY_KEYS}, sort_keys=True)
    require(summary(a) == summary(b), "quantization_config mismatch")


def _config(root, cfg, supported_tokens, release=None):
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
        if release is None:
            with path.open("rb") as file:
                raw = file.read(MAX_METADATA_BYTES + 1)  # read_metadata refuses the extra byte.
        else:
            raw = release.read(path.name)
        sidecar_sha256 = hashlib.sha256(raw).hexdigest()
        v11 = summary is not None and summary["compat_profile"] == COMPAT_PQX_11
        exact = v11 or MXL1_TOKEN in (summary or {}).get("must_understand", ())
        q = validate_raw_quant_config(read_metadata(path, raw, exact_rates=exact), supported_tokens=supported_tokens)
        if summary is not None:
            check_parity(summary, q)
    require(q is not None, "missing quantization_config")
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


def _read_shard(path, *, parallel_markers=True, release=None):
    require(path.is_file(), f"missing shard {path.name}")
    with path.open("rb", buffering=0) if release is None else release.file(path.name) as file:
        _, tensors, header_end = read_header(file)
        cursor = header_end
        pads, markers = [], []
        for key, tensor in tensors.items():
            if is_pad_key(key):
                if not (tensor["dtype"] == "U8" and len(tensor["shape"]) == 1):
                    raise ValueError(f"invalid pad {key}")
                pads.append((cursor, key, tensor["n_bytes"]))
            if key.endswith(".mxl1_plane"):
                require(tensor["dtype"] == "I16" and len(tensor["shape"]) == 1, f"{key} invalid MXL1 plane")
                size = tensor["n_bytes"]
                require(size >= 16, f"{key} short MXL1 header")
                head = _read_at(file, 16, cursor)
                require(len(head) == 16, f"{key} short MXL1 header")
                n, k = struct.unpack_from("<II", head, 8)
                require(size <= mxl1.plane_bytes(k, n, 27, mxl1.blocks(k, n)), f"{key} invalid MXL1 length")
                tensor["mxl1"] = mxl1.inspect_plane(head + _read_at(file, size-16, cursor+16))
            if key.endswith(".urtq1"):
                if tensor != _MARKER_DESC:
                    raise ValueError(f"{key} invalid marker descriptor")
                markers.append((cursor, key, _URTQ1_MARKER_BYTES))
            cursor += tensor["n_bytes"]
        for offset, key, n_bytes in pads:
            for block in _blocks(file, offset, n_bytes):
                require(not block.strip(b"\0"), f"{key} nonzero pad")
        _check_markers(file, markers, parallel_markers)
    return tensors, header_end


def _read_named_shard(root, filename, parallel_markers=True, release=None):
    require(Path(filename).name == filename and filename.endswith(".safetensors"), "invalid shard name")
    return _read_shard(root / filename, parallel_markers=parallel_markers, release=release)


def _sidecar_paths(root, q, indexed):
    """Return the relative path of each n-gram sidecar: ngram_sidecars when declared, else the default table when
    it exists."""
    declared = q.get("ngram_sidecars")
    if declared is None:
        default = root / SIDECAR_NGRAM
        require(indexed or not default.exists(), "ngram sidecar requires index")
        return [SIDECAR_NGRAM] if default.is_file() else []
    require(indexed, "ngram_sidecars require index")
    base = root.resolve()
    for rel in declared:
        path = root / rel
        require(path.is_file() and path.resolve().is_relative_to(base), f"missing or outside sidecar {rel}")
    return declared


def _physical(root, q, release=None):
    index = root / "model.safetensors.index.json"
    indexed = index.is_file()
    sidecars = _sidecar_paths(root, q, indexed)
    profile = q["compat_profile"]
    align = q.get("shard_alignment", {})
    if indexed:
        obj = read_metadata(index, release and release.read(index.name))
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
        reads = (pool.map(lambda name: _read_named_shard(root, name, False, release), names) if pool
                 else map(lambda name: _read_named_shard(root, name, release=release), names))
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
        table, new = ring.inspect_ple_sidecar_with_tensors(root / rel if release is None else release.file(rel))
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


def _storage(q, grouped):
    if "leaf_defaults" in q:
        overrides = _object(q.get("leaf_overrides", {}), "leaf_overrides")
        for name, override in overrides.items():
            require(name in grouped and isinstance(override, dict), f"invalid leaf_overrides entry {name!r}")
        return {name: _merge_leaf(q["leaf_defaults"], overrides.get(name)) for name in grouped}
    storage = dict(_object(q["tensor_storage"], "tensor_storage"))
    require(storage, "invalid tensor_storage")
    return storage


def _urtq1(leaf, meta, parts, profile):
    name = leaf.name
    require(meta.keys() <= {"quant_format", "codebook", "bits_per_weight", "rotation", "tile_words",
                            "logical_shape", "stored_tensors", "compute_hint",
                            "activation_bits", "activation_format"}, f"{name} invalid urtq1 fields")
    require(meta.get("codebook") == URTQ1_CODEBOOK, f"{name} invalid urtq1 codebook")
    require(all(key not in meta or meta[key] is not None for key in ("logical_shape", "tile_words")),
            f"{name} null urtq1 logical_shape or tile_words")
    plan = leaf.plan = validate_urtq1_leaf(name, parts, leaf.bits_per_weight, leaf.rotation,
                                          logical=meta.get("logical_shape"), tile_words=meta.get("tile_words"),
                                          compat_profile=profile)
    if QUARTER_TOKEN in plan.required_tokens:
        require({"lm_head", "mtp", "embed_tokens"}.isdisjoint(name.split(".")),
                f"{name} quarter rates require a dense projection or routed expert")
    leaf.logical_shape = leaf.in_pad, leaf.out_pad = (plan.in_features, plan.out_features)
    leaf.trellis_suffix, leaf.su_suffix, leaf.sv_suffix = "ext.trellis", "su", "sv"
    return plan.required_tokens


def _ring_metadata(meta, name, kind, k):
    require(meta.get("ring_kind", kind) == kind, f"{name} ring_kind does not match storage")
    require(meta.get("codebook", RING_CODEBOOK) == RING_CODEBOOK, f"{name} ring codebook")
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
    if (name == "experts" or name.endswith(".experts")) and parts.keys() == {"gate_up_proj", "down_proj"}:
        gu_dtype, gu_shape = parts["gate_up_proj"]
        dn_dtype, dn_shape = parts["down_proj"]
        require(gu_dtype in FLOAT_DTYPES and dn_dtype == gu_dtype, f"{name} packed experts dtype")
        require(len(gu_shape) == 3 and len(dn_shape) == 3 and all(d > 0 for d in (*gu_shape, *dn_shape)),
                f"{name} packed experts shape")
        require(gu_shape[0] == dn_shape[0]
                and ((gu_shape[1] == 2 * dn_shape[2] and gu_shape[2] == dn_shape[1])
                     or (gu_shape[1] == dn_shape[2] and gu_shape[2] == 2 * dn_shape[1])),
                f"{name} packed experts geometry mismatch")
        return
    require("weight" in parts and parts.keys() <= {"weight", "bias", "e_score_correction_bias", "bias_vl"},
            f"{name} unexpected tensors {parts.keys()}")
    dtype, shape = parts["weight"]
    require(dtype in FLOAT_DTYPES and shape, f"{name}.weight invalid dtype or shape")
    for suffix in parts.keys() - {"weight"}:
        d, dims = parts[suffix]
        require(d in FLOAT_DTYPES and dims == shape[:1], f"{name}.{suffix}")


def _leaf_defaults(q):
    """Return the trellis rotation, native rotation and compute_hint that every leaf starts from."""
    groups = q.get("rotation_defaults", {})
    return (DEFAULT_TRELLIS_ROTATION | groups.get("trellis", {}),
            DEFAULT_NATIVE_ROTATION | groups.get("native", {}), q.get("compute_hint", {}))


def _leaf(name, meta, q, tensors, sidecars, required, auxiliary, *, defaults=None):
    """sidecars maps each sidecar key to the (PleSidecarSpec, keys) of its table. defaults, when given, is
    _leaf_defaults(q), computed once for all leaves."""
    _object(meta, name)
    if "stored_tensors" not in meta:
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
    _, native_rot, hint = defaults or _leaf_defaults(q)
    rot = {} if fmt == QUANT_FORMAT_URTQ1 else native_rot
    rot = rot | _object(meta["rotation"], f"{name} rotation") if "rotation" in meta else rot.copy()
    hints = (hint | _object(meta["compute_hint"], f"{name} compute_hint") if "compute_hint" in meta
             else hint.copy())
    leaf = LeafSpec(name, fmt, meta.get("bits_per_weight"), raw_name=name, rotation=rot, compute_hint=hints,
                    has_bias="bias" in parts, stored_tensors=stored)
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
    elif fmt in (*MX_FORMATS, MXL1):
        allowed = {"quant_format", "logical_shape", "stored_tensors"}
        if fmt == MXL1:
            allowed.add("bits_per_weight")
        require(meta.keys() <= allowed and rot == DEFAULT_NATIVE_ROTATION,
                f"{name} quant_format {fmt} has invalid fields")
        require(set(q.get("must_understand", ())) & MOE_BOUNDARY_TOKENS, f"{name} missing DSV4.1 MoE boundary")
        routed = r"ffn\.experts\.\d+\.w[123]"
        linear = r"(?:attn\.(?:wq_a|wq_b|wkv|wo_a\.g[0-7]|wo_b)|ffn\.shared_experts\.w[123]|engram\.wkv)"
        role = f"(?:{routed}|{linear})" if fmt == MXL1 else routed if fmt == MXFP4 else linear
        require(re.fullmatch(r"layers\.\d+\." + role, name), f"{name} invalid {fmt} role")
        if fmt == MXL1:
            leaf.plan = tensors.get(name + ".mxl1_plane", {}).pop("mxl1", None)
            require(leaf.plan is not None, f"{name} missing MXL1 plane")
            leaf.plan.check(name, parts, leaf.bits_per_weight)
            leaf.logical_shape = leaf.plan.k, leaf.plan.n
            required.add(MXL1_TOKEN)
        else:
            leaf.logical_shape = mx_shape(name, fmt, parts)
            required.add(MX_TOKEN)
        leaf.in_pad, leaf.out_pad = leaf.logical_shape
        if "logical_shape" in meta:
            require(valid_shape(meta["logical_shape"]) and meta["logical_shape"] == list(leaf.logical_shape), f"{name} logical_shape")
    elif fmt in NATIVE_FORMATS:
        layout = (meta.get("scale_strategy"), meta.get("group_size"), meta.get("block_structure"))
        plan = leaf.plan = validate_native_leaf(name, fmt, parts, *layout, rot)
        leaf.delegate_key = DelegateKey(fmt, *layout, plan.weight_scale_name)
        required.update(plan.required_tokens)
    elif fmt == QUANT_FORMAT_URTQ1:
        required.update(_urtq1(leaf, meta, parts, q["compat_profile"]))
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
        )
        require(leaf.quant_format != QUANT_FORMAT_URTQ1 or act_fmt in URTQ1_ACTIVATION_FORMATS[act_bits],
                f"{name} urtq1 has no activation_format {act_fmt!r}")
        leaf.activation_bits = act_bits
        leaf.activation_format = act_fmt
        leaf.activation_precision_explicit = True
        if leaf.quant_format == QUANT_FORMAT_URTQ1 and act_bits < DEFAULT_ACTIVATION_BITS:
            required.add(URTQ1_ACTIVATION_PRECISION_TOKEN)
        else:
            required.update(act_tokens)
    return leaf


def _cohorts(leaves, required):
    rates, pairs, cohorts = {}, {}, {}
    packed, other = {}, set()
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
        if leaf.quant_format in (MXFP4, MXL1):
            packed.setdefault((group, number, leaf.quant_format), set()).add(proj)
        if leaf.quant_format in (QUANT_FORMAT_URTQ1, MXFP4, MXL1):
            cohorts[name] = (group, proj)
            rates.setdefault((group, proj), set()).add((leaf.quant_format, leaf.bits_per_weight))
            if proj in ("w1", "w3"):
                pairs.setdefault((group, int(number)), set()).add(leaf.bits_per_weight)
        else:
            other.add(group)
    for owner, projections in packed.items():
        require(projections == {"w1", "w3", "w2"}, f"{owner} {owner[2].upper()} needs a complete expert")
        require(owner[0] not in other and owner[0] not in leaves, f"{owner[0]} {owner[2].upper()} permits only URTQ1 peers or complete MXFP4 and MXL1 experts")
    for values in pairs.values():
        if len(values) > 1:
            required.add("split_gate_up_k")
    if any(len(rates[cohort]) > 1 for cohort in cohorts.values()):
        required.add("per_expert_mixed_k")


def _tied(cfg, hf_config, leaves):
    def read(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    nested = cfg.get("text_config")
    values = [read(scope, "tie_word_embeddings")
              for scope in (cfg, nested, hf_config, read(hf_config, "text_config"))]
    heads = [s for n, s in leaves.items() if n.rsplit(".", 1)[-1] == "lm_head"]
    if heads and (any(s.quant_format in LEAF_TRELLIS_FORMATS or s.quant_format in NATIVE_FORMATS
                      or s.is_ring_embedding for s in heads) or
                  any(n.rsplit(".", 1)[-1] in ("embed", "embed_tokens") for n in leaves)):
        require(values[0] is False and (not isinstance(nested, dict) or values[1] is False)
                and not any(v is True for v in values[2:]),
                "tie_word_embeddings must be explicitly false with a separate lm_head")
    return any(values)


def _verify_payloads(release, cfg, locations, tables):
    pending = release.digests.keys() - release.verified
    if cfg.get("model_type") == "deepseek_v41":
        # open_engram hashes the raw table on the tier that serves this layer.
        for layer in cfg["text_config"]["engram_layer_ids"]:
            if type(layer) is int and f"layers.{layer}.engram.embed_tokens" not in tables:
                pending.discard(f"engram/L{layer}.safetensors")
    release.verify(sorted(pending | {path.name for path, _ in locations.values()} | {rel for rel, _, _ in tables.values()}))


def load_and_validate_checkpoint(model_dir, hf_config=None, *, supported_tokens=SUPPORTED_TOKENS,
                                 auxiliary_groups=None, release=None, check_abi2=None) -> CheckpointSpec:
    """Parse pinned metadata from verified bytes. Hash each shard and declared sidecar through its header descriptor."""
    root = Path(model_dir)
    if release is not None:
        release.recheck()
    cfg = read_metadata(root / "config.json", release and release.read("config.json"))
    q, sidecar_sha256 = _config(root, cfg, supported_tokens, release)
    if q["compat_profile"] == COMPAT_PQX_11 and check_abi2 is not None:
        check_abi2()
    shards, tables, pads, locations = _physical(root, q, release)
    if release is not None and q["compat_profile"] == COMPAT_PQX:
        _verify_payloads(release, cfg, locations, tables)
    excluded = tuple(q.get("excluded_components", ()))
    covered = sorted(p for p in tables for c in excluded if in_component(p, c))
    require(not covered, f"excluded_components cover sidecars {covered}")
    sidecars = {key: (table, new.keys()) for _, table, new in tables.values() for key in new}
    physical = shards | {key: t for _, _, new in tables.values() for key, t in new.items()}
    grouped = {}
    for key, tensor in physical.items():
        name, suffix = split_tensor_key(key)
        require(suffix != URTQ1_WEIGHT, f"{key} reserved internal tensor suffix")
        grouped.setdefault(name, {})[key] = tensor
    require(grouped, "no non-pad physical leaves")
    storage = _storage(q, grouped)
    if storage.keys() != grouped.keys():
        raise ValueError(f"tensor_storage mismatch {storage.keys() ^ grouped.keys()}")
    required = {"pad_tensors"} if pads else set()
    auxiliary = _AUXILIARY_GROUPS.copy()
    build = _MODEL_AUXILIARY.get(cfg.get("model_type"))
    for group in (*(auxiliary_groups or ()), *(build(cfg.get("text_config", cfg)) if build else ())):
        register_auxiliary_group(group, registry=auxiliary)
        require(group.owner in grouped, f"missing auxiliary owner {group.owner}")
    defaults = _leaf_defaults(q)
    leaves = {n: _leaf(n, t, q, grouped[n], sidecars, required, auxiliary.get(n), defaults=defaults)
              for n, t in storage.items()}
    has_urtq1 = any(leaf.quant_format == QUANT_FORMAT_URTQ1 for leaf in leaves.values())
    summary_book = q.get("codebook", NONE_CODEBOOK)
    expected = URTQ1_CODEBOOK if has_urtq1 else NONE_CODEBOOK
    require(summary_book == expected, f"checkpoint requires summary codebook {expected}")
    profile = q["compat_profile"]
    require((QUARTER_TOKEN in required) == (profile == COMPAT_PQX_11),
            "PQX 1.1 requires an effective quarter-rate URTQ1 leaf")
    _cohorts(leaves, required)
    tokens = validate_extended_tokens(q.get("must_understand", []), required, supported_tokens, profile)
    require((MXL1_TOKEN in tokens) == (MXL1_TOKEN in required), f"{MXL1_TOKEN} requires an MXL1 leaf")
    require((MX_TOKEN in tokens) == (MX_TOKEN in required), f"{MX_TOKEN} requires a native MX leaf")
    if tokens & MOE_BOUNDARY_TOKENS or cfg.get("model_type") == "deepseek_v41":
        # A rotated FP8 peer transforms its input or output in each step. The ring code of an embedding contains H_256.
        rotated = [n for n, leaf in leaves.items() if leaf.is_ring_embedding or leaf.rotation["kind"] != "none"]
        require(not rotated, f"a DeepSeek V4.1 artifact permits no Hadamard transform, but these leaves need one: {rotated[:3]}")
    tied = _tied(cfg, hf_config, leaves)
    if release is not None and profile == COMPAT_PQX_11:
        _verify_payloads(release, cfg, locations, tables)
    return CheckpointSpec(profile, q["format_version"], True, tokens, q.get("bits"), leaves,
                          pads, frozenset(physical), bool(tables), q, tied,
                          sidecar_specs=tuple(table for _, table, _ in tables.values()),
                          sidecar_files={prefix: rel for prefix, (rel, _, _) in tables.items()},
                          excluded_components=excluded,
                          sidecar_sha256=sidecar_sha256,
                          key_files={key: path.name for key, (path, _) in locations.items()})
