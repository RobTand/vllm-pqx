"""Read ring embedding descriptors and decode selected rows."""

import re
from dataclasses import dataclass
from functools import cache

from ._runtime import get_ext
from .spec_ext import RING_CODEBOOK, SIDECAR_NGRAM, TILE, _unique, is_pad_key, read_header, require

NGRAM_FORMAT_VERSION = "1"
NGRAM_FORMAT_NAMES = ("pqx_ngram_trellis", "exl3_ngram_trellis")
EMBED_GROUP_DIM = 256
DEDUP_MIN_TOKENS = 16
PLE_MIN_DIM = 16
PLE_MAX_DIM = 256
_TORCH = None


def _get_torch():
    """Import torch on first use, so importing this module stays torch-free."""
    global _TORCH
    if _TORCH is None:
        import torch
        _TORCH = torch
    return _TORCH


def _positive(n):
    return type(n) is int and n > 0


def _check_embed_ring_dims(vocab_size, hidden_size, groups, k):
    require(all(map(_positive, (vocab_size, hidden_size, groups, k)))
            and k <= 8 and groups == -(-hidden_size // EMBED_GROUP_DIM),
            "invalid mul1_ring dimensions or K")


@dataclass(frozen=True)
class EmbedRingSpec:
    vocab_size: int
    hidden_size: int
    groups: int
    k: int

    def __post_init__(self):
        _check_embed_ring_dims(self.vocab_size, self.hidden_size, self.groups, self.k)


def validate_embed_ring_spec(name, trellis_shape, trellis_dtype, signs_shape, signs_dtype,
                             hidden_size, *, tied=False):
    require(not tied, f"{name} mul1_ring lacks a fused GEMM kernel for tied lm_head")
    require(_positive(hidden_size), f"{name} hidden_size")
    groups = -(-hidden_size // EMBED_GROUP_DIM)
    require(signs_dtype == "F16" and all(map(_positive, signs_shape))
            and tuple(signs_shape) == (groups, EMBED_GROUP_DIM), f"{name}.signs")
    require(trellis_dtype == "I16" and len(trellis_shape) == 2 and all(map(_positive, trellis_shape)),
            f"{name}.trellis")
    vocab, width = trellis_shape
    k, remainder = divmod(width - groups, TILE * groups)
    require(not remainder and 1 <= k <= 8, f"{name}.trellis K or width")
    return EmbedRingSpec(vocab, hidden_size, groups, k)


@dataclass(frozen=True)
class PleSidecarSpec:
    prefix: str
    k: int
    row_dim: int
    rows: int
    shard_rows: int
    shard_names: tuple
    num_heads: int
    num_layers: int

    def __post_init__(self):
        require(all(map(_positive, (self.k, self.row_dim, self.rows, self.shard_rows,
                                    self.num_heads, self.num_layers))), "invalid PLE dimensions")
        require(self.k <= 8, "invalid PLE K")
        require(PLE_MIN_DIM <= self.row_dim <= PLE_MAX_DIM and self.row_dim % TILE == 0, "invalid row_dim")
        if self.shard_names != (self.prefix + ".trellis",):
            require(len(self.shard_names) == -(-self.rows // self.shard_rows)
                    and all(key == f"{self.prefix}.shard_{i}.trellis"
                            for i, key in enumerate(self.shard_names)), "invalid PLE shard sequence")

    def check_heads(self, offsets, sizes):
        require(len(offsets) == len(sizes) == self.num_heads, "PLE head count")
        end = 0
        for start, size in zip(offsets, sizes):
            require(type(start) is int and _positive(size) and end <= start <= self.rows - size,
                    "invalid PLE head_offsets or head_vocab_sizes")
            end = start + size


def validate_ple_sidecar_header(metadata, ordered_tensors, *, require_strict_format=False):
    """Use physical order. Check head ranges again when the loader supplies their values."""
    _ = require_strict_format
    require(isinstance(metadata, dict) and all(isinstance(v, str) for v in metadata.values()),
            "invalid __metadata__")
    require(metadata.get("format") in NGRAM_FORMAT_NAMES, "invalid PLE format")
    for key, value in (("version", NGRAM_FORMAT_VERSION), ("codebook", RING_CODEBOOK), ("source", "")):
        require(metadata.get(key) == value, f"invalid PLE {key}")

    def number(key):
        value = metadata.get(key, "")
        require(re.fullmatch("[1-9][0-9]*", value), f"invalid PLE {key}")
        return int(value)

    k, dim, rows, shard_rows = map(number, ("K", "row_dim", "rows", "shard_rows"))
    table = ordered_tensors if isinstance(ordered_tensors, dict) else _unique(list(ordered_tensors))
    positions = [i for i, name in enumerate(table) if name.endswith(".trellis")]
    require(positions and positions[-1] - positions[0] + 1 == len(positions), "PLE shards must be adjacent")
    names = tuple(name for name in table if name.endswith(".trellis"))
    prefix = re.sub(r"(?:\.shard_[0-9]+)?\.trellis$", "", names[0])
    keys = [prefix + "." + suffix for suffix in
            ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers")]
    require(table.keys() == {*names, *keys}, "unexpected or missing PLE companion tensors")

    def shape(key, tag, rank):
        desc = table[key]
        require(isinstance(desc, dict) and desc.get("dtype") == tag, f"{key} dtype")
        dims = desc.get("shape")
        require(isinstance(dims, (list, tuple)) and len(dims) == rank and all(map(_positive, dims)),
                f"{key} shape")
        return tuple(dims)

    bias, offsets, sizes, multipliers = keys
    heads, width = shape(bias, "F16", 2)
    require(width == dim and shape(offsets, "I64", 1) == shape(sizes, "I64", 1) == (heads,),
            "PLE head dimensions")
    layers, = shape(multipliers, "I64", 1)
    spec = PleSidecarSpec(prefix, k, dim, rows, shard_rows, names, heads, layers)
    for i, key in enumerate(names):
        count = rows if len(names) == 1 else min(shard_rows, rows - i * shard_rows)
        require(shape(key, "I16", 2) == (count, 1 + dim * k // TILE), f"{key} shape")
    if "values" in table[offsets] or "values" in table[sizes]:
        spec.check_heads(table[offsets].get("values", ()), table[sizes].get("values", ()))
    return spec


def inspect_ple_sidecar_with_tensors(path, *, require_strict_format=False) -> tuple[PleSidecarSpec, dict]:
    """path may be an open binary file at its start. It is closed."""
    with path if hasattr(path, "readinto") else open(path, "rb", buffering=0) as file:
        metadata, tensors, _ = read_header(file)
    require(not any(map(is_pad_key, tensors)), "pad tensors forbidden in PLE sidecar")
    spec = validate_ple_sidecar_header(metadata, tensors, require_strict_format=require_strict_format)
    return spec, tensors


def inspect_ple_sidecar(path, *, require_strict_format=False):
    return inspect_ple_sidecar_with_tensors(path, require_strict_format=require_strict_format)[0]


def _decode(packed, k, heads, aux, dim, rotate, dtype, dequant, *, validate_heads=True):
    torch = _get_torch()
    require(packed.ndim == 2 and packed.size(1) == 1 + dim * k // TILE and packed.dtype == torch.int16,
            "invalid packed rows")
    require(aux.ndim == 2 and aux.size(1) == dim and aux.size(0) > 0 and aux.dtype == torch.half,
            "invalid signs or head_bias")
    require(max(packed.size(0), aux.size(0)) < 2**31, "ngram_dequant exceeds native index limits")
    require(dtype in (torch.half, torch.bfloat16, torch.float32), "invalid ring output dtype")
    if heads is not None:
        require(heads.shape == (packed.size(0),) and heads.dtype in (torch.int, torch.long)
                and heads.device == packed.device and not heads.is_neg(), "invalid head_ids")
        if validate_heads:
            if heads.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("PLE head_ids validation synchronizes the device and cannot run inside CUDA "
                                   "graph capture; check the ids outside capture and pass validate_heads=False")
            require(((heads >= 0) & (heads < aux.size(0))).all(), "head_ids out of range")
        heads = heads.int().contiguous()
    for t in (packed, aux):
        require(t.device == packed.device and t.is_contiguous() and not t.is_neg(),
                "ring tensors must be contiguous and on one device")
    if dequant is None:
        require(packed.is_cuda, "ngram_dequant requires CUDA")
        dequant = get_ext().ngram_dequant
    out = packed.new_empty((packed.size(0), dim), dtype=torch.float if dtype == torch.float else torch.half)
    dequant(packed, k, heads, aux, out, rotate)
    return out.to(dtype)


def _embedding_forward(trellis, signs, input_, hidden, k, dtype, dequant):
    torch = _get_torch()
    require(trellis.ndim == 2 and signs.ndim == 2, "invalid mul1_ring tensor rank")
    groups = signs.size(0)
    _check_embed_ring_dims(trellis.size(0), hidden, groups, k)
    require(trellis.size(1) == groups * (1 + TILE * k), "invalid mul1_ring trellis width")
    ids, inverse = input_.reshape(-1), None
    if ids.numel() > DEDUP_MIN_TOKENS and not (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        ids, inverse = torch.unique(ids, return_inverse=True)
    rows = trellis.index_select(0, ids)
    rings = rows.reshape(ids.numel() * groups, 1 + TILE * k)
    result = _decode(rings, k, None, signs, EMBED_GROUP_DIM, True, dtype, dequant)
    result = result.reshape(ids.numel(), groups * EMBED_GROUP_DIM)[:, :hidden]
    if inverse is not None:
        result = result.index_select(0, inverse)
    return result.reshape(*input_.shape, hidden)


class PleRingAdapter:
    def __init__(self, spec, head_bias, head_offsets, head_vocab_sizes, layer_multipliers):
        torch = _get_torch()
        require(isinstance(spec, PleSidecarSpec), "expected PleSidecarSpec")
        require(head_bias.dtype == torch.half and head_bias.shape == (spec.num_heads, spec.row_dim),
                "invalid head_bias")
        for t, count in ((head_offsets, spec.num_heads), (head_vocab_sizes, spec.num_heads),
                         (layer_multipliers, spec.num_layers)):
            require(t.dtype == torch.long and t.shape == (count,), "invalid PLE index vector")
        spec.check_heads(head_offsets.tolist(), head_vocab_sizes.tolist())
        self.spec, self.head_bias = spec, head_bias.contiguous()
        self.head_offsets, self.head_vocab_sizes = head_offsets, head_vocab_sizes
        self.layer_multipliers = layer_multipliers

    def resolve_row_shards(self, row_ids):
        """Return (tensor name, local row) pairs in request order, including duplicates."""
        spec = self.spec
        width = spec.rows if len(spec.shard_names) == 1 else spec.shard_rows
        pairs = []
        for row in row_ids.tolist() if hasattr(row_ids, "tolist") else row_ids:
            require(type(row) is int and 0 <= row < spec.rows, "PLE row out of range")
            i, local = divmod(row, width)
            pairs.append((spec.shard_names[i], local))
        return pairs

    def decode_rows(self, packed_rows, head_ids=None, *, ext=None, out_dtype=None, validate_heads=True):
        """validate_heads=False skips the synchronizing range check; pass it only for ids checked before."""
        return _decode(packed_rows, self.spec.k, head_ids, self.head_bias, self.spec.row_dim, False,
                       out_dtype or self.head_bias.dtype, None if ext is None else ext.ngram_dequant,
                       validate_heads=validate_heads)


class PqxRingEmbeddingMethod:
    requires_device_loading = False

    def __init__(self, spec, *, ext=None, on_load=None):
        self.on_load = on_load
        require(isinstance(spec, EmbedRingSpec), "expected EmbedRingSpec")
        self.spec, self.ext = spec, ext
        self._dequant = None if ext is None else getattr(ext, "ngram_dequant", None)

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **attrs):
        torch = _get_torch()
        s = self.spec
        require(input_size == input_size_per_partition == s.hidden_size, "ring hidden_size")
        require(getattr(layer, "org_vocab_size", s.vocab_size) == s.vocab_size, "ring vocab_size")
        count = layer.num_embeddings_per_partition
        shard = getattr(layer, "shard_indices", None)
        start = shard.org_vocab_start_index if shard else getattr(layer, "vocab_start_index", 0)
        end = shard.org_vocab_end_index if shard else min(start + count, s.vocab_size)
        require(0 <= start <= end <= s.vocab_size and end - start <= count
                and list(output_partition_sizes) == [count], "invalid vocabulary partition")
        self.params_dtype, self._loaded = params_dtype, set()

        def register(name, shape, dtype):
            def load(param, tensor):
                full = (s.vocab_size, shape[1]) if name == "trellis" else shape
                require(name not in self._loaded and tensor.shape == full and tensor.dtype == dtype
                        and not tensor.is_neg(), f"invalid or duplicate {name}")
                held = param
                if name == "trellis":
                    held, tensor = param[:end - start], tensor[start:end]
                    param[end - start:].zero_()
                held.copy_(tensor)
                if self.on_load:
                    self.on_load(name, held)
                self._loaded.add(name)

            param = torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            param.weight_loader = load
            layer.register_parameter(name, param)

        register("trellis", (count, s.groups * (1 + TILE * s.k)), torch.int16)
        register("signs", (s.groups, EMBED_GROUP_DIM), torch.half)

    def process_weights_after_loading(self, layer):
        missing = {"trellis", "signs"} - self._loaded
        require(not missing, f"missing ring tensors {sorted(missing)}")
        self._dequant = None if self.ext is None else self.ext.ngram_dequant

    def embedding(self, layer, input_):
        return _embedding_forward(layer.trellis, layer.signs, input_, self.spec.hidden_size, self.spec.k,
                                  self.params_dtype, self._dequant)

    apply = embedding

    def tie_weights(self, layer, embed_tokens):
        raise ValueError("mul1_ring lacks a fused GEMM kernel for tied lm_head")


@cache
def _embedding_type():
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    class RingEmbedding(PqxRingEmbeddingMethod, QuantizeMethodBase):
        def embedding(self, layer, input_):
            if self.ext is not None:
                return super().embedding(layer, input_)
            return _get_torch().ops.vllm.pqx_ring_embedding(input_, layer.trellis, layer.signs,
                                                     self.spec.hidden_size, self.spec.k, self.params_dtype)

        apply = embedding

    return RingEmbedding


def make_ring_embedding_method(spec, *, ext=None, on_load=None):
    return _embedding_type()(spec, ext=ext, on_load=on_load)
