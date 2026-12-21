"""PQX routed experts for vLLM. The router supplies global expert IDs."""

import math
import os
import re
import struct

import torch
from torch import nn
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.utils import set_weight_attrs

from . import ops
from ._runtime import env_with_fallback, recommend_moe_backend
from .runtime_contract import (SHARED_SLAB_BYTES as _MOE_SLAB_BYTES, SLAB_ALIGNMENT as _MOE_SLAB_ALIGN,
                               aligned_slab_slot, moe_slab_capacity)
from .spec_ext import (UTQ1_WEIGHT, DEFAULT_TRELLIS_ROTATION, PAD_TO, QUANT_FORMAT_UTQ1, QUANT_FORMAT_EXL3,
                       QUANT_FORMAT_MUL1, QUANT_FORMAT_RTQ1, TILE, require)
from .tp_spans import require_tp

# Both native MoE kernels implement tanh-approximate GELU (not exact erf GELU).
_ACTIVATIONS = {"silu": (0, "silu", True), "gelu_tanh": (1, "gelu", True),
                "relu2_no_mul": (2, "relu2", False)}
_PLANES = ("trellis", "suh", "svh")
_ROLE_ALIASES = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
_ROTATION_CODES = {"none": 0, "in_only": 1, "out_only": 2, "in_out": 3}
_PQX_EXPERT_SUFFIXES = frozenset((*ops.WIRE_DTYPES, "ext.trellis"))
_INPUT_DTYPES = (torch.half, torch.bfloat16)
MTILE_T1, MTILE_T2, FUSED_ROWS = 16, 32, 256
_OFF = ("0", "false", "no", "off")
_F16_MIN, _F16_MAX = torch.finfo(torch.float16).tiny, torch.finfo(torch.float16).max


def _local_id(layer, expert_id):
    mapper = getattr(layer, "_map_global_expert_id_to_local_expert_id", None)
    return mapper(expert_id) if mapper is not None else expert_id


def _has_pqx_suffix(name):
    return any(name == suffix or name.endswith("." + suffix) for suffix in _PQX_EXPERT_SUFFIXES)


def _keep(layer, name, tensor):
    layer.register_buffer("_pqx_moe_" + name, tensor, persistent=False)
    return tensor


class _MoESlabArena:
    """Carve 256 B aligned expert planes from a few device slabs instead of one tensor per plane.

    A shared slab holds at most _MOE_SLAB_BYTES. A larger plane gets its own slab of its exact size,
    and the open shared slab stays open for the planes that follow. The last shared slab holds only
    the planned remainder of the shared planes. The layer keeps each slab as a non-persistent buffer."""

    def __init__(self, layer, sizes):
        """sizes: the aligned byte size of each plane the loaders will request."""
        self.layer, self.count, self.slab, self.offset, self.end = layer, 0, None, 0, 0
        self.remaining = sum(n for n in sizes if n <= _MOE_SLAB_BYTES)

    def _new_slab(self, cap, device):
        slab = torch.empty(cap + _MOE_SLAB_ALIGN, dtype=torch.uint8, device=device)
        self.layer.register_buffer(f"_pqx_moe_slab_{self.count}", slab, persistent=False)
        self.count += 1
        return slab, -slab.data_ptr() % _MOE_SLAB_ALIGN

    def __call__(self, shape, dtype, device):
        nbytes = math.prod(shape) * dtype.itemsize
        need = aligned_slab_slot(nbytes)
        if need > _MOE_SLAB_BYTES:
            slab, start = self._new_slab(need, device)
        else:
            if self.slab is None or self.slab.device != device or self.offset + need > self.end:
                cap = moe_slab_capacity(self.remaining, need, _MOE_SLAB_BYTES)
                self.slab, self.offset = self._new_slab(cap, device)
                self.end = self.offset + cap
            slab, start = self.slab, self.offset
            self.offset += need
            self.remaining -= need
        return slab[start:start + nbytes].view(dtype).view(shape)


def _encode_rdna_rate(k):
    """rdna_moe K for a mul1 codebook: integer rates 1..8 as is, 1.5, 2.5 and 3.5 as 16 + int(k), else None."""
    if k in (1.5, 2.5, 3.5):
        return 16 + int(k)
    return int(k) if k == int(k) and 1 <= k <= 8 else None


def _half(t):
    """Return t as contiguous FP16 without a lazy negation bit. Copy only when needed."""
    if t.dtype != torch.half:
        t = t.half()
    elif t.is_neg():
        t = t.resolve_neg()
    return t if t.is_contiguous() else t.contiguous()


def _swiglu_limit(prefix, value):
    """Return a swiglu_limit as the FP16-representable float act_limit of the native kernels, or refuse it.

    Outside CUDA graph capture, when VLLM_PQX_MOE_FUSED is not "off" and pqx_ext exports pqx_moe_swiglu_clamp and
    exl3_gemm, PqxMoEMethod routes clamped layers through the split exact pre-SiLU path:
    silu(min(g, limit)) * clamp(u, -limit, limit). Inside capture (under "auto"), under VLLM_PQX_MOE_FUSED="off",
    or on extensions without those symbols, all four monolithic native MoE kernels (exl3_moe_coop, rdna_moe,
    MixedRateMoEPlan/OptionBMoePlan, and exl3_moe prefill) still enforce clamping via their post-SiLU clamp
    min(silu(g), limit) * clamp(u, -limit, limit). Because rdna_moe and exl3_moe prefill cast act_limit to FP16,
    requiring a normal finite positive FP16 value ensures no kernel silently underflows act_limit to 0 (disabling
    clamping) or overflows it to inf, and keeps thresholds identical across all paths.

    Pre-SiLU vs post-SiLU: for g <= limit the two agree exactly; for g > limit,
    0 <= min(silu(g), limit) - silu(min(g, limit)) <= limit / (1 + exp(limit)) (at limit=10.0, <= 4.54e-4 on the
    gate, which can move gate * up by 1 BF16 ULP, e.g. 99.0 vs 98.5 at g=20, u=9.875; larger at small limits)."""
    if type(value) not in (int, float):
        raise ValueError(f"{prefix} invalid swiglu_limit {value!r}")
    try:
        f16 = struct.unpack("<e", struct.pack("<e", value))[0]
    except OverflowError:
        f16 = math.nan
    if not _F16_MIN <= f16 <= _F16_MAX:
        raise ValueError(f"{prefix} invalid swiglu_limit {value!r}")
    return f16


def _is_capturing(x=None):
    if x is not None and x.is_cuda:
        return ops._capturing(x)
    return ((x is not None and ops._capturing(x))
            or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()))


def _outside_capture(message="PQX MoE plan creation requires execution outside CUDA graph capture", x=None):
    if _is_capturing(x):
        raise RuntimeError(message)


def _native_2d_ok(t):
    rows, cols = t.shape
    return (not t.is_neg() and not t.is_conj() and (not t.numel() or t.data_ptr() % t.element_size() == 0)
            and (cols <= 1 or t.stride(1) == 1) and (rows <= 1 or t.stride(0) >= cols))


def _atoi_nonzero(raw):
    match = re.match(r"\s*([+-]?\d+)", raw)
    return bool(match and int(match.group(1)) != 0)


def _int8_gemv_enabled():
    """True when EXL3_INT8_GEMV or PQX_INT8_GEMV enables the int8-activation exl3_gemm path."""
    return (_atoi_nonzero(os.environ.get("EXL3_INT8_GEMV", "0"))
            or _atoi_nonzero(os.environ.get("PQX_INT8_GEMV", "0")))


class PqxMoEMethod(FusedMoEMethodBase):
    is_monolithic = supports_eplb = False
    supports_swiglu_limit = True

    def __init__(self, moe, expert_leaves, *, prefix="", config=None, mixed_moe_ext=None):
        super().__init__(moe)
        self.prefix, self.config, self.mixed_moe_ext = prefix, config, mixed_moe_ext
        self.leaves, self.shards = expert_leaves, {}
        self._utq1 = any(s.quant_format == QUANT_FORMAT_UTQ1 for s in expert_leaves.values())
        self._utq_pool = (config._utq_pool if config else ops.Utq1WorkspacePool()) if self._utq1 else None
        self.global_num_experts, self.local_num_experts = moe.num_experts, moe.num_local_experts
        self.topk = moe.experts_per_token
        if not (int(not self._utq1) <= self.local_num_experts <= self.global_num_experts
                and self.global_num_experts > 0 and 1 <= self.topk <= 32):
            raise ValueError(f"{prefix} invalid expert count or topk (PQX gather supports 1..32)")
        activation = getattr(moe.activation, "value", moe.activation)
        if activation not in _ACTIVATIONS:
            raise NotImplementedError(f"{prefix} unsupported activation {activation}")
        self.act_id, self.act_name, self.gated = _ACTIVATIONS[activation]
        self._native_activation = activation
        self.bsz_max = min(32, 256 // self.topk)
        self._ready, self.rdna_bsz_max = False, 0

    def get_fused_moe_quant_config(self, layer):
        return None

    def bind(self, layer):
        """Check the full expert group before the config claims any leaves."""
        limits = {}
        for owner in (layer, self.moe, getattr(self.moe, "moe_parallel_config", None)):
            for key in ("has_bias", "apply_router_weight_on_input", "enable_eplb"):
                if getattr(owner, key, False):
                    raise NotImplementedError(f"{self.prefix} unsupported {key}")
            for key in ("swiglu_alpha", "swiglu_beta"):
                if getattr(owner, key, None) is not None:
                    raise NotImplementedError(f"{self.prefix} unsupported {key}")
            if (value := getattr(owner, "swiglu_limit", None)) is not None:
                limits[value] = ops.moe_swiglu_limit(value) if self._utq1 else _swiglu_limit(self.prefix, value)
        if len(limits) > 1:
            raise ValueError(f"{self.prefix} conflicting swiglu_limit")
        if (any(limits.values()) if self._utq1 else limits) and not (self.act_name == "silu" and self.gated):
            raise NotImplementedError(f"{self.prefix} swiglu_limit requires silu activation")
        self.swiglu_limit = next(iter(limits.values()), None)
        self.act_limit = self.swiglu_limit or 0.0
        up = getattr(layer, "ckpt_up_proj_name", "up_proj" if self.gated else None)
        if self.gated != (up is not None) or self.gated != self.moe.is_act_and_mul:
            raise ValueError(f"{self.prefix} activation and up projection disagree")
        roles = {"w1": getattr(layer, "ckpt_gate_proj_name", "gate_proj"),
                 "w2": getattr(layer, "ckpt_down_proj_name", "down_proj")}
        if self.gated:
            roles["w3"] = up
        aliases = {r: {p, r, _ROLE_ALIASES[r]} if self._utq1 else {p} for r, p in roles.items()}
        require(sum(map(len, aliases.values())) == len(set().union(*aliases.values())),
                f"{self.prefix} ambiguous expert role names")
        shards, rates = {}, []
        for e in range(self.global_num_experts):
            for role, proj in roles.items():
                name = f"{self.prefix}.{e}.{proj}"
                hits = [self.leaves[n] for part in sorted(aliases[role])
                        if (n := f"{self.prefix}.{e}.{part}") in self.leaves]
                require(len(hits) <= 1, f"{name} duplicate expert role aliases")
                if not hits:
                    raise ValueError(f"missing expert leaf {name}")
                s, = hits
                if s.has_bias:
                    raise NotImplementedError(f"{name} expert bias")
                if self._utq1:
                    require(not s.is_ring_embedding and (s.quant_format == QUANT_FORMAT_UTQ1
                            or s.has_mul1 and s.quant_format in (QUANT_FORMAT_MUL1, QUANT_FORMAT_EXL3, QUANT_FORMAT_RTQ1)),
                            f"{name} unsupported UTQ1 expert codec")
                elif (s.is_ring_embedding or not s.has_mul1 or s.rotation != DEFAULT_TRELLIS_ROTATION
                      or s.quant_format not in (QUANT_FORMAT_MUL1, QUANT_FORMAT_EXL3)):
                    raise ValueError(f"{name} expected a mul1 expert projection")
                shards[role, e] = s, ops.wire_kinds(s, allow_extended_half=self._utq1, utq_moe=self._utq1)
            gu = shards["w1", e][0].bits_per_weight
            if self.gated and gu != shards["w3", e][0].bits_per_weight:
                if not self._utq1:
                    raise ValueError(f"{self.prefix}.{e} K_gate != K_up")
                if self.config:
                    require("split_gate_up_k" in self.config.checkpoint.must_understand,
                            f"{self.prefix}.{e} undeclared split_gate_up_k")
            rates.append((round(2 * gu), round(2 * shards["w2", e][0].bits_per_weight)))
        if len(shards) != len(self.leaves) or len(set(roles.values())) != len(roles):
            raise ValueError(f"{self.prefix} unexpected expert projections")
        self.is_mixed = len(set(rates)) > 1
        if self._utq1:
            mixed_roles = any(len({shards[r, e][0].bits_per_weight for e in range(self.global_num_experts)}) > 1
                              for r in roles)
            if self.config and mixed_roles:
                require("per_expert_mixed_k" in self.config.checkpoint.must_understand,
                        f"{self.prefix} undeclared per_expert_mixed_k")
        elif self.is_mixed:
            if self.config and "per_expert_mixed_k" not in self.config.checkpoint.must_understand:
                raise ValueError(f"{self.prefix} undeclared per_expert_mixed_k")
            if self.mixed_moe_ext is None:
                self.mixed_moe_ext = ops.get_mixed_moe_ext()
        self.roles, self.shards, self.rates = roles, shards, rates
        self._proj_by_len = tuple(sorted(((proj, role) for role, projs in aliases.items() for proj in projs),
                                         key=lambda item: (-len(item[0]), item[0])))

    def _capture_hint(self):
        limit = self.decode_max_b if self.is_mixed else self.bsz_max
        extra = (f", raise PQX_MOE_MAX_B up to {self.bsz_max},"
                 if self.is_mixed and limit < self.bsz_max else "")
        return limit, f"pass --max-cudagraph-capture-size {limit}{extra} or --enforce-eager"

    def _check_capture_limit(self):
        try:
            from vllm.config import get_current_vllm_config_or_none
        except ImportError:
            return
        cfg = get_current_vllm_config_or_none()
        if cfg is None or getattr(getattr(cfg, "model_config", None), "enforce_eager", False):
            return
        cc = getattr(cfg, "compilation_config", None)
        if cc is None:
            return
        mode = getattr(cc, "cudagraph_mode", None)
        if mode is None or getattr(mode, "name", None) == "NONE" or getattr(mode, "value", mode) == 0:
            return
        sizes = getattr(cc, "cudagraph_capture_sizes", None)
        peak = max(sizes, default=0) if sizes is not None else getattr(cc, "max_cudagraph_capture_size", None)
        limit, hint = self._capture_hint()
        if peak is not None and peak > limit:
            raise ValueError(f"{self.prefix} CUDA graph capture size {peak} exceeds PQX MoE decode limit {limit}; {hint}")

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition,
                       params_dtype, **extra_weight_attrs):
        size, rank = getattr(self.moe, "tp_size", 1), getattr(self.moe, "tp_rank", 0)
        require_tp(rank, size)
        if not self.shards:
            self.bind(layer)
        if self.is_mixed and not self._utq1:
            self.decode_max_b = int(env_with_fallback("PQX_MOE_MAX_B", "EXL3_MOE_OPTIONB_MAX_B", "8"))
            if not 1 <= self.decode_max_b <= self.bsz_max:
                raise ValueError(f"PQX_MOE_MAX_B must be in 1..{self.bsz_max}")
        if not self._utq1:
            self._check_capture_limit()
        self._params_dtype = params_dtype
        width = intermediate_size_per_partition
        if num_experts != self.local_num_experts or type(width) is not int or width <= 0:
            raise ValueError(f"{self.prefix} invalid local expert count or TP partition")
        if hidden_size <= 0 or hidden_size % 4:
            raise ValueError(f"{self.prefix} hidden_size must be a positive multiple of 4")
        self.first = rank * width
        if (size > 1 and width % PAD_TO
                and any(s.quant_format != QUANT_FORMAT_UTQ1 for s, _ in self.shards.values())):
            raise ValueError(f"{self.prefix} MoE TP split needs block_size={PAD_TO} alignment for intermediate "
                             f"dim={width * size} (first={self.first} width={width} tp_size={size}). "
                             f"Pick a smaller tp_size or keep intermediate_size per rank divisible by {PAD_TO}")
        self.hidden_size, self.hi = hidden_size, ops.pad_128(hidden_size)
        self.inter_logical, self.inter = width, ops.pad_128(width)
        params = {}
        for (role, _), (s, kinds) in self.shards.items():
            full = (width * size, hidden_size) if role == "w2" else (hidden_size, width * size)
            utq = s.quant_format == QUANT_FORMAT_UTQ1
            expected = full if utq else tuple(map(ops.pad_128, full))
            if ((s.in_pad, s.out_pad) != expected or (s.logical_shape and tuple(s.logical_shape) != full)):
                raise ValueError(f"{s.name} shape does not match {full}")
            if utq:
                require(all(n % TILE == 0 for n in (hidden_size, width, self.first)),
                        f"{s.name} utq1_unaligned_shard")
            group = "w2" if role == "w2" else "w13"
            for kind in kinds:
                params[group, kind] = ops.WIRE_DTYPES[kind]
        self._expert_map = self._read_expert_map(layer)
        layer._pqx_ready = False
        self.loaded, self._plane_views = set(), {}
        role_order = ("w1", "w3", "w2") if self.gated else ("w1", "w2")
        self._active_experts = tuple(e for i, e in sorted((i, e) for e, i in enumerate(self._expert_map) if i != -1))
        self._ordered_roles = tuple((r, e) for e in self._active_experts for r in role_order)
        self._expected = {(role, norm, self._expert_map[e]) for role, e in self._ordered_roles
                          for norm in self.shards[role, e][1].values()}
        self._arena = _MoESlabArena(layer, (
            aligned_slab_slot(math.prod(self._plane_shape(role, plane, e)) * ops.WIRE_DTYPES[plane].itemsize)
            for role, e in self._ordered_roles for plane in _PLANES))
        for (group, kind), dtype in params.items():
            param = nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": self._loader(layer, group, kind)})
            layer.register_parameter(f"{group}_{kind}", param)
        self._wrap_load_weights(layer)

    def _wrap_load_weights(self, layer):
        """Wrap RoutedExperts.load_weights so 3D per-expert trellis tensors are never misclassified as fused."""
        orig = layer.__dict__.get("_pqx_orig_load_weights")
        if orig is None:
            orig = getattr(layer, "load_weights", None)
            if not callable(orig):
                return
            layer._pqx_orig_load_weights = orig
        layer.load_weights = self._make_load_weights(layer, orig)

    def _parse_expert_weight(self, expert_name):
        clean = expert_name.replace(".base_layer.", ".")
        expert_str, sep, rest = clean.partition(".")
        if (sep and expert_str.isascii() and expert_str.isdigit()
                and (expert_str == "0" or not expert_str.startswith("0"))):
            for proj, role in self._proj_by_len:
                prefix = proj + "."
                if rest.startswith(prefix):
                    suffix = rest[len(prefix):]
                    if suffix in _PQX_EXPERT_SUFFIXES:
                        e = int(expert_str)
                        entry = self.shards.get((role, e))
                        if self._utq1 and entry and entry[0].name.rsplit(".", 1)[-1] != proj:
                            raise ValueError(f"{self.prefix} unexpected expert role name {expert_name!r}")
                        return e, role, suffix
                    break
        if _has_pqx_suffix(clean):
            raise ValueError(f"{self.prefix} unexpected PQX expert weight {expert_name!r}")
        return None

    def _make_load_weights(self, layer, orig_load_weights):
        def load_weights(weights):
            layer_name = getattr(layer, "layer_name", "") or self.prefix
            redirect = getattr(layer, "shared_expert_online_loader", None)
            for expert_name, loaded_weight in weights:
                parsed = self._parse_expert_weight(expert_name)
                if parsed is None:
                    yield from orig_load_weights(((expert_name, loaded_weight),))
                    continue
                expert_id, shard_id, suffix = parsed
                entry = self.shards.get((shard_id, expert_id))
                if entry is None:
                    raise ValueError(f"{self.prefix} invalid expert_id {expert_id}")
                s, kinds = entry
                if suffix == "ext.trellis":
                    if s.trellis_suffix != "ext.trellis":
                        raise ValueError(f"{s.name} unexpected {suffix} shard")
                    kind = UTQ1_WEIGHT if s.quant_format == QUANT_FORMAT_UTQ1 else "trellis"
                else:
                    kind = suffix
                if kind not in kinds:
                    raise ValueError(f"{s.name} unexpected {suffix} shard")
                group = "w2" if shard_id == "w2" else "w13"
                param_name = f"{group}_{kind}"
                if redirect is not None:
                    param_name = redirect.redirect_param_name(param_name, shard_id, expert_id)
                param = getattr(layer, param_name, None)
                if param is None:
                    raise AttributeError(
                        f"Layer {layer_name} has no parameter {param_name!r} "
                        f"for checkpoint weight {expert_name!r}"
                    )
                weight_name = f"{layer_name}.{param_name}" if layer_name else param_name
                if param.weight_loader(param=param, loaded_weight=loaded_weight, weight_name=weight_name,
                                       shard_id=shard_id, expert_id=expert_id, return_success=True):
                    yield param_name

        return load_weights

    def _read_expert_map(self, layer):
        g2l = tuple(_local_id(layer, e) for e in range(self.global_num_experts))
        if (any(isinstance(i, bool) or not isinstance(i, int) for i in g2l)
                or sorted(i for i in g2l if i != -1) != list(range(self.local_num_experts))):
            raise ValueError(f"{self.prefix} invalid global to local expert map")
        return g2l

    def _plane_shape(self, role, plane, expert):
        """Local (TP-sliced) shape of one normalized expert plane."""
        s = self.shards[role, expert][0]
        inter, hi = (self.inter_logical, self.hidden_size) if s.quant_format == QUANT_FORMAT_UTQ1 else (self.inter, self.hi)
        d, n = (inter, hi) if role == "w2" else (hi, inter)
        if plane == "trellis":
            return d // TILE, n // TILE, int(TILE * s.bits_per_weight)
        return (d,) if plane == "suh" else (n,)

    def _utq1_load_planes(self, device):
        # Plan and load in local-ID, gate/up/down, trellis/su/sv order, regardless of shard arrival order.
        for role, e in self._ordered_roles:
            s, _ = self.shards[role, e]
            local = self._expert_map[e]
            for plane in _PLANES:
                dtype = torch.bfloat16 if plane != "trellis" and s.rotation["scale_dtype"] == "bf16" else ops.WIRE_DTYPES[plane]
                self._plane_views[role, plane, local] = self._arena(self._plane_shape(role, plane, e), dtype, device)

    def _loader(self, layer, group, kind):
        def weight_loader(param, loaded_weight, weight_name="", shard_id=None, expert_id=None, return_success=False):
            if type(expert_id) is not int or not 0 <= expert_id < self.global_num_experts:
                raise ValueError(f"{self.prefix} invalid expert_id {expert_id}")
            local = self._expert_map[expert_id]
            if _local_id(layer, expert_id) != local:
                raise ValueError(f"{self.prefix} global to local expert map changed during loading")
            if local == -1:
                return False
            if (not 0 <= local < self.local_num_experts or shard_id not in self.roles
                    or (group == "w2") != (shard_id == "w2")):
                raise ValueError(f"{self.prefix} invalid {group} shard {shard_id} for expert {expert_id}")
            s, kinds = self.shards[shard_id, expert_id]
            if kind not in kinds:
                raise ValueError(f"{s.name} unexpected {kind} shard")
            norm = kinds[kind]
            key = shard_id, norm, local
            if key in self.loaded:
                raise ValueError(f"{s.name} duplicate {kind} shard")
            if kind == "mul1":
                ops.validate_mul1(loaded_weight, s.name)
            elif kind == "utq1":
                ops.validate_utq1_marker(loaded_weight, s.name)
            else:
                dim = 0 if group == "w2" else 1
                size = self.inter_logical if s.quant_format == QUANT_FORMAT_UTQ1 else self.inter
                alloc = self._arena
                if self._utq1:
                    if not self._plane_views:
                        self._utq1_load_planes(param.device)
                    slot = self._plane_views[key]
                    def alloc(shape, dtype, device):
                        require(slot.shape == shape and slot.dtype == dtype and slot.device == device,
                                f"{s.name} unexpected expert plane storage")
                        return slot
                t = ops.load_shard(param, loaded_weight, s, kind, norm, dim, ((self.first, self.first + size),),
                                   alloc=alloc)
            if self.config:
                self.config._record_shard(s, kind, f"{self.prefix}.{group}_{kind}", shard_id)
            if kind not in ("mul1", "utq1"):
                # A plain attribute: the slab buffer owns the storage, so state_dict and named_buffers skip it.
                self._plane_views[key] = t
                setattr(layer, f"_pqx_moe_{shard_id}_{norm}_{local}", t)
            self.loaded.add(key)
            return True if return_success else None
        return weight_loader

    def process_weights_after_loading(self, layer):
        self._ready = layer._pqx_ready = False
        layer._pqx_routes = ()
        self.moe_backend, self.rdna_bsz_max = None, 0
        self._rdna_args = self._rdna_fn = self._rdna_codes = self._prep_bufs = None
        self._moe_prep_fn = self._moe_swiglu_fn = self._moe_reduce_fn = self._gemm_fn = None
        self._split_swiglu_ok = False
        mode = ops.moe_fused_mode()
        local = range(self.local_num_experts)
        missing = self._expected - self.loaded
        if missing:
            raise ValueError(f"{self.prefix} missing {len(missing)} expert shards including {min(missing)}")
        if self.config:
            self.config.verify_complete_consumption()
        g2l = self._read_expert_map(layer)
        if g2l != self._expert_map:
            raise ValueError(f"{self.prefix} global to local expert map changed after create_weights")
        if self._utq1:
            self._bind_utq1_plan(layer, g2l)
            self._ready = layer._pqx_ready = True
            return
        try:
            ext = self.mixed_moe_ext if self.is_mixed else ops.get_ext()
        except ImportError:
            ext = None
        self.moe_backend = recommend_moe_backend(self.is_mixed, ext=ext)
        if self.is_mixed:
            _outside_capture()
        device = self._device = layer.w2_trellis.device
        self._g2l = _keep(layer, "g2l", torch.tensor(g2l, dtype=torch.long, device=device))
        self._is_identity_g2l = g2l == tuple(range(self.global_num_experts))
        self._neg1 = _keep(layer, "neg1", torch.tensor(-1, dtype=torch.long, device=device))
        self._prep(layer, device, mode)
        rates = [rate for i, rate in sorted(zip(g2l, self.rates)) if i != -1]
        tables = {}
        for role in self.roles:
            for kind in _PLANES:
                views = [self._plane_views[role, kind, i] for i in local]
                if any(t.device != device for t in views):
                    raise ValueError(f"{self.prefix} {role}_{kind} must be on {device}")
                tables[role, kind] = torch.tensor([t.data_ptr() for t in views], dtype=torch.long, device=device)
        order = ("w1", "w3" if self.gated else "w1", "w2")
        self.ptrs = {f"{p}_{k}": _keep(layer, f"{p}_{k}", tables[r, k])
                     for p, r in zip("gud", order) for k in _PLANES}
        self._ptr_tuple = tuple(self.ptrs.values())
        self._prefill = _SingleSortPrefill(self, device, rates)
        if self.is_mixed:
            self._mixed_plan(layer, device, rates)
        else:
            self.k_gu, self.k_d = (k / 2 for k in rates[0])
            ext = ext or ops.get_ext()
            self._coop_fn = ext.exl3_moe_coop
            rdna = self._select_rdna(ext) if self.moe_backend == "rdna_moe" else None
            self._prepare_coop(layer, device, ext, rdna=rdna)
        layer._pqx_routes = tuple(
            ("mul1" if self.shards[role, e][0].quant_format == QUANT_FORMAT_EXL3 else self.shards[role, e][0].quant_format,
             "native")
            for role, e in self._ordered_roles
        )
        self._ready = layer._pqx_ready = True

    def _bind_utq1_plan(self, layer, g2l):
        require(not getattr(layer, "_pqx_utq1_plans", ()), f"{self.prefix} UTQ1 requires a fresh layer binding")
        _outside_capture()
        param = next(p for name, p in layer.named_parameters(recurse=False)
                     if name.endswith(("_utq1_trellis", "_trellis")))
        device = self._device = param.device
        ops.get_utq_ext(device)
        self._utq_handle = None
        layer._pqx_utq1_workspace = self._utq_pool
        if not self.local_num_experts:
            layer._pqx_utq1_plans = ()
            layer._pqx_routes = ()
            return
        g2l_tensor = _keep(layer, "g2l", torch.tensor(g2l, dtype=torch.long, device=device))
        trellises, su, sv, codecs, rates, rotations = [], [], [], [], [], []
        codec_names = set()
        routes = []
        for role, e in self._ordered_roles:
            leaf, _ = self.shards[role, e]
            name = leaf.quant_format
            codec_name = "mul1" if name == QUANT_FORMAT_EXL3 else name
            codec_names.add(codec_name)
            routes.append((codec_name, "native"))
            local = g2l[e]
            for planes, kind in zip((trellises, su, sv), _PLANES):
                planes.append(self._plane_views[role, kind, local])
            codecs.append(int(name == QUANT_FORMAT_UTQ1))
            rates.append(int(2 * leaf.bits_per_weight))
            rotations.append(_ROTATION_CODES[leaf.rotation["sides"]])
        sizes, rows = ops.utq1_capture_bounds()
        sidecar_sha256 = getattr(getattr(self.config, "checkpoint", None), "sidecar_sha256", "")
        tp_rank = getattr(self.moe, "tp_rank", 0)
        tp_size = getattr(self.moe, "tp_size", 1)
        ep_rank = getattr(self.moe, "ep_rank", 0)
        ep_size = getattr(self.moe, "ep_size", 1)
        self._utq_handle = ops.prepare_utq1_moe(
            trellises, su, sv, codecs, rates, rotations, g2l_tensor,
            self.hidden_size, self.inter_logical, self.topk,
            self._native_activation, self.act_limit, self._utq_pool,
            rows=rows, codecs=tuple(sorted(codec_names)),
            sidecar_sha256=sidecar_sha256, prefix=self.prefix,
            tp_rank=0 if tp_rank is None else tp_rank,
            tp_size=1 if tp_size is None else tp_size,
            ep_rank=0 if ep_rank is None else ep_rank,
            ep_size=1 if ep_size is None else ep_size,
        )
        layer._pqx_utq1_plans = (self._utq_handle,)
        ops.register_custom_ops()
        # vLLM also warms each capture bucket on its capture stream.
        warm_key = ("utq1", self.hidden_size, self.inter_logical, self.local_num_experts, self.topk,
                    self._native_activation, self.act_limit, self._params_dtype, tuple(sorted(codec_names)),
                    device, ops.stream_id(device))
        seen = self.config._warm_moe_keys if self.config else None
        if seen is None or warm_key not in seen:
            with self._utq_pool.suppress_dispatch():
                for m in sorted({1, min(rows, 5), *sizes}):
                    x = param.new_zeros((m, self.hidden_size), dtype=self._params_dtype)
                    ids = x.new_full((m, self.topk), self._active_experts[0], dtype=torch.int64)
                    ops.pqx_utq1_moe_fwd(x, ids, torch.full_like(ids, 1 / self.topk, dtype=torch.float32),
                                         self._utq_handle.plan_id)
            if seen is not None:
                seen.add(warm_key)
        layer._pqx_routes = tuple(routes)

    def _prep(self, layer, device, mode):
        """Bind optional fused MoE kernels (prep, clamped SwiGLU, BF16 reduce), split-route GEMM, and decode buffers."""
        try:
            ext = ops.get_ext()
        except ImportError:
            ext = None
        kernels = ops.fused_moe_kernels(ext) if ext and ops.moe_fused_supported(ext, device) else {}
        prep_fn = kernels.get("pqx_moe_bf16_prep")
        swiglu_fn = kernels.get("pqx_moe_swiglu_clamp")
        reduce_fn = kernels.get("pqx_moe_weighted_reduce_bf16")
        gemm = getattr(ext, "exl3_gemm", None) if ext is not None else None
        gemm_fn = gemm if callable(gemm) else None
        strict_ok = (max(self.hi, self.inter) <= ops._MOE_MAX_COLS
                     and all(t.shape[2] in ops._STRICT_WORDS
                             for (_, plane, _), t in self._plane_views.items() if plane == "trellis"))
        self._moe_prep_fn, self._moe_swiglu_fn = prep_fn, swiglu_fn
        self._moe_reduce_fn, self._gemm_fn = reduce_fn, gemm_fn
        self._split_swiglu_ok = (self.swiglu_limit is not None and swiglu_fn is not None
                                 and gemm_fn is not None and strict_ok and not _int8_gemv_enabled())
        self._check_fused_force(mode)
        self._decode_cap = self.decode_max_b if self.is_mixed else self.bsz_max
        if prep_fn is not None and self.hidden_size == self.hi:
            self._prep_bufs = tuple(_keep(layer, f"prep_{name}", ops.plain(torch.empty(
                (self._decode_cap, width), dtype=dtype, device=device), 16)) for name, width, dtype in (
                ("x16", self.hi, torch.half), ("sel", self.topk, torch.long), ("rw", self.topk, torch.half)))
        else:
            self._prep_bufs = None

    def _check_fused_force(self, mode):
        if mode != "force":
            return
        if self._moe_prep_fn is None:
            raise ValueError(f"{self.prefix} VLLM_PQX_MOE_FUSED=force but pqx_ext lacks pqx_moe_bf16_prep")
        if self._moe_reduce_fn is None:
            raise ValueError(f"{self.prefix} VLLM_PQX_MOE_FUSED=force but pqx_ext lacks pqx_moe_weighted_reduce_bf16")
        if self.swiglu_limit is not None:
            if self._moe_swiglu_fn is None:
                raise ValueError(f"{self.prefix} VLLM_PQX_MOE_FUSED=force but pqx_ext lacks pqx_moe_swiglu_clamp")
            if _int8_gemv_enabled():
                raise ValueError(f"{self.prefix} VLLM_PQX_MOE_FUSED=force with swiglu_limit requires "
                                 f"PQX_INT8_GEMV=0 and EXL3_INT8_GEMV=0")
            if not self._split_swiglu_ok:
                raise ValueError(f"{self.prefix} VLLM_PQX_MOE_FUSED=force with swiglu_limit requires exl3_gemm, "
                                 f"strict rates and PQX_INT8_GEMV=0 / EXL3_INT8_GEMV=0")

    def _mixed_plan(self, layer, device, rates):
        self.mixed_moe_mode = env_with_fallback("PQX_MOE_MODE", "EXL3_MOE_OPTIONB_MODE", "auto")
        # Decode writes rows [:bsz] of one FP32 buffer per layer; apply() copies them out.
        self._mixed_out = _keep(layer, "mixed_out", torch.empty((self.decode_max_b, self.hidden_size),
                                                                dtype=torch.float32, device=device))
        gu, down = (torch.tensor(col, dtype=torch.uint8, device=device) for col in zip(*rates))
        plan = getattr(self.mixed_moe_ext, "MixedRateMoEPlan", None) or self.mixed_moe_ext.OptionBMoePlan
        self.mixed_moe_plan = plan(
            Hi=self.hi, H=self.hidden_size, I=self.inter, Ho=self.hi, H_out=self.hidden_size,
            E=self.local_num_experts, topk_max=self.topk, max_bsz=self.decode_max_b, **self.ptrs,
            k2_gate=gu, k2_up=gu, k2_down=down, g_bias=None, u_bias=None, d_bias=None,
            act=self.act_name, act_limit=self.act_limit, act_limit2=0.0, gated=self.gated)
        self._mixed_run = self.mixed_moe_plan.run

    def _select_rdna(self, ext):
        """Find the largest decode batch rdna_moe serves. With none, refuse an explicit request or use stock_coop."""
        codes = tuple(map(_encode_rdna_rate, (self.k_gu, self.k_d)))
        bsz_max = 0
        if None in codes:
            reason = f"rates {self.k_gu}/{self.k_d} are not integer 1..8 or 1.5, 2.5, 3.5"
        elif max(codes) >= 17 and os.getenv("EXL3_ROCM_HALF_GEMV", "1").strip().lower() in _OFF:
            reason = "EXL3_ROCM_HALF_GEMV disables the 1.5, 2.5 and 3.5 rates"
        elif self.local_num_experts > 32767:
            reason = f"{self.local_num_experts} local experts exceed 32767"
        else:
            reason = f"rdna_moe_fits rejects every batch for Hi={self.hi}, I={self.inter}, top_k={self.topk}"
            bsz_max = next((b for b in range(min(self.bsz_max, 64 // self.topk), 0, -1)
                            if ext.rdna_moe_fits(b * self.topk, self.hi, self.inter, self.hi,
                                                 codes[0], 2, codes[1], 2, self.gated)), 0)
        if bsz_max:
            return bsz_max, codes
        if os.getenv("PQX_MOE_BACKEND", "auto") == "rdna_moe":
            raise ValueError(f"{self.prefix} PQX_MOE_BACKEND=rdna_moe cannot serve this layer: {reason}")
        self.moe_backend = "stock_coop"
        return None

    def _prepare_coop(self, layer, device, ext, *, rdna=None):
        rows, slots = self.bsz_max, self.bsz_max * self.topk
        def scratch(name, width, dtype=torch.half, n=slots):
            return _keep(layer, name, torch.empty((n, width), dtype=dtype, device=device))

        # Gate and up rows share one buffer each: coop uses the halves, rdna_moe reads the block.
        yh, gu = scratch("yh_buf", self.hi, n=2 * slots), scratch("gu_buf", self.inter, n=2 * slots)
        length = slots * (self.inter // PAD_TO) + rows * (self.hi // PAD_TO) + 2 * slots + 3
        self.work = (yh[:slots], yh[slots:], gu[:slots], gu[slots:], scratch("act_out", self.inter),
                     scratch("d_out", self.hi, torch.float32),
                     _keep(layer, "coop_ctr", torch.zeros(length, dtype=torch.int32, device=device)),
                     scratch("out_buf", self.hi, torch.float32, rows))
        self._coop_args = (0, self.local_num_experts, self.hi, *self._ptr_tuple, None, None, None,
                           self.k_gu, self.k_gu, self.k_d, False, True, self.act_id, self.act_limit, 0.0, self.gated,
                           *self.work, None, None)
        if rdna is not None:
            self._prepare_rdna(layer, device, ext, *((yh, gu) if self.gated else (yh[:slots], gu[:slots])), *rdna)
        if device.type == "cuda":
            self._warm(device)

    def _prepare_rdna(self, layer, device, ext, yh, gu, bsz_max, codes):
        if self.gated:
            gate_up = tuple(_keep(layer, f"gu_{k}", torch.cat((self.ptrs[f"g_{k}"], self.ptrs[f"u_{k}"])))
                            for k in _PLANES)
        else:
            gate_up = tuple(self.ptrs[f"u_{k}"] for k in _PLANES)
        head = (*gate_up, *(self.ptrs[f"d_{k}"] for k in _PLANES), None, None, None, yh, gu, *self.work[4:6])
        tail = (codes[0], 2, codes[1], 2, self.act_id, self.gated, self.act_limit, 0.0, 0, self.local_num_experts)
        # out_dst for batch b is the first b rows of hidden_size floats in out_buf: contiguous, aligned
        # and disjoint from yh, gu, a_had, out and the input.
        flat, rdna_args = self.work[-1].view(-1), [None]
        for b in range(1, bsz_max + 1):
            dst = flat[:b * self.hidden_size].view(b, self.hidden_size)
            rdna_args.append((dst, (*head, dst, *tail)))
        _outside_capture("PQX rdna_moe prewarm requires execution outside CUDA graph capture")
        dev = device.index if device.index is not None else (
            torch.cuda.current_device() if device.type == "cuda" else 0)
        warmed = self.config._warm_rdna_devices if self.config else set()
        if dev not in warmed:
            ext.rdna_moe_prewarm(dev)
            warmed.add(dev)
        self._rdna_codes, self._rdna_args, self._rdna_fn = codes, rdna_args, ext.rdna_moe
        self.rdna_bsz_max = bsz_max

    def _warm(self, device):
        """Run each decode tier once per capture size, so capture finds its kernels loaded."""
        seen = self.config._warm_moe_keys if self.config else set()
        for m in ops.CAPTURE_SIZES:
            rdna = m <= self.rdna_bsz_max
            key = (rdna, self.hi, self.inter, self.hi, self.k_gu, self.k_d, self.act_id, self.act_limit, self.gated,
                   self.local_num_experts, self.topk, m, device)
            if m <= self.bsz_max and key not in seen:
                x = torch.zeros((m, self.hidden_size), dtype=torch.half, device=device)
                ids = torch.zeros((m, self.topk), dtype=torch.long, device=device)
                (self._rdna_moe if rdna else self._coop)(x, ids, torch.ones_like(ids, dtype=torch.half))
                seen.add(key)

    def _rdna_moe(self, x, sel, rw):
        dst, args = self._rdna_args[len(x)]
        self._rdna_fn(x, sel, rw, *args)
        return dst

    def _coop(self, x, sel, rw):
        self._coop_fn(x, sel, rw, *self._coop_args)
        return self.work[-1][:len(x), :self.hidden_size]

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        # Decode allocates no scratch, builds no tensor from Python data and never syncs, so CUDA graphs
        # can capture it. Prefill and the split exact pre-SiLU clamped route run outside capture.
        if not self._ready or not layer._pqx_ready:
            raise ValueError(f"{self.prefix} weights are not ready")
        if x.ndim != 2 or x.shape[1] != self.hidden_size or x.dtype not in _INPUT_DTYPES:
            raise ValueError(f"{self.prefix} expected FP16 or BF16 input of width {self.hidden_size}")
        if self._utq1:
            if self._utq_handle is None:
                require(x.device == self._device and topk_ids.device == topk_weights.device == x.device
                        and topk_ids.shape == topk_weights.shape == (x.shape[0], self.topk),
                        f"{self.prefix} invalid empty rank routing inputs")
                return torch.zeros_like(x)
            kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
            return kernel.pqx_utq1_moe_fwd(x, topk_ids, topk_weights, self._utq_handle.plan_id)
        bsz, mode = x.shape[0], ops.moe_fused_mode()
        self._check_fused_force(mode)
        if not bsz:
            return x.new_empty((0, self.hidden_size))
        if (topk_ids.shape != (bsz, self.topk) or topk_weights.shape != topk_ids.shape
                or not (x.device == topk_ids.device == topk_weights.device == self._device)):
            raise ValueError(f"{self.prefix} expected routing tensors of shape {(bsz, self.topk)} on {x.device}")
        capturing = _is_capturing(x)
        split_pre_silu = False
        if self.swiglu_limit is not None and mode != "off":
            if self._split_swiglu_ok and not capturing and not _int8_gemv_enabled():
                split_pre_silu = True
            elif mode == "force":
                raise RuntimeError(
                    f"{self.prefix} VLLM_PQX_MOE_FUSED=force with swiglu_limit requires execution "
                    f"outside CUDA graph capture")
        fused = mode != "off" and self._moe_prep_fn is not None
        x_in, ids_in, w_in = x, topk_ids, topk_weights
        native_ok = all(_native_2d_ok(t) for t in (x_in, ids_in, w_in))
        if fused and not native_ok and not capturing:
            x_in, ids_in, w_in = (t if _native_2d_ok(t) else ops.plain(t, t.element_size())
                                  for t in (x_in, ids_in, w_in))
            native_ok = True
        if fused and native_ok and bsz <= self._decode_cap and self._prep_bufs is not None:
            outs = (t[:bsz] for t in self._prep_bufs)
            x16, sel, rw = ops.moe_bf16_prep(self._moe_prep_fn, x_in, ids_in, w_in, self._g2l,
                                             self.local_num_experts, self.hi, **dict(zip(("out_x16", "out_sel",
                                                                                         "out_rw"), outs)))
        elif fused and native_ok and (bsz > self._decode_cap or split_pre_silu):
            x16, sel, rw = ops.moe_bf16_prep(self._moe_prep_fn, x_in, ids_in, w_in, self._g2l,
                                             self.local_num_experts, self.hi)
        else:
            x16, sel, rw = self._torch_prep(x, topk_ids, topk_weights)
        if split_pre_silu:
            return self._split_pre_silu(x16, sel, rw, x.dtype)
        out = self._experts(x16, sel, rw, bsz, out_dtype=x.dtype,
                            reduce_fn=self._moe_reduce_fn if mode != "off" else None)
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def _torch_prep(self, x, topk_ids, topk_weights):
        # A nonlinear expert cannot undo a scale applied to its input. Each BF16 value above 65504 becomes
        # inf in FP16, so clamping after the cast is bit-exact with clamping in FP32 first.
        x16 = _half(x.half().clamp_(-65504.0, 65504.0) if x.dtype == torch.bfloat16 else x)
        if x16.data_ptr() % 8:
            x16 = x16.clone()
        sel = topk_ids.long()
        valid = (sel >= 0) & (sel < self.global_num_experts)
        if not self._is_identity_g2l:
            sel = self._g2l[sel.clamp(0, self.global_num_experts - 1)]
        return x16, torch.where(valid, sel, self._neg1).contiguous(), _half(topk_weights)

    def _gemm_fp32(self, x_e, role, expert, out_e):
        t = self._plane_views[role, "trellis", expert]
        suh = self._plane_views[role, "suh", expert]
        svh = self._plane_views[role, "svh", expert]
        # Bound every exl3_gemm launch to MAX_DECODE_ROWS (reusing the stream scratch without growing it)
        # and to signed 32-bit M * K / M * N indexing in exl3_gemm_kernel.cuh.
        step = max(1, min(ops.MAX_DECODE_ROWS, ops._INT32_MAX // max(x_e.shape[1], out_e.shape[1])))
        for start in range(0, x_e.shape[0], step):
            rows = slice(start, start + step)
            x_sub = x_e[rows]
            self._gemm_fn(x_sub, t, out_e[rows], suh, ops.gemm_scratch(x_sub), svh, -1, False, True, 0)

    def _split_pre_silu(self, x16, sel, rw, out_dtype):
        """Exact pre-SiLU clamped MoE route outside capture: per-expert w1/w3 exl3_gemm -> pqx_moe_swiglu_clamp
        -> per-expert w2 exl3_gemm -> weighted reduction (pqx_moe_weighted_reduce_bf16 for BF16)."""
        bsz = x16.shape[0]
        if x16.shape[1] < self.hi:
            x16 = nn.functional.pad(x16, (0, self.hi - x16.shape[1]))
        if bsz <= FUSED_ROWS:
            return self._split_pre_silu_chunk(x16, sel, rw, out_dtype)
        out = x16.new_empty((bsz, self.hidden_size), dtype=out_dtype)
        for start in range(0, bsz, FUSED_ROWS):
            chunk = slice(start, start + FUSED_ROWS)
            self._split_pre_silu_chunk(x16[chunk], sel[chunk], rw[chunk], out_dtype, out=out[chunk])
        return out

    def _split_pre_silu_chunk(self, x16, sel, rw, out_dtype, *, out=None):
        bsz, experts = x16.shape[0], self.local_num_experts
        ids, weights = sel.reshape(-1), rw.reshape(-1)
        valid = (ids >= 0) & (ids < experts) & (weights != 0)
        flat = torch.where(valid, ids, experts)
        count = ids.new_zeros(experts + 1).scatter_add_(0, flat, torch.ones_like(ids))
        counts = count[:experts].cpu().tolist()
        total = sum(counts)
        if not total:
            if out is not None:
                out.zero_()
                return out
            return x16.new_zeros((bsz, self.hidden_size), dtype=out_dtype)
        order = flat.argsort(stable=True)
        active_order = order[:total]
        tokens = active_order // self.topk
        slot_map = torch.full((len(flat),), -1, dtype=torch.int64, device=x16.device)
        slot_map.scatter_(0, active_order, torch.arange(total, dtype=torch.int64, device=x16.device))
        slot_map = slot_map.view(bsz, self.topk)

        x_sorted = ops.plain(x16.index_select(0, tokens), 16)
        gate_buf = ops.plain(x16.new_empty((total, self.inter), dtype=torch.float32), 16)
        up_buf = ops.plain(x16.new_empty((total, self.inter), dtype=torch.float32), 16)
        offset = 0
        for e, m_e in enumerate(counts):
            if not m_e:
                continue
            rows = slice(offset, offset + m_e)
            x_e = x_sorted[rows]
            self._gemm_fp32(x_e, "w1", e, gate_buf[rows])
            self._gemm_fp32(x_e, "w3", e, up_buf[rows])
            offset += m_e

        g_in = gate_buf[:, :self.inter_logical] if self.inter_logical < self.inter else gate_buf
        u_in = up_buf[:, :self.inter_logical] if self.inter_logical < self.inter else up_buf
        mid = ops.plain(x16.new_empty((total, self.inter), dtype=torch.half), 16)
        ops.moe_swiglu_clamp(self._moe_swiglu_fn, g_in, u_in, layout="separate",
                             limit=self.swiglu_limit, i_pad=self.inter, out_dtype="float16", out=mid)

        expert_out = ops.plain(x16.new_empty((total, self.hi), dtype=torch.float32), 16)
        offset = 0
        for e, m_e in enumerate(counts):
            if not m_e:
                continue
            rows = slice(offset, offset + m_e)
            self._gemm_fp32(mid[rows], "w2", e, expert_out[rows])
            offset += m_e

        sel_active = torch.where(valid, ids, self._neg1).view(bsz, self.topk)
        if out_dtype == torch.bfloat16:
            return ops.moe_weighted_reduce_bf16(
                self._moe_reduce_fn, expert_out, sel_active, rw,
                slot_map=slot_map, pre_weighted=False, hidden_size=self.hidden_size, out=out)
        acc = expert_out.new_zeros((bsz, self.hidden_size), dtype=torch.float32)
        for k in range(self.topk):
            active = sel_active[:, k] >= 0
            row = slot_map[:, k].clamp(0, total - 1)
            y = expert_out[row, :self.hidden_size]
            acc = torch.where(active[:, None], acc + rw[:, k, None].float() * y, acc)
        res = acc.to(out_dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _experts(self, x16, sel, rw, bsz, *, out_dtype=None, reduce_fn=None):
        if self.is_mixed and bsz <= self.decode_max_b:
            out = self._mixed_out[:bsz]
            self._mixed_run(x16, sel, rw, out, self.mixed_moe_mode)
        elif bsz <= self.rdna_bsz_max:
            out = self._rdna_moe(x16, sel, rw)
        elif not self.is_mixed and bsz <= self.bsz_max:
            out = self._coop(x16, sel, rw)
        else:
            out = self._prefill(x16, sel, rw, self.hidden_size, out_dtype=out_dtype, reduce_fn=reduce_fn)
        return out


def _fused_order(counts, lo, hi, device):
    active = [i for i, n in enumerate(counts) if lo <= n <= hi]
    active.sort(key=counts.__getitem__, reverse=True)
    return torch.tensor(active, dtype=torch.int32, device=device)


class _SingleSortPrefill:
    """Sort all assignments once per chunk. Each rate uses a slice of that order."""

    def __init__(self, method, device, rates):
        self.hi, self.inter, self.topk = method.hi, method.inter, method.topk
        self.act, self.limit, self.neg1 = method.act_id, method.act_limit, method._neg1
        self.capture_limit, self.capture_hint = method._capture_hint()
        self.buckets, self.temp = [], None
        groups = {}
        for i, pair in enumerate(rates):
            groups.setdefault(pair, []).append(i)
        perm = [0] * len(rates)
        start = 0
        for (gu, down), ids in sorted(groups.items()):
            for j, i in enumerate(ids, start):
                perm[i] = j
            tables = method._ptr_tuple
            if len(groups) > 1:
                index = torch.tensor(ids, dtype=torch.long, device=device)
                if not method.gated:
                    tables = tables[3:]
                tables = tuple(t.index_select(0, index) for t in tables)
                if not method.gated:
                    tables = tables[:3] + tables
            self.buckets.append((start, start + len(ids), gu / 2, down / 2, tables))
            start += len(ids)
        self.local_to_perm = torch.tensor(perm, dtype=torch.long, device=device)

    def __call__(self, x, sel, rw, width, *, out_dtype=None, reduce_fn=None):
        _outside_capture(
            f"PQX MoE prefill (batch {len(x)} > decode limit {self.capture_limit}) cannot run inside "
            f"CUDA graph capture; {self.capture_hint}", x=x)
        ext = ops.get_ext()
        if x.shape[1] < self.hi:
            x = nn.functional.pad(x, (0, self.hi - x.shape[1]))
        if self.temp is None:
            c = int(ext.exl3_moe_max_concurrency(x.device.index or 0))
            self.temp = tuple(x.new_empty((c, FUSED_ROWS, w)) for w in (self.hi, self.hi, self.inter, self.inter))
            self.scratch = x.new_empty((FUSED_ROWS * self.topk, self.hi), dtype=torch.float32)
            self.zero1 = sel.new_zeros(1)
            self._dummy_out = x.new_zeros((FUSED_ROWS, self.hi), dtype=torch.float32)
        if reduce_fn is not None and out_dtype == torch.bfloat16:
            out_bf16 = x.new_empty((len(x), width), dtype=torch.bfloat16)
            for start in range(0, len(x), FUSED_ROWS):
                chunk = slice(start, start + FUSED_ROWS)
                x_chunk = x[chunk]
                self._chunk(ext, x_chunk, self._dummy_out[:len(x_chunk)], sel[chunk], rw[chunk],
                            out_bf16=out_bf16[chunk], reduce_fn=reduce_fn, width=width)
            return out_bf16
        out = torch.zeros_like(x, dtype=torch.float32)
        for start in range(0, len(x), FUSED_ROWS):
            chunk = slice(start, start + FUSED_ROWS)
            self._chunk(ext, x[chunk], out[chunk], sel[chunk], rw[chunk])
        return out[:, :width]

    def _chunk(self, ext, x, out, sel, rw, *, out_bf16=None, reduce_fn=None, width=0):
        experts = len(self.local_to_perm)
        ids, weights = sel.flatten(), rw.flatten()
        valid = (ids >= 0) & (ids < experts) & (weights != 0)
        flat = torch.where(valid, self.local_to_perm[ids.clamp(0, experts - 1)], experts)
        count = ids.new_zeros(experts + 1).scatter_add_(0, flat, torch.ones_like(ids))
        starts = (count.cumsum(0) - count)[:experts]
        counts = count[:experts].cpu().tolist()
        if max(counts) > FUSED_ROWS:
            if len(x) == 1:
                raise ValueError("one token exceeds the PQX prefill row capacity")
            mid = len(x) // 2
            for part in (slice(mid), slice(mid, None)):
                self._chunk(ext, x[part], out[part], sel[part], rw[part],
                            out_bf16=None if out_bf16 is None else out_bf16[part],
                            reduce_fn=reduce_fn, width=width)
            return
        a = len(flat)
        if a > len(self.scratch):
            self.scratch = self.scratch.new_empty((a, self.hi))
        scratch = self.scratch[:a]
        order = flat.argsort(stable=True)
        tokens, sorted_rw = order // self.topk, weights[order].contiguous()
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(a, device=x.device))
        offset = 0
        for begin, end, gu, down, tables in self.buckets:
            rows = counts[begin:end]
            total = sum(rows)
            if not total:
                continue
            slots = slice(offset, offset + total)
            offset += total
            bins = torch.cat((count[begin:end], self.zero1))
            for lo, hi, tile in ((MTILE_T2 + 1, FUSED_ROWS, 64), (MTILE_T1 + 1, MTILE_T2, 32), (1, MTILE_T1, 16)):
                active = sum(lo <= n <= hi for n in rows)
                if active:
                    priority = _fused_order(rows, lo, hi, x.device) if tile == 64 else None
                    ext.exl3_moe(x, out, bins, tokens[slots], sorted_rw[slots], *self.temp, self.act,
                                 gu, gu, down, *tables, False, True, False, True, False, True,
                                 self.limit, 0.0, active, scratch, starts[begin:end], lo, hi, tile, priority)
        if reduce_fn is not None:
            sel_active = torch.where(valid, ids, self.neg1).view(len(x), self.topk)
            ops.moe_weighted_reduce_bf16(reduce_fn, scratch, sel_active, None,
                                         slot_map=inv.view(len(x), self.topk), pre_weighted=True,
                                         hidden_size=width, out=out_bf16)
        else:
            ext.exl3_moe_gather(out, scratch, flat, inv, starts, starts, (count[:experts] > 0).long(), sorted_rw)
