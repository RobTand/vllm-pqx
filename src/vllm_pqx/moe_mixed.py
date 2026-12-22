"""Universal native 4/8-bit and heterogeneous mixed-codec routed experts for vLLM."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.utils import set_weight_attrs

from . import ops
from .delegate import load_stacked_bf16
from .moe import (
    _ACTIVATIONS,
    _INPUT_DTYPES,
    _PLANES,
    _ROLE_ALIASES,
    _ROTATION_CODES,
    _MoESlabArena,
    _keep,
    _local_id,
    _outside_capture,
)
from .native_dispatch import (
    build_native_slice_runner,
    check_native_partition,
    detect_hardware_profile,
    get_native_fp,
    load_native_shard,
    native_leaf_kinds,
    native_placeholder_dtype,
)
from .runtime_contract import aligned_slab_slot
from .spec_ext import (
    LEAF_TRELLIS_FORMATS,
    NATIVE_FORMATS,
    PAD_TO,
    QUANT_FORMAT_EXL3,
    QUANT_FORMAT_UTQ1,
    TILE,
    TORCH_TO_WIRE_DTYPE,
    UTQ1_WEIGHT,
    require,
)
from .tp_spans import require_tp

_NATIVE_EXPERT_SUFFIXES = frozenset((
    "weight",
    "weight_packed",
    "ext.weight",
    "ext.weight_packed",
    "weight_scale",
    "weight_scale_inv",
    "weight_global_scale",
    "input_global_scale",
    "suh",
    "svh",
))
_ALL_EXPERT_SUFFIXES = frozenset((*ops.WIRE_DTYPES, "ext.trellis", *_NATIVE_EXPERT_SUFFIXES))


def _has_expert_suffix(name: str) -> bool:
    return any(name == suffix or name.endswith("." + suffix) for suffix in _ALL_EXPERT_SUFFIXES)


def _cudagraph_capture_config_reason() -> str | None:
    """Return a diagnostic reason when active vLLM config enables CUDA/HIP graph capture."""
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    cfg = get_current_vllm_config_or_none()
    if cfg is None or getattr(getattr(cfg, "model_config", None), "enforce_eager", False):
        return None
    cc = getattr(cfg, "compilation_config", None)
    if cc is None:
        return None
    mode = getattr(cc, "cudagraph_mode", None)
    if mode is not None:
        mode_name = getattr(mode, "name", None)
        mode_val = getattr(mode, "value", mode)
        if (
            mode_name == "NONE"
            or mode_val == 0
            or mode_val is False
            or (isinstance(mode_val, str) and mode_val.upper() == "NONE")
        ):
            return None
    sizes = getattr(cc, "cudagraph_capture_sizes", None)
    max_cap = getattr(cc, "max_cudagraph_capture_size", None)
    if sizes is not None:
        peak = max(sizes, default=0)
        if peak <= 0:
            return None
        return f"cudagraph_mode={getattr(mode, 'name', mode)!r}, cudagraph_capture_sizes peak={peak}"
    if max_cap is not None:
        if max_cap <= 0:
            return None
        return f"cudagraph_mode={getattr(mode, 'name', mode)!r}, max_cudagraph_capture_size={max_cap}"
    if mode is not None:
        return f"cudagraph_mode={getattr(mode, 'name', mode)!r}"
    return None


def _normalize_expert_leaf(leaf, full_shape: tuple[int, int]):
    """Normalize plain BF16 and native leaves to carry exact logical_shape=(in, out)."""
    from dataclasses import replace

    if leaf.quant_format in LEAF_TRELLIS_FORMATS:
        return leaf
    if leaf.quant_format in NATIVE_FORMATS:
        require(leaf.plan is not None, f"{leaf.name} missing validated native leaf plan")
        k, n = leaf.plan.in_features, leaf.plan.out_features
        require((k, n) == full_shape, f"{leaf.name} shape {(k, n)} does not match {full_shape}")
        return replace(leaf, in_pad=k, out_pad=n, logical_shape=(k, n))
    desc = leaf.stored_tensors.get(f"{leaf.raw_name}.weight", {})
    dims = desc.get("shape", ())
    dtype = desc.get("dtype")
    require(
        leaf.quant_format in (None, "bf16")
        and TORCH_TO_WIRE_DTYPE.get(dtype, dtype) == "BF16"
        and len(dims) == 2
        and (dims[1], dims[0]) == full_shape,
        f"{leaf.name} mixed MoE plain expert requires BF16 weight of shape {(full_shape[1], full_shape[0])}",
    )
    n, k = dims
    return replace(leaf, quant_format="bf16", in_pad=k, out_pad=n, logical_shape=(k, n))


def _apply_activation(g: torch.Tensor, u: torch.Tensor | None, act_name: str, limit: float) -> torch.Tensor:
    g32 = g.float()
    if u is not None:
        u32 = u.float()
        if limit:
            g32 = g32.clamp(max=limit)
            u32 = u32.clamp(-limit, limit)
        if act_name == "silu":
            return F.silu(g32) * u32
        if act_name == "swiglu_oai":
            return (g32 * torch.sigmoid(1.702 * g32)) * (u32 + 1.0)
        if act_name == "gelu":
            return F.gelu(g32, approximate="tanh") * u32
        raise NotImplementedError(f"unsupported gated MoE activation {act_name}")
    if act_name == "relu2":
        return torch.relu(g32).square()
    raise NotImplementedError(f"unsupported ungated MoE activation {act_name}")


def _native_fp_moe_fmt(leaf, params_dtype: torch.dtype) -> tuple[str, str | None]:
    if leaf.quant_format == "bf16":
        if params_dtype == torch.bfloat16:
            return "bf16", None
        if params_dtype == torch.float16:
            return "fp16", None
        raise ValueError(f"{leaf.name}: unsupported resident passthrough dtype {params_dtype}")
    if leaf.quant_format == "fp8_e4m3":
        if leaf.plan.weight_scale_name == "weight_scale_inv":
            return "fp8_e4m3_block", "block"
        return "fp8_e4m3_channel", "channel"
    return leaf.quant_format, None


_MIXED_ACTIVATIONS = _ACTIVATIONS | {"swiglu_oai": (3, "swiglu_oai", True)}


class PqxMixedMoEMethod(FusedMoEMethodBase):
    """Routed MoE supporting all-native 4/8-bit and heterogeneous UTQ1 + native + BF16 experts."""

    is_monolithic = supports_eplb = False
    supports_swiglu_limit = True

    def __init__(self, moe, expert_leaves, *, prefix="", config=None):
        super().__init__(moe)
        self.prefix, self.config = prefix, config
        self.leaves, self.shards = expert_leaves, {}
        self._has_utq1 = any(s.quant_format == QUANT_FORMAT_UTQ1 for s in expert_leaves.values())
        self._has_native = any(s.quant_format in NATIVE_FORMATS for s in expert_leaves.values())
        self._utq_pool = (config._utq_pool if config else ops.Utq1WorkspacePool()) if self._has_utq1 else None
        self._native_ws_pool = ops.Utq1WorkspacePool()
        self.global_num_experts = moe.num_experts
        self.local_num_experts = moe.num_local_experts
        self.topk = moe.experts_per_token
        if not (0 <= self.local_num_experts <= self.global_num_experts
                and self.global_num_experts > 0 and 1 <= self.topk <= 32):
            raise ValueError(f"{prefix} invalid expert count or topk (PQX gather supports 1..32)")
        activation = getattr(moe.activation, "value", moe.activation)
        if activation not in _MIXED_ACTIVATIONS:
            raise NotImplementedError(f"{prefix} unsupported activation {activation}")
        self.act_id, self.act_name, self.gated = _MIXED_ACTIVATIONS[activation]
        self._native_activation = activation
        self._ready = False

    def get_fused_moe_quant_config(self, layer):
        return None

    def bind(self, layer):
        """Validate every expert role and required must_understand tokens before claiming leaves."""
        limits = {}
        for owner in (layer, self.moe, getattr(self.moe, "moe_parallel_config", None)):
            for key in ("has_bias", "apply_router_weight_on_input", "enable_eplb"):
                if getattr(owner, key, False):
                    raise NotImplementedError(f"{self.prefix} unsupported {key}")
            for key in ("swiglu_alpha", "swiglu_beta"):
                if getattr(owner, key, None) is not None:
                    raise NotImplementedError(f"{self.prefix} unsupported {key}")
            if (value := getattr(owner, "swiglu_limit", None)) is not None:
                limits[value] = ops.moe_swiglu_limit(value)
        if len(limits) > 1:
            raise ValueError(f"{self.prefix} conflicting swiglu_limit")
        if any(limits.values()) and not (self.act_name in ("silu", "swiglu_oai") and self.gated):
            raise NotImplementedError(f"{self.prefix} swiglu_limit requires silu or swiglu_oai activation")
        self.swiglu_limit = next(iter(limits.values()), None)
        self.act_limit = self.swiglu_limit or 0.0

        up = getattr(layer, "ckpt_up_proj_name", "up_proj" if self.gated else None)
        if self.gated != (up is not None) or self.gated != self.moe.is_act_and_mul:
            raise ValueError(f"{self.prefix} activation and up projection disagree")
        roles = {
            "w1": getattr(layer, "ckpt_gate_proj_name", "gate_proj"),
            "w2": getattr(layer, "ckpt_down_proj_name", "down_proj"),
        }
        if self.gated:
            roles["w3"] = up
        aliases = {r: {p, r, _ROLE_ALIASES[r]} for r, p in roles.items()}
        require(sum(map(len, aliases.values())) == len(set().union(*aliases.values())),
                f"{self.prefix} ambiguous expert role names")

        tokens = frozenset(self.config.checkpoint.must_understand) if (self.config and self.config.checkpoint) else None
        if tokens is not None:
            if self._has_native:
                require("native_fp8_fp4" in tokens, f"{self.prefix} undeclared native_fp8_fp4")
            if self._has_utq1:
                require("utq1" in tokens, f"{self.prefix} undeclared utq1")

        shards = {}
        trellis_rates_by_role = {r: set() for r in roles}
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
                require(not s.is_ring_embedding, f"{name} ring embedding cannot serve an expert")
                if s.quant_format in LEAF_TRELLIS_FORMATS:
                    require(
                        s.quant_format == QUANT_FORMAT_UTQ1 or (self._has_utq1 and s.has_mul1),
                        f"{name} mixed MoE trellis expert requires utq1 or mul1/rtq1 alongside utq1",
                    )
                    kinds = ops.wire_kinds(s, allow_extended_half=True, utq_moe=True)
                    trellis_rates_by_role[role].add(s.bits_per_weight)
                elif s.quant_format in NATIVE_FORMATS:
                    kinds = native_leaf_kinds(s)
                else:
                    require(s.quant_format in (None, "bf16"), f"{name} unsupported expert quant_format {s.quant_format}")
                    kinds = {"weight": "weight"}
                shards[role, e] = (s, kinds)
            if self.gated:
                s1, s3 = shards["w1", e][0], shards["w3", e][0]
                if (s1.quant_format in LEAF_TRELLIS_FORMATS and s3.quant_format in LEAF_TRELLIS_FORMATS
                        and s1.bits_per_weight != s3.bits_per_weight and tokens is not None):
                    require("split_gate_up_k" in tokens, f"{self.prefix}.{e} undeclared split_gate_up_k")

        if len(shards) != len(self.leaves) or len(set(roles.values())) != len(roles):
            raise ValueError(f"{self.prefix} unexpected expert projections")
        if tokens is not None and any(len(r) > 1 for r in trellis_rates_by_role.values()):
            require("per_expert_mixed_k" in tokens, f"{self.prefix} undeclared per_expert_mixed_k")

        self.roles = roles
        self.shards = shards
        self._proj_by_len = tuple(sorted(
            ((proj, role) for role, projs in aliases.items() for proj in projs),
            key=lambda item: (-len(item[0]), item[0]),
        ))

    def _read_expert_map(self, layer):
        g2l = tuple(_local_id(layer, e) for e in range(self.global_num_experts))
        if (any(isinstance(i, bool) or not isinstance(i, int) for i in g2l)
                or sorted(i for i in g2l if i != -1) != list(range(self.local_num_experts))):
            raise ValueError(f"{self.prefix} invalid global to local expert map")
        return g2l

    def _trellis_plane_shape(self, role, plane, s):
        inter, hi = (self.inter_logical, self.hidden_size) if s.quant_format == QUANT_FORMAT_UTQ1 else (self.inter, self.hi)
        d, n = (inter, hi) if role == "w2" else (hi, inter)
        if plane == "trellis":
            return d // TILE, n // TILE, int(TILE * s.bits_per_weight)
        return (d,) if plane == "suh" else (n,)

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition,
                       params_dtype, **extra_weight_attrs):
        size, rank = getattr(self.moe, "tp_size", 1), getattr(self.moe, "tp_rank", 0)
        require_tp(rank, size)
        if not self.shards:
            self.bind(layer)
        require(params_dtype in _INPUT_DTYPES, f"{self.prefix} expected FP16 or BF16 params_dtype")
        self._params_dtype = params_dtype
        width = intermediate_size_per_partition
        if num_experts != self.local_num_experts or type(width) is not int or width <= 0:
            raise ValueError(f"{self.prefix} invalid local expert count or TP partition")
        if hidden_size <= 0:
            raise ValueError(f"{self.prefix} invalid hidden_size {hidden_size}")
        self.first = rank * width
        self.hidden_size, self.hi = hidden_size, ops.pad_128(hidden_size)
        self.inter_logical, self.inter = width, ops.pad_128(width)
        full_inter = width * size

        # Normalize leaves and validate TP geometry for every expert role.
        params = {}
        normalized = {}
        for (role, e), (s, kinds) in self.shards.items():
            full = (full_inter, hidden_size) if role == "w2" else (hidden_size, full_inter)
            s = _normalize_expert_leaf(s, full)
            if s.quant_format in LEAF_TRELLIS_FORMATS:
                utq = s.quant_format == QUANT_FORMAT_UTQ1
                expected = full if utq else tuple(map(ops.pad_128, full))
                if (s.in_pad, s.out_pad) != expected or (s.logical_shape and tuple(s.logical_shape) != full):
                    raise ValueError(f"{s.name} shape does not match {full}")
                if utq:
                    require(all(n % TILE == 0 for n in (hidden_size, width, self.first)),
                            f"{s.name} utq1_unaligned_shard")
                elif size > 1 and width % PAD_TO:
                    raise ValueError(f"{s.name} legacy MoE TP split needs {PAD_TO} alignment")
            elif s.quant_format in NATIVE_FORMATS:
                dim = 0 if role == "w2" else 1
                check_native_partition(s, dim, ((self.first, width),), (full_inter,), full_inter, self.prefix)
            normalized[role, e] = (s, kinds)
            group = "w2" if role == "w2" else "w13"
            for kind in kinds:
                dtype = ops.WIRE_DTYPES[kind] if kind in ops.WIRE_DTYPES else native_placeholder_dtype(kind, params_dtype)
                params[group, kind] = dtype
        self.shards = normalized

        self._expert_map = self._read_expert_map(layer)
        layer._pqx_ready = False
        self.loaded = set()
        self._plane_views = {}
        self._native_tensors = {}
        self._bf16_weights = {}

        role_order = ("w1", "w3", "w2") if self.gated else ("w1", "w2")
        self._active_experts = tuple(e for _, e in sorted((i, e) for e, i in enumerate(self._expert_map) if i != -1))
        self._ordered_roles = tuple((r, e) for e in self._active_experts for r in role_order)
        self._expected = {
            (role, norm, self._expert_map[e])
            for role, e in self._ordered_roles
            for norm in self.shards[role, e][1].values()
        }

        # Pre-size slab arena for trellis experts (if any), using aligned slot sizes matching _MoESlabArena.
        self._trellis_roles = tuple(
            (role, e) for role, e in self._ordered_roles
            if self.shards[role, e][0].quant_format in LEAF_TRELLIS_FORMATS
        )
        self._arena = _MoESlabArena(layer, (
            aligned_slab_slot(
                math.prod(self._trellis_plane_shape(role, plane, self.shards[role, e][0])) * ops.WIRE_DTYPES[plane].itemsize
            )
            for role, e in self._trellis_roles for plane in _PLANES
        )) if self._trellis_roles else None

        for (group, kind), dtype in params.items():
            param = nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": self._loader(layer, group, kind)})
            layer.register_parameter(f"{group}_{kind}", param)
        self._wrap_load_weights(layer)

    def _wrap_load_weights(self, layer):
        orig = layer.__dict__.get("_pqx_orig_load_weights")
        if orig is None:
            orig = getattr(layer, "load_weights", None)
            if not callable(orig):
                return
            layer._pqx_orig_load_weights = orig
        layer.load_weights = self._make_load_weights(layer, orig)

    def _parse_expert_weight(self, expert_name: str):
        clean = expert_name.replace(".base_layer.", ".")
        expert_str, sep, rest = clean.partition(".")
        if (sep and expert_str.isascii() and expert_str.isdigit()
                and (expert_str == "0" or not expert_str.startswith("0"))):
            for proj, role in self._proj_by_len:
                prefix = proj + "."
                if rest.startswith(prefix):
                    suffix = rest[len(prefix):]
                    if suffix in _ALL_EXPERT_SUFFIXES:
                        e = int(expert_str)
                        entry = self.shards.get((role, e))
                        if entry and entry[0].name.rsplit(".", 1)[-1] != proj:
                            raise ValueError(f"{self.prefix} unexpected expert role name {expert_name!r}")
                        return e, role, suffix
                    break
        if _has_expert_suffix(clean):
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
                elif suffix in ("ext.weight", "ext.weight_packed"):
                    if not (s.quant_format in NATIVE_FORMATS and s.plan.is_rotated and suffix == s.plan.weight_name):
                        raise ValueError(f"{s.name} unexpected {suffix} shard")
                    kind = suffix.removeprefix("ext.")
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

    def _init_trellis_planes(self, device):
        for role, e in self._trellis_roles:
            s, _ = self.shards[role, e]
            local = self._expert_map[e]
            for plane in _PLANES:
                dtype = torch.bfloat16 if plane != "trellis" and s.rotation["scale_dtype"] == "bf16" else ops.WIRE_DTYPES[plane]
                self._plane_views[role, plane, local] = self._arena(
                    self._trellis_plane_shape(role, plane, s), dtype, device
                )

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
            key = (shard_id, norm, local)
            if key in self.loaded:
                raise ValueError(f"{s.name} duplicate {kind} shard")

            dim = 0 if group == "w2" else 1
            if s.quant_format in LEAF_TRELLIS_FORMATS:
                if kind == "mul1":
                    ops.validate_mul1(loaded_weight, s.name)
                    t = None
                elif kind == "utq1":
                    ops.validate_utq1_marker(loaded_weight, s.name)
                    t = None
                else:
                    if not self._plane_views:
                        self._init_trellis_planes(param.device)
                    slot = self._plane_views[key]
                    size = self.inter_logical if s.quant_format == QUANT_FORMAT_UTQ1 else self.inter

                    def alloc(shape, dtype, device):
                        require(slot.shape == shape and slot.dtype == dtype and slot.device == device,
                                f"{s.name} unexpected expert plane storage")
                        return slot

                    t = ops.load_shard(param, loaded_weight, s, kind, norm, dim,
                                       ((self.first, self.first + size),), alloc=alloc)
                    self._plane_views[key] = t
                    setattr(layer, f"_pqx_moe_{shard_id}_{norm}_{local}", t)
            elif s.quant_format in NATIVE_FORMATS:
                t = load_native_shard(param, loaded_weight, s, kind, dim, ((self.first, self.first + self.inter_logical),))
                self._native_tensors.setdefault((shard_id, local), {})[norm] = t
                layer.register_buffer(f"_pqx_moe_{shard_id}_{norm}_{local}", t, persistent=False)
            else:
                # Plain BF16 expert weight: [N, K], dim=1 slices rows (w1/w3), dim=0 slices cols (w2).
                require(loaded_weight.dtype == torch.bfloat16
                        and tuple(loaded_weight.shape) == (s.out_pad, s.in_pad)
                        and not loaded_weight.is_neg() and not loaded_weight.is_conj(),
                        f"{s.name} invalid BF16 expert weight")
                start, end = self.first, self.first + self.inter_logical
                sliced = loaded_weight[start:end, :] if dim == 1 else loaded_weight[:, start:end]
                t = sliced.to(device=param.device, dtype=self._params_dtype, copy=True,
                              memory_format=torch.contiguous_format)
                self._bf16_weights[shard_id, local] = t
                layer.register_buffer(f"_pqx_moe_{shard_id}_weight_{local}", t, persistent=False)

            if self.config:
                self.config._record_shard(s, kind, f"{self.prefix}.{group}_{kind}", shard_id)
            self.loaded.add(key)
            return True if return_success else None

        return weight_loader

    def _layer_device(self, layer) -> torch.device:
        for _, p in layer.named_parameters(recurse=False):
            return p.device
        raise ValueError(f"{self.prefix} missing registered MoE weight parameter")

    def _can_use_native_fp_moe_plan(self, local: int, e: int, native_fp_mod) -> bool:
        if native_fp_mod is None or not callable(getattr(native_fp_mod, "NativeFpMoePlan", None)):
            return False
        role_list = ("w1", "w3", "w2") if self.gated else ("w1", "w2")
        leaves = [self.shards[r, e][0] for r in role_list]
        for leaf in leaves:
            if leaf.quant_format not in NATIVE_FORMATS and leaf.quant_format != "bf16":
                return False
            if leaf.quant_format in NATIVE_FORMATS and leaf.plan.is_rotated:
                return False
        fmts = [_native_fp_moe_fmt(leaf, self._params_dtype) for leaf in leaves]
        if len(set(fmts)) != 1:
            return False
        fmt, strat = fmts[0]
        # P0-1: WS-16 fused gate_up indexes block-FP8 scales by (row >> 7). When I % 128 != 0,
        # concatenating separately blocked gate and up scales misaligns up rows onto gate blocks.
        # Route such experts to Bucket C where gate and up execute with independent scale grids.
        if self.gated and fmt == "fp8_e4m3_block" and (self.inter_logical % PAD_TO) != 0:
            return False
        if fmt == "nvfp4" and self.gated:
            g1 = self._native_tensors["w1", local]["weight_global_scale"]
            g3 = self._native_tensors["w3", local]["weight_global_scale"]
            if not torch.equal(g1, g3):
                return False
        return True

    def process_weights_after_loading(self, layer):
        self._ready = layer._pqx_ready = False
        layer._pqx_routes = ()
        missing = self._expected - self.loaded
        if missing:
            raise ValueError(f"{self.prefix} missing {len(missing)} expert shards including {min(missing)}")
        if self.config:
            self.config.verify_complete_consumption()
        g2l = self._read_expert_map(layer)
        if g2l != self._expert_map:
            raise ValueError(f"{self.prefix} global to local expert map changed after create_weights")

        device = self._device = self._layer_device(layer)
        self._utq_handle = None
        self._native_fp_plan = None
        self._general_experts = {}  # local_id -> dict(w1=..., w3=..., w2=...)
        self._general_g2l_map = {}  # global_expert_id -> bucket_c_local_idx (CPU dict, 0 B GPU overhead)
        self._role_utq_handles = []
        layer._pqx_utq1_plans = ()
        layer._pqx_native_fp_plans = ()
        if self._has_utq1:
            layer._pqx_utq1_workspace = self._utq_pool

        if not self.local_num_experts:
            self._ready = layer._pqx_ready = True
            return

        profile = (getattr(self.config, "_hardware_profile", None) if self.config else None) or detect_hardware_profile(device)
        native_fp_mod = get_native_fp(device) if profile.has_native_fp else None
        native_registry = self.config.native if self.config else None
        role_order = ("w1", "w3", "w2") if self.gated else ("w1", "w2")
        ranks = dict(tp_rank=getattr(self.moe, "tp_rank", 0) or 0, tp_size=getattr(self.moe, "tp_size", 1) or 1)
        identity = dict(sidecar_sha256=getattr(getattr(self.config, "checkpoint", None), "sidecar_sha256", ""), **ranks)

        # Partition local experts into disjoint execution cohorts:
        #   Bucket A: all-trellis experts (served by Utq1MoePlan)
        #   Bucket B: homogeneous unrotated native/bf16 experts (served by NativeFpMoePlan when installed)
        #   Bucket C: general heterogeneous / rotated / stock-delegated experts
        bucket_a = []
        bucket_b = []
        bucket_c = []
        for e in self._active_experts:
            local = g2l[e]
            leaves = [self.shards[r, e][0] for r in role_order]
            if all(leaf.quant_format in LEAF_TRELLIS_FORMATS for leaf in leaves):
                bucket_a.append((e, local))
            elif self._can_use_native_fp_moe_plan(local, e, native_fp_mod):
                bucket_b.append((e, local))
            else:
                bucket_c.append((e, local))

        # P1-8: Bucket C uses host routing and is incompatible with CUDA/HIP graph capture.
        # Refuse fail-closed at bind time before allocating Bucket A/B plans or marking the layer ready.
        if bucket_c:
            cg_reason = _cudagraph_capture_config_reason()
            if cg_reason is not None:
                bucket_c_ids = [e for e, _ in bucket_c]
                raise RuntimeError(
                    f"{self.prefix}: Bucket C heterogeneous/unfused MoE dispatch (experts={bucket_c_ids}) "
                    f"uses host routing and is not CUDA/HIP graph capture-safe, but active vLLM config "
                    f"enables graph capture ({cg_reason}); pass --enforce-eager, set cudagraph_mode=NONE, "
                    f"or place all experts in Bucket A/B"
                )

        routes = []

        # --- Bucket A: UTQ1/Trellis MoE Plan ---
        if bucket_a:
            require(self._native_activation in _ACTIVATIONS,
                    f"{self.prefix} Bucket A UTQ1/trellis does not support activation {self._native_activation!r}")
            _outside_capture()
            ops.get_utq_ext(device)
            g2l_a = [-1] * self.global_num_experts
            for idx, (e, _) in enumerate(bucket_a):
                g2l_a[e] = idx
            g2l_a_t = _keep(layer, "g2l_utq1", torch.tensor(g2l_a, dtype=torch.long, device=device))
            trellises, su, sv, codecs, rates, rotations = [], [], [], [], [], []
            codec_names = set()
            for e, local in bucket_a:
                for role in role_order:
                    leaf, _ = self.shards[role, e]
                    codec_name = "mul1" if leaf.quant_format == QUANT_FORMAT_EXL3 else leaf.quant_format
                    codec_names.add(codec_name)
                    routes.append((codec_name, "native"))
                    for planes, kind in zip((trellises, su, sv), _PLANES):
                        planes.append(self._plane_views[role, kind, local])
                    codecs.append(int(leaf.quant_format == QUANT_FORMAT_UTQ1))
                    rates.append(int(2 * leaf.bits_per_weight))
                    rotations.append(_ROTATION_CODES[leaf.rotation["sides"]])
            _, rows = ops.utq1_capture_bounds()
            self._utq_handle = ops.prepare_utq1_moe(
                trellises, su, sv, codecs, rates, rotations, g2l_a_t,
                self.hidden_size, self.inter_logical, self.topk,
                self._native_activation, self.act_limit, self._utq_pool,
                rows=rows, codecs=tuple(sorted(codec_names)), prefix=self.prefix,
                ep_rank=getattr(self.moe, "ep_rank", 0) or 0, ep_size=getattr(self.moe, "ep_size", 1) or 1, **identity,
            )
            ops.register_custom_ops()

        # --- Bucket B: NativeFpMoePlan (WS-16 ABI v1) ---
        if bucket_b:
            g2l_b = [-1] * self.global_num_experts
            for idx, (e, _) in enumerate(bucket_b):
                g2l_b[e] = idx
            g2l_b_t = _keep(layer, "g2l_native_fp", torch.tensor(g2l_b, dtype=torch.int32, device=device))
            gu_w, gu_s, d_w, d_s = [], [], [], []
            gu_gs, d_gs, fmts, strategies = [], [], [], []
            for idx, (e, local) in enumerate(bucket_b):
                s1 = self.shards["w1", e][0]
                fmt, strat = _native_fp_moe_fmt(s1, self._params_dtype)
                fmts.append(fmt)
                strategies.append(strat)
                for role in role_order:
                    routes.append((s1.quant_format, "plain" if s1.quant_format == "bf16" else "native"))
                if fmt in ("bf16", "fp16"):
                    w1 = self._bf16_weights["w1", local]
                    w_gu = torch.cat([w1, self._bf16_weights["w3", local]], dim=0).contiguous() if self.gated else w1
                    w_dn = self._bf16_weights["w2", local]
                    # Register fused/retained Bucket B weights explicitly so resident_tensors(layer) is 0-byte exact.
                    if self.gated:
                        w_gu = _keep(layer, f"nfp_gu_w_{idx}", w_gu)
                    gu_w.append(w_gu)
                    gu_s.append(None)
                    gu_gs.append(None)
                    d_w.append(w_dn)
                    d_s.append(None)
                    d_gs.append(None)
                else:
                    w_key = "weight_packed" if s1.quant_format in ("nvfp4", "mxfp4") else "weight"
                    s_key = s1.plan.weight_scale_name
                    t1 = self._native_tensors["w1", local]
                    t2 = self._native_tensors["w2", local]
                    if self.gated:
                        t3 = self._native_tensors["w3", local]
                        w_gu = _keep(layer, f"nfp_gu_w_{idx}", torch.cat([t1[w_key], t3[w_key]], dim=0).contiguous())
                        s_gu = _keep(layer, f"nfp_gu_s_{idx}", torch.cat([t1[s_key], t3[s_key]], dim=0).contiguous())
                        gs_gu = t1.get("weight_global_scale")
                        if gs_gu is not None:
                            gs_gu = _keep(layer, f"nfp_gu_gs_{idx}", gs_gu)
                    else:
                        w_gu = t1[w_key]
                        s_gu = t1[s_key]
                        gs_gu = t1.get("weight_global_scale")
                    gu_w.append(w_gu)
                    gu_s.append(s_gu)
                    gu_gs.append(gs_gu)
                    d_w.append(t2[w_key])
                    d_s.append(t2[s_key])
                    d_gs.append(t2.get("weight_global_scale"))
            # P0-2: preserve exact activation formula (never remap limited "silu" to "swiglu_oai").
            act_map = {
                "silu": "silu",
                "swiglu_oai": "swiglu_oai",
                "gelu": "gelu",
                "gelu_tanh": "gelu",
                "relu2": "relu2",
            }
            self._native_fp_plan = native_fp_mod.NativeFpMoePlan(
                gu_w, gu_s, d_w, d_s,
                expert_formats=fmts,
                gate_up_global_scales=gu_gs,
                down_global_scales=d_gs,
                scale_strategies=strategies,
                activation=act_map[self.act_name],
                limit=float(self.act_limit),
                g2l=g2l_b_t,
                validate_scales=False,
            )
            layer._pqx_native_fp_plans = (self._native_fp_plan,)
            # P0-3: reserve capture-bound workspace on the stream-keyed workspace pool before capture.
            _, max_rows = ops.utq1_capture_bounds()
            cap_bytes = max(int(self._native_fp_plan.workspace_bytes(max_rows, self.topk)), 512)
            self._native_ws_pool.reserve(device, cap_bytes)
            # Release superseded staging buffers and drop dict references so zero duplicate storage persists.
            for _, local in bucket_b:
                if self.gated:
                    for role in ("w1", "w3"):
                        for kind in list(self._native_tensors.get((role, local), ())):
                            buf_name = f"_pqx_moe_{role}_{kind}_{local}"
                            if buf_name in layer._buffers:
                                del layer._buffers[buf_name]
                        buf_bf16 = f"_pqx_moe_{role}_weight_{local}"
                        if buf_bf16 in layer._buffers:
                            del layer._buffers[buf_bf16]
                        self._native_tensors.pop((role, local), None)
                        self._bf16_weights.pop((role, local), None)
                else:
                    self._native_tensors.pop(("w1", local), None)
                    self._bf16_weights.pop(("w1", local), None)
                self._native_tensors.pop(("w2", local), None)
                self._bf16_weights.pop(("w2", local), None)

        # --- Bucket C: General per-expert / per-role heterogeneous cohort ---
        if bucket_c:
            for idx, (e, local) in enumerate(bucket_c):
                self._general_g2l_map[e] = idx
                role_runners = {}
                for role in role_order:
                    leaf, _ = self.shards[role, e]
                    in_dim, out_dim = (self.inter_logical, self.hidden_size) if role == "w2" else (self.hidden_size, self.inter_logical)
                    if leaf.quant_format in NATIVE_FORMATS:
                        role_tensors = self._native_tensors[role, local]
                        before_keys = set(role_tensors)
                        runner = build_native_slice_runner(
                            leaf, layer, f"moe_{role}_{local}", device, in_dim, out_dim, self._params_dtype,
                            profile=profile, native_registry=native_registry,
                            prefix=f"{self.prefix}.{e}.{role}",
                            tensors=role_tensors,
                        )
                        if runner.plan.decode_backend == "stock_vllm":
                            # Only remove staging buffers for keys actually transferred to stock_layer;
                            # keep suh/svh registered on layer while runner owns them (P1-5).
                            transferred = before_keys - set(role_tensors)
                            for kind in transferred:
                                buf_name = f"_pqx_moe_{role}_{kind}_{local}"
                                if buf_name in layer._buffers:
                                    del layer._buffers[buf_name]
                        self._native_tensors.pop((role, local), None)
                        role_runners[role] = ("native", runner)
                        routes.append((leaf.quant_format, runner.route_kind))
                    elif leaf.quant_format == "bf16":
                        role_runners[role] = ("bf16", self._bf16_weights.pop((role, local)))
                        routes.append(("bf16", "plain"))
                    elif leaf.quant_format == QUANT_FORMAT_UTQ1:
                        ops.get_utq_ext(device)
                        _, rows = ops.utq1_capture_bounds()
                        planes = tuple(self._plane_views[role, p, local] for p in _PLANES)
                        handle = ops.prepare_utq1_linear(
                            (planes[0],), (planes[1],), (planes[2],), (leaf.plan.k2,),
                            self._utq_pool, rows=rows, head=False, prefix=leaf.name, **identity,
                        )
                        self._role_utq_handles.append(handle)
                        role_runners[role] = ("utq1", (handle, out_dim))
                        routes.append(("utq1", "native"))
                    else:
                        raise NotImplementedError(
                            f"{leaf.name} mixed-role legacy trellis expert requires uniform trellis expert"
                        )
                self._general_experts[idx] = role_runners
            self._general_count = len(bucket_c)

        all_utq_plans = []
        if self._utq_handle is not None:
            all_utq_plans.append(self._utq_handle)
        all_utq_plans.extend(self._role_utq_handles)
        if all_utq_plans:
            layer._pqx_utq1_plans = tuple(all_utq_plans)
            ops.register_custom_ops()

        layer._pqx_routes = tuple(routes)
        self._ready = layer._pqx_ready = True

    def _run_role(self, runner_entry, x: torch.Tensor) -> torch.Tensor:
        kind, obj = runner_entry
        if kind == "native":
            return obj.apply(x)
        if kind == "bf16":
            return F.linear(x, obj)
        handle, width = obj
        kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
        return kernel.pqx_utq1_linear_fwd(x, handle.plan_id, width, False, None)

    def _apply_general(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        if ops._capturing(x):
            raise RuntimeError(
                f"{self.prefix}: Bucket C heterogeneous/unfused MoE dispatch uses host routing and is "
                f"not CUDA/HIP graph capture-safe; run eager or place all experts in Bucket A/B"
            )
        bsz = x.shape[0]
        if bsz == 0:
            return x.new_empty((0, self.hidden_size))
        ids_cpu = topk_ids.detach().to("cpu", non_blocking=False).tolist()
        w_flat = topk_weights.float()
        buckets_tok: list[list[int]] = [[] for _ in range(self._general_count)]
        buckets_slot: list[list[int]] = [[] for _ in range(self._general_count)]
        g2l_map = self._general_g2l_map
        for t_idx, row in enumerate(ids_cpu):
            for k_idx, eid in enumerate(row):
                local_idx = g2l_map.get(eid)
                if local_idx is not None:
                    buckets_tok[local_idx].append(t_idx)
                    buckets_slot[local_idx].append(t_idx * self.topk + k_idx)

        acc = x.new_zeros((bsz, self.hidden_size), dtype=torch.float32)
        flat_w = w_flat.reshape(-1)
        for local_idx, tok_list in enumerate(buckets_tok):
            if not tok_list:
                continue
            tok_e = torch.tensor(tok_list, dtype=torch.long, device=x.device)
            slot_e = torch.tensor(buckets_slot[local_idx], dtype=torch.long, device=x.device)
            w_e = flat_w.index_select(0, slot_e)
            nz = w_e != 0
            if not bool(nz.any().item()):
                continue
            if not bool(nz.all().item()):
                tok_e = tok_e[nz]
                w_e = w_e[nz]
            x_e = x.index_select(0, tok_e).contiguous()
            runners = self._general_experts[local_idx]
            g = self._run_role(runners["w1"], x_e)
            u = self._run_role(runners["w3"], x_e) if self.gated else None
            mid = _apply_activation(g, u, self.act_name, self.act_limit).to(x.dtype)
            y_e = self._run_role(runners["w2"], mid).float() * w_e.unsqueeze(-1)
            acc.index_add_(0, tok_e, y_e)
        return acc.to(x.dtype)

    def _apply_native_fp_plan(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        if bsz == 0:
            return x.new_empty((0, self.hidden_size))
        capturing = ops._capturing(x)
        if capturing:
            # P1-8: Bucket B prefill synchronizes counts D2H (breaks graph capture); force pure-device decode.
            if bsz * self.topk > 65535:
                raise RuntimeError(
                    f"{self.prefix}: Bucket B NativeFpMoePlan cannot execute M*topk={bsz * self.topk} > 65535 "
                    f"under CUDA/HIP graph capture (prefill requires D2H routing sync)"
                )
            backend = "decode"
        else:
            backend = "auto"
        need = max(int(self._native_fp_plan.workspace_bytes(bsz, self.topk)), 512)
        work = self._native_ws_pool.workspace(x, need, capturing=capturing)
        out = x.new_zeros((bsz, self.hidden_size))
        self._native_fp_plan.run_into(x, topk_ids, topk_weights, out, work, backend=backend)
        return out

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        if not self._ready or not layer._pqx_ready:
            raise ValueError(f"{self.prefix} weights are not ready")
        if x.ndim != 2 or x.shape[1] != self.hidden_size or x.dtype not in _INPUT_DTYPES:
            raise ValueError(f"{self.prefix} expected FP16 or BF16 input of width {self.hidden_size}")
        bsz = x.shape[0]
        if (topk_ids.shape != (bsz, self.topk) or topk_weights.shape != topk_ids.shape
                or topk_ids.dtype not in (torch.int32, torch.int64)
                or topk_weights.dtype not in (torch.half, torch.bfloat16, torch.float32)
                or not (x.device == topk_ids.device == topk_weights.device == self._device)):
            raise ValueError(
                f"{self.prefix} expected int32/int64 topk_ids and float16/bfloat16/float32 topk_weights "
                f"of shape {(bsz, self.topk)} on {self._device}"
            )
        if bsz == 0 or not self.local_num_experts:
            return x.new_zeros((bsz, self.hidden_size))
        if self._general_experts and ops._capturing(x):
            raise RuntimeError(
                f"{self.prefix}: Bucket C heterogeneous/unfused MoE dispatch uses host routing and is "
                f"not CUDA/HIP graph capture-safe; run eager or place all experts in Bucket A/B"
            )

        partials = []
        if self._utq_handle is not None:
            kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
            partials.append(kernel.pqx_utq1_moe_fwd(x, topk_ids, topk_weights, self._utq_handle.plan_id))
        if self._native_fp_plan is not None:
            partials.append(self._apply_native_fp_plan(x, topk_ids, topk_weights))
        if self._general_experts:
            partials.append(self._apply_general(x, topk_ids, topk_weights))

        if not partials:
            return x.new_zeros((bsz, self.hidden_size))
        if len(partials) == 1:
            return partials[0]
        total = partials[0].float()
        for part in partials[1:]:
            total = total + part.float()
        return total.to(x.dtype)
