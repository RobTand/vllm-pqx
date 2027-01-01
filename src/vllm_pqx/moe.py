"""PQX URTQ1 and DSV4.1 MXFP4 and MXL1 experts. The router supplies global expert IDs."""

import math

import torch
from torch import nn
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.utils import set_weight_attrs

from . import mxl1, ops
from .native_dispatch import load_mx_shard, load_mxl1_shard
from .runtime_contract import MOE_BOUNDARIES, MX_MOE_PASS_ROWS, SLAB_ALIGNMENT as _MOE_SLAB_ALIGN, aligned_slab_slot, require_mx_ep
from .spec_ext import MOE_BOUNDARY_TOKENS, MOE_REFERENCE_TOKEN, MXFP4, MXL1, QUANT_FORMAT_URTQ1, TILE, URTQ1_WEIGHT, require
from .tp_spans import require_tp

# Native MoE kernels implement tanh-approximate GELU (not exact erf GELU).
_ACTIVATIONS = {"silu": (0, "silu", True), "gelu_tanh": (1, "gelu", True),
                "relu2_no_mul": (2, "relu2", False)}
_PLANES = ("trellis", "suh", "svh")
_MX = {"weight": "weight", "scale": "scale"}
_ROLE_ALIASES = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
_ROTATION_CODES = {"none": 0, "in_only": 1, "out_only": 2, "in_out": 3}
_PQX_EXPERT_SUFFIXES = frozenset((URTQ1_WEIGHT, "ext.trellis", "urtq1", "su", "sv"))
_INPUT_DTYPES = (torch.half, torch.bfloat16)


def _local_id(layer, expert_id):
    mapper = getattr(layer, "_map_global_expert_id_to_local_expert_id", None)
    return mapper(expert_id) if mapper is not None else expert_id


def _has_pqx_suffix(name):
    return any(name == suffix or name.endswith("." + suffix) for suffix in _PQX_EXPERT_SUFFIXES)


def _keep(layer, name, tensor):
    layer.register_buffer("_pqx_moe_" + name, tensor, persistent=False)
    return tensor


class _MoESlabArena:
    """Carve 256 B aligned expert planes from one exact device slab per MoE layer.

    Allocates a single contiguous uint8 buffer sized to the exact sum of aligned plane slots
    (0 B base slack, no 128 MiB chunk cap, 0 B tail fragmentation). On CUDA/HIP PyTorch's caching
    allocator guarantees >= 512 B base alignment, verified fail-closed against _MOE_SLAB_ALIGN.
    The layer keeps the slab as a non-persistent buffer."""

    def __init__(self, layer, sizes):
        """sizes: the aligned byte size of each plane the loaders will request."""
        self.layer, self.total, self.slab, self.offset = layer, sum(sizes), None, 0

    def _alloc_slab(self, device):
        slab = torch.empty(self.total, dtype=torch.uint8, device=device)
        require(device.type != "cuda" or slab.data_ptr() % _MOE_SLAB_ALIGN == 0,
                "MoE slab base pointer is not 256 B aligned on CUDA")
        self.layer.register_buffer("_pqx_moe_slab_0", slab, persistent=False)
        return slab

    def __call__(self, shape, dtype, device):
        nbytes = math.prod(shape) * dtype.itemsize
        need = aligned_slab_slot(nbytes)
        if self.slab is None:
            self.slab = self._alloc_slab(device)
        else:
            require(self.slab.device == device, "MoE slab planes must share one device")
        require(self.offset + need <= self.total, "MoE slab allocation exceeds planned size")
        start = self.offset
        self.offset += need
        return self.slab[start:start + nbytes].view(dtype).view(shape)


def _is_capturing(x=None):
    if x is not None and x.is_cuda:
        return ops._capturing(x)
    return ((x is not None and ops._capturing(x))
            or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()))


def _outside_capture(message="PQX MoE plan creation requires execution outside CUDA graph capture", x=None):
    if _is_capturing(x):
        raise RuntimeError(message)


class PqxMoEMethod(FusedMoEMethodBase):
    is_monolithic = supports_eplb = False
    supports_swiglu_limit = True

    def __init__(self, moe, expert_leaves, *, prefix="", config=None):
        super().__init__(moe)
        self.prefix, self.config = prefix, config
        self.leaves, self.shards = expert_leaves, {}
        self._urtq1 = True
        self._urtq_pool = config._urtq_pool if config else ops.Urtq1WorkspacePool()
        self.global_num_experts, self.local_num_experts = moe.num_experts, moe.num_local_experts
        self.topk = moe.experts_per_token
        if not (0 <= self.local_num_experts <= self.global_num_experts
                and self.global_num_experts > 0 and 1 <= self.topk <= 32):
            raise ValueError(f"{prefix} invalid expert count or topk (PQX gather supports 1..32)")
        activation = getattr(moe.activation, "value", moe.activation)
        if activation not in _ACTIVATIONS:
            raise NotImplementedError(f"{prefix} unsupported activation {activation}")
        self.act_id, self.act_name, self.gated = _ACTIVATIONS[activation]
        self._native_activation = activation
        self._ready = False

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
                limits[value] = ops.moe_swiglu_limit(value)
        if len(limits) > 1:
            raise ValueError(f"{self.prefix} conflicting swiglu_limit")
        if any(limits.values()) and not (self.act_name == "silu" and self.gated):
            raise NotImplementedError(f"{self.prefix} swiglu_limit requires silu activation")
        self.swiglu_limit = next(iter(limits.values()), None)
        self.act_limit = self.swiglu_limit or 0.0
        self.boundary = next(iter(self.config.checkpoint.must_understand & MOE_BOUNDARY_TOKENS), None) if self.config else None
        if self.boundary:
            limit = MOE_BOUNDARIES[self.boundary]["activation_limit"]
            require(self.act_name == "silu" and self.gated and self.act_limit == limit, f"{self.prefix} {self.boundary} needs gated silu with a limit of {limit:g}")
            require(getattr(self.moe, "in_dtype", torch.bfloat16) == torch.bfloat16, f"{self.prefix} {self.boundary} needs BF16 inputs")
            require(self.config.joins_moe_fp32, f"{self.prefix} {self.boundary} needs a model that adds the expert sums in FP32")
            require(self.boundary != MOE_REFERENCE_TOKEN or getattr(self.moe, "tp_size", 1) == 1,
                    f"{self.prefix} {MOE_REFERENCE_TOKEN} rounds complete expert outputs, and a TP rank holds a part of each. "
                    f"Use pipeline parallelism or an artifact with another boundary")
        up = getattr(layer, "ckpt_up_proj_name", "up_proj" if self.gated else None)
        if self.gated != (up is not None) or self.gated != self.moe.is_act_and_mul:
            raise ValueError(f"{self.prefix} activation and up projection disagree")
        roles = {"w1": getattr(layer, "ckpt_gate_proj_name", "gate_proj"),
                 "w2": getattr(layer, "ckpt_down_proj_name", "down_proj")}
        if self.gated:
            roles["w3"] = up
        aliases = {r: {p, r, _ROLE_ALIASES[r]} for r, p in roles.items()}
        require(sum(map(len, aliases.values())) == len(set().union(*aliases.values())),
                f"{self.prefix} ambiguous expert role names")
        self._abi2 = ops.uses_abi2(self.leaves.values())
        shards, rates, self._mx, self._mxl1 = {}, [], set(), set()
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
                packed = s.quant_format in (MXFP4, MXL1)
                require(not s.is_ring_embedding and (s.quant_format == QUANT_FORMAT_URTQ1 or packed and self.boundary),
                        f"{name} expected a urtq1 expert leaf")
                shards[role, e] = s, mxl1.KINDS if s.quant_format == MXL1 else _MX if packed else ops.wire_kinds(s)
            formats = {shards[r, e][0].quant_format for r in roles}
            if MXFP4 in formats:
                require(len(formats) == 1, f"{self.prefix}.{e} MXFP4 needs a complete expert")
                self._mx.add(e)
                rates.append((None, None))
                continue
            if MXL1 in formats:
                require(len(formats) == 1, f"{self.prefix}.{e} MXL1 needs a complete expert")
                self._mxl1.add(e)
                gate, up, down = (shards[r, e][0].bits_per_weight for r in ("w1", "w3", "w2"))
                if gate != up:
                    require("split_gate_up_k" in self.config.checkpoint.must_understand, f"{self.prefix}.{e} undeclared split_gate_up_k")
                rates.append((MXL1, gate, up, down))
                continue
            gate, down = shards["w1", e][0].plan, shards["w2", e][0].plan
            if self.config and self.gated and gate.k4 != shards["w3", e][0].plan.k4:
                require("split_gate_up_k" in self.config.checkpoint.must_understand,
                        f"{self.prefix}.{e} undeclared split_gate_up_k")
            rates.append((gate.k4, down.k4) if self._abi2 else (gate.k2, down.k2))
        if len(shards) != len(self.leaves) or len(set(roles.values())) != len(roles):
            raise ValueError(f"{self.prefix} unexpected expert projections")
        self._packed = self._mx | self._mxl1
        if self._packed:
            require_mx_ep(getattr(self.moe, "ep_size", 1), complete=self.local_num_experts == self.global_num_experts)
        self.is_mixed = len(set(rates)) > 1
        mixed_up = self.gated and len({shards["w3", e][0].plan.k4 for e in range(self.global_num_experts) if e not in self._packed}) > 1
        if self.config and (self.is_mixed or mixed_up):
            require("per_expert_mixed_k" in self.config.checkpoint.must_understand,
                    f"{self.prefix} undeclared per_expert_mixed_k")
        self.roles, self.shards, self.rates = roles, shards, rates
        self._proj_by_len = tuple(sorted(((proj, role) for role, projs in aliases.items() for proj in projs),
                                         key=lambda item: (-len(item[0]), item[0])))

    def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition,
                       params_dtype, **extra_weight_attrs):
        size, rank = getattr(self.moe, "tp_size", 1), getattr(self.moe, "tp_rank", 0)
        require_tp(rank, size)
        if not self.shards:
            self.bind(layer)
        require(params_dtype in ((torch.bfloat16,) if self.boundary else _INPUT_DTYPES), f"{self.prefix} expected FP16 or BF16 params_dtype")
        if self._mxl1:
            ops.require_mxl1_moe(torch.get_default_device())
        if self.boundary and len(self._packed) < self.global_num_experts:
            name = "Urtq1MoePlanV2" if self._abi2 else "Urtq1MoePlan"
            ops.require_keywords(ops.get_urtq_ext(torch.get_default_device()), name)
        self._params_dtype = params_dtype
        width = intermediate_size_per_partition
        if num_experts != self.local_num_experts or type(width) is not int or width <= 0:
            raise ValueError(f"{self.prefix} invalid local expert count or TP partition")
        if hidden_size <= 0:
            raise ValueError(f"{self.prefix} invalid hidden_size {hidden_size}")
        self.first = rank * width
        self.hidden_size, self.hi = hidden_size, ops.pad_128(hidden_size)
        self.inter_logical, self.inter = width, ops.pad_128(width)
        params = {}
        for (role, _), (s, kinds) in self.shards.items():
            full = (width * size, hidden_size) if role == "w2" else (hidden_size, width * size)
            if (s.in_pad, s.out_pad) != full or (s.logical_shape and tuple(s.logical_shape) != full):
                raise ValueError(f"{s.name} shape does not match {full}")
            alignment = 32 if s.quant_format in (MXFP4, MXL1) else TILE
            require(all(n % alignment == 0 for n in (hidden_size, width, self.first)),
                    f"{s.name} {s.quant_format}_unaligned_shard")
            group = "w2" if role == "w2" else "w13"
            for kind in kinds:
                params[group, kind] = torch.uint8 if kind in _MX else ops.WIRE_DTYPES[kind]
        self._expert_map = self._read_expert_map(layer)
        if self.config:
            self.config.assign_remote((k for (_, e), (s, _) in self.shards.items() if self._expert_map[e] == -1 for k in s.stored_tensors),
                                      "another expert rank")
        layer._pqx_ready = False
        self.loaded, self._plane_views = set(), {}
        role_order = ("w1", "w3", "w2") if self.gated else ("w1", "w2")
        self._active_experts = tuple(e for _, e in sorted((i, e) for e, i in enumerate(self._expert_map) if i != -1))
        self._ordered_roles = tuple((r, e) for e in self._active_experts for r in role_order)
        self._expected = {(role, norm, self._expert_map[e]) for role, e in self._ordered_roles
                          for norm in self.shards[role, e][1].values()}
        self._arena = _MoESlabArena(layer, (aligned_slab_slot(math.prod(shape) * dtype.itemsize)
                                          for _, shape, dtype in self._planes()))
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
                    if suffix in _PQX_EXPERT_SUFFIXES or suffix in mxl1.KINDS or self._mx and suffix in _MX:
                        e = int(expert_str)
                        entry = self.shards.get((role, e))
                        tail = f"{e}.{proj}"
                        if entry and entry[0].name != tail and not entry[0].name.endswith(f".{tail}"):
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
                    kind = URTQ1_WEIGHT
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
        """Local (TP-sliced) shape of one expert plane."""
        s = self.shards[role, expert][0]
        d, n = (self.inter_logical, self.hidden_size) if role == "w2" else (self.hidden_size, self.inter_logical)
        if expert in self._mxl1:
            return d // TILE, n // TILE, int(s.bits_per_weight * 16)
        if expert in self._mx:
            return n, d // (2 if plane == "weight" else 32)
        if plane == "trellis":
            return d // TILE, n // TILE, s.plan.tile_words
        return (d,) if plane == "suh" else (n,)

    def _planes(self):
        # Preserve local-ID and gate/up/down order even if the checkpoint arrives in another order.
        for role, e in self._ordered_roles:
            s, _ = self.shards[role, e]
            local = self._expert_map[e]
            for plane in (("mxl1_trellis",) if e in self._mxl1 else _MX if e in self._mx else _PLANES):
                dtype = torch.uint8 if e in self._mx else ops.WIRE_DTYPES[plane]
                if plane in ("suh", "svh") and s.rotation["scale_dtype"] == "bf16":
                    dtype = torch.bfloat16
                yield (role, plane, local), self._plane_shape(role, plane, e), dtype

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
            if kind == "urtq1":
                ops.validate_urtq1_marker(loaded_weight, s.name)
            else:
                dim = 0 if group == "w2" else 1
                if not self._plane_views:
                    self._plane_views = {k: self._arena(shape, dtype, param.device) for k, shape, dtype in self._planes()}
                slot = None if kind == "mxl1_plane" else self._plane_views[key]

                def alloc(shape, dtype, device):
                    require(slot.shape == shape and slot.dtype == dtype and slot.device == device,
                            f"{s.name} unexpected expert plane storage")
                    return slot

                ranges = ((self.first, self.first + self.inter_logical),)
                t = (load_mxl1_shard(param, loaded_weight, s, kind, dim, ranges, slot=slot) if kind in mxl1.KINDS else
                     load_mx_shard(param, loaded_weight, s, kind, dim, ranges, slot=slot) if kind in _MX else
                     ops.load_shard(param, loaded_weight, s, kind, norm, dim, ranges, alloc=alloc))
            if self.config:
                self.config._record_shard(s, kind, f"{self.prefix}.{group}_{kind}", shard_id, held=None if kind == "urtq1" else t)
            if kind != "urtq1":
                # A plain attribute: the slab buffer owns the storage, so state_dict and named_buffers skip it.
                self._plane_views[key] = t
                if kind != "mxl1_plane":
                    setattr(layer, f"_pqx_moe_{shard_id}_{norm}_{local}", t)
            self.loaded.add(key)
            return True if return_success else None
        return weight_loader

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
        self._bind_plans(layer, g2l)
        self._ready = layer._pqx_ready = True

    def _bind_plans(self, layer, g2l):
        require(not getattr(layer, "_pqx_urtq1_plans", ())
                and not getattr(layer, "_pqx_mxl1_plans", ()) and not hasattr(layer, "_pqx_moe_mx_offsets"), f"{self.prefix} URTQ1 requires a fresh layer binding")
        ops.require_a16_role(self.prefix, "routed experts", (self.shards[key][0] for key in self._ordered_roles))
        _outside_capture()
        kind = "mxl1_trellis" if self._mxl1 else "weight" if self._mx else URTQ1_WEIGHT
        param = getattr(layer, f"w2_{kind}")
        device = self._device = param.device
        self._urtq_handle = self._mx_offsets = None
        self._mxl1_id = ""
        layer._pqx_urtq1_workspace = self._urtq_pool
        layer._pqx_urtq1_plans = ()
        if not self.local_num_experts:
            return
        urtq = {e: i for i, e in enumerate(e for e in self._active_experts if e not in self._packed)}
        sizes, rows = ops.urtq1_capture_bounds()
        if self._mxl1:
            experts = tuple(e for e in self._active_experts if e in self._mxl1)
            pairs = [(self._plane_views[r, "mxl1_trellis", g2l[e]], self._plane_views.pop((r, "mxl1_plane", g2l[e])))
                     for r, e in self._ordered_roles if e in self._mxl1]
            self._mxl1_id = ops.Mxl1Handle(layer, self.prefix, pairs, experts, global_num_experts=self.global_num_experts,
                                           topk=self.topk, act_limit=self.act_limit, round_expert=self.boundary == MOE_REFERENCE_TOKEN,
                                           pool=self._urtq_pool, rows=rows).plan_id
            self._mx_offsets = param.new_empty(0, dtype=torch.long)
        if self._mx:
            offsets = [self._plane_views["w1", "weight", local].storage_offset() if local >= 0 and e in self._mx else -1
                       for e, local in enumerate(g2l)]
            self._mx_offsets = _keep(layer, "mx_offsets", torch.tensor(offsets, dtype=torch.long, device=device))
        if urtq:
            self._bind_urtq1_plan(layer, urtq, rows)
        ops.register_custom_ops()
        key = ("moe", self.hidden_size, self.inter_logical, self.local_num_experts, self.topk,
               self._native_activation, self.act_limit, self.boundary, self._params_dtype, len(urtq), len(self._mxl1),
               device, ops.stream_id(device), tuple(self.rates) if self._abi2 else ())
        seen = self.config._warm_moe_keys if self.config else None
        if seen is None or key not in seen:
            with self._urtq_pool.suppress_dispatch():
                for m in sorted({1, min(rows, 5), *sizes}):
                    x = param.new_zeros((m, self.hidden_size), dtype=self._params_dtype)
                    ids = x.new_full((m, self.topk), self._active_experts[0], dtype=torch.int64)
                    self._run(layer, x, ids, torch.full_like(ids, 1 / self.topk, dtype=torch.float32))
            if seen is not None:
                seen.add(key)
        layer._pqx_routes = tuple((self.shards[key][0].quant_format, "native") for key in self._ordered_roles)

    def _bind_urtq1_plan(self, layer, urtq, rows):
        g2l = [urtq.get(e, -1) for e in range(self.global_num_experts)]
        g2l_tensor = _keep(layer, "g2l", torch.tensor(g2l, dtype=torch.long, device=self._device))
        trellises, su, sv, codecs, rates, rotations, names = [], [], [], [], [], [], []
        for role, e in self._ordered_roles:
            if e in self._packed:
                continue
            leaf, _ = self.shards[role, e]
            local = self._expert_map[e]
            for planes, kind in zip((trellises, su, sv), _PLANES):
                planes.append(self._plane_views[role, kind, local])
            codecs.append(1)
            rates.append(leaf.plan.k4)
            rotations.append(_ROTATION_CODES[leaf.rotation["sides"]])
            names.append(leaf.name)
        # A mixed layer needs each expert term before the FP32 sum in global ID order.
        topk = self.topk
        if self._mx_offsets is not None:
            rows, topk = min(rows, MX_MOE_PASS_ROWS) * self.topk, 1
        sidecar_sha256 = getattr(getattr(self.config, "checkpoint", None), "sidecar_sha256", "")
        tp_rank = getattr(self.moe, "tp_rank", 0)
        tp_size = getattr(self.moe, "tp_size", 1)
        ep_rank = getattr(self.moe, "ep_rank", 0)
        ep_size = getattr(self.moe, "ep_size", 1)
        self._urtq_handle = ops.prepare_urtq1_moe(
            trellises, su, sv, codecs, **ops.plan_rates(self._abi2, rates),
            rotation=rotations, g2l=g2l_tensor, h=self.hidden_size, i=self.inter_logical, topk=topk,
            activation=self._native_activation, limit=self.act_limit, pool=self._urtq_pool,
            names=names, rows=rows, codecs=("urtq1",), **(MOE_BOUNDARIES[self.boundary]["native"] if self.boundary else {}),
            sidecar_sha256=sidecar_sha256, prefix=self.prefix,
            tp_rank=0 if tp_rank is None else tp_rank,
            tp_size=1 if tp_size is None else tp_size,
            ep_rank=0 if ep_rank is None else ep_rank,
            ep_size=1 if ep_size is None else ep_size,
        )
        layer._pqx_urtq1_plans = (self._urtq_handle,)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
        if not self._ready or not layer._pqx_ready:
            raise ValueError(f"{self.prefix} weights are not ready")
        if x.ndim != 2 or x.shape[1] != self.hidden_size or x.dtype not in _INPUT_DTYPES or self.boundary and x.dtype != torch.bfloat16:
            raise ValueError(f"{self.prefix} expected {'BF16' if self.boundary else 'FP16 or BF16'} input of width {self.hidden_size}")
        if self._packed:
            require(topk_ids.shape == topk_weights.shape == (x.shape[0], self.topk), f"{self.prefix} invalid MX routing inputs")
        if not self.local_num_experts:
            require(x.device == self._device and topk_ids.device == topk_weights.device == x.device
                    and topk_ids.shape == topk_weights.shape == (x.shape[0], self.topk),
                    f"{self.prefix} invalid empty rank routing inputs")
            return torch.zeros_like(x, dtype=torch.float32 if self.boundary else x.dtype)
        if self.boundary:  # The plan adds in route order. The reference adds in the order of the global expert IDs.
            topk_ids, order = topk_ids.sort(dim=1)
            topk_weights = topk_weights.gather(1, order)
        return self._run(layer, x, topk_ids, topk_weights)

    def _run(self, layer, x, ids, weights):
        compiling = torch.compiler.is_compiling()
        kernel = torch.ops.vllm if compiling else ops
        if self._mx_offsets is None:
            out = kernel.pqx_urtq1_moe_fwd(x, ids, weights, ops.plan_ref(self._urtq_handle), bool(self.boundary))
            if not compiling and x.numel():
                self._urtq_pool.record_many(self._urtq_handle.codecs, "native")
            return out
        out = kernel.pqx_mxfp4_moe_fwd(x, ids, weights, layer._pqx_moe_slab_0, self._mx_offsets, self.inter_logical,
                                       self.boundary == MOE_REFERENCE_TOKEN, self._urtq_handle.plan_id if self._urtq_handle else "", self._mxl1_id)
        if not compiling:
            passes = len(range(0, len(x), MX_MOE_PASS_ROWS))
            codecs = tuple(fmt for fmt, group in ((MXFP4, self._mx), (MXL1, self._mxl1)) if group)
            if self._urtq_handle:
                codecs += self._urtq_handle.codecs
            self._urtq_pool.record_many(codecs * passes, "native")
        return out
