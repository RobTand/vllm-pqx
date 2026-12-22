"""Keep one packed matrix and pair of scales per checkpoint leaf."""

import itertools
from typing import NamedTuple

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearMethodBase, QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from . import ops, tp_spans
from ._runtime import env_with_fallback
from .delegate import load_stacked_bf16
from .hints import resolve_compute_hint
from .native_dispatch import (
    build_native_slice_runner,
    check_native_partition,
    detect_hardware_profile,
    load_native_shard,
    native_leaf_kinds,
    native_placeholder_dtype,
)
from .spec_ext import (
    DEFAULT_ACTIVATION_BITS,
    NATIVE_FORMATS,
    PAD_TO,
    QUANT_FORMAT_EXL3,
    QUANT_FORMAT_UTQ1,
    TILE,
    UTQ1_WEIGHT,
    assert_activation_precision_monotonic,
    factor_bf16_scales,
    require,
    resolve_fused_group_activation_bits,
)


_INPUT_DTYPES = (torch.bfloat16, torch.float16)
_RATES_PATHS = ("ext_rates", "ext_rates_reconstruct", "ext_rates_wide")
_stream_id = ops.stream_id


class _Projection(NamedTuple):
    k: float
    width: int
    fp32: bool
    prefill: str
    path: str
    sides: str
    gain: float
    ext_handle: object | None
    b: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    wide: bool  # the projection reads the unscaled BF16 input
    rates: bool  # an ExtRatesPlan serves the projection
    ext_gemm: object | None  # exl3_gemm bound at load for the direct decode path
    out_start: int  # first column of the projection in the stacked output
    out_end: int
    has_gain: bool  # gain != 1


class PqxLinearMethod(LinearMethodBase):
    def __init__(self, leaf_specs, *, prefix="", is_lm_head=False, config=None,
                 partition_modes=None, shard_id_map=None, shard_groups=None):
        self.leaf_specs, self.prefix = leaf_specs, prefix
        self.is_lm_head, self.config = is_lm_head, config
        self._utq1 = any(s.quant_format == QUANT_FORMAT_UTQ1 for s in leaf_specs)
        self._has_native = any(s.quant_format in NATIVE_FORMATS for s in leaf_specs)
        self._utq_pool = (config._utq_pool if config else ops.Utq1WorkspacePool()) if self._utq1 else None
        self._virtual_out = 0
        self.partition_modes, self.shard_groups = partition_modes, shard_groups
        self.shard_id_map = {"q": 0, "k": 1, "v": 2, None: 0} | (shard_id_map or {})
        self.rescale_mode = env_with_fallback("PQX_BF16_INPUT_RESCALE", "EXL3_BF16_INPUT_RESCALE", "auto")
        if self.rescale_mode not in ops.RESCALE_MODES:
            raise ValueError(f"unknown BF16 rescale mode {self.rescale_mode}")
        self._ready = False

    def tie_weights(self, layer, embed_tokens):
        if self.config and self.config._tied:
            raise ValueError("cannot tie quantized lm_head to embed_tokens")
        return layer

    def _check_outputs(self, layer, widths, full, modes, size, replicas):
        if isinstance(layer, QKVParallelLinear):
            attrs = ("head_size", "total_num_heads", "total_num_kv_heads", "num_heads", "num_kv_heads")
            present = [hasattr(layer, a) for a in attrs]
            if not any(present):
                return
            require(all(present), f"{self.prefix} incomplete QKV head attributes")
            h, total, kv, q, local = (getattr(layer, a) for a in attrs)
            v = getattr(layer, "v_head_size", None)
            v = h if v is None else v
            require(all(type(n) is int and n > 0 for n in (h, total, kv, q, local, v)),
                    f"{self.prefix} invalid QKV head dimensions")
            # QKV output_sizes counts KV replicas. Check the physical widths against the head counts.
            require(widths == (q * h, local * h, local * v) and full == (total * h, kv * h, kv * v)
                    and local * size == kv * replicas and min(local, replicas) == 1,
                    f"{self.prefix} QKV widths or KV replicas do not match head counts")
        elif (sizes := getattr(layer, "output_sizes", None)) is not None:
            require(len(sizes) == len(widths) and all(
                mode == "kv" or actual == n or (mode == "replicated" and actual == n * size)
                for actual, n, mode in zip(sizes, full, modes)), f"{self.prefix} output_sizes mismatch")

    def _partition(self, layer, spec, n, full_widths, modes):
        size, rank = getattr(layer, "tp_size", 1), getattr(layer, "tp_rank", 0)
        replicas = getattr(layer, "num_kv_head_replicas", 1)
        dim = 0 if modes == ("row",) else 1
        segments = tp_spans.partition_segments(full_widths, modes, rank, size, num_kv_head_replicas=replicas)
        total = sum(full_widths)
        full = (self.d, total) if dim else (total, n)
        if spec.quant_format in (QUANT_FORMAT_UTQ1, "bf16") or spec.quant_format in NATIVE_FORMATS:
            require(spec.logical_shape == full, f"{spec.name} shape does not match {full}")
            if spec.quant_format == QUANT_FORMAT_UTQ1:
                return dim, tp_spans.utq1_ranges(segments)
            if spec.quant_format in NATIVE_FORMATS:
                check_native_partition(spec, dim, segments, full_widths, total, self.prefix)
                return dim, tuple((first, first + width) for first, width in tp_spans.coalesce_segments(segments))
            require(dim == 1, f"{spec.name} BF16 stack needs column or replicated output")
            return dim, tuple((first, first + width) for first, width in tp_spans.coalesce_segments(segments))

        def unaligned(first, width):
            raise ValueError(f"{self.prefix} needs block_size={PAD_TO} alignment dim={dim} first={first} "
                             f"last={first + width} tp_size={size}. Use shard offsets and widths divisible "
                             f"by {PAD_TO} or replicate the layer or KV segment")

        # Test every split boundary before merging adjacent ranges, even on ranks that hide it.
        base = 0
        for (first, width), full_width in zip(segments, full_widths):
            if full_width > width and (base % PAD_TO or width % PAD_TO):
                unaligned(first, width)
            base += full_width
        ranges = tuple((first, ops.pad_128(first + width)) for first, width in tp_spans.coalesce_segments(segments))
        if ((spec.in_pad, spec.out_pad) != tuple(map(ops.pad_128, full))
                or (spec.logical_shape and tuple(spec.logical_shape) != full)):
            raise ValueError(f"{spec.name} shape does not match {full}")
        return dim, ranges

    def _head_partition(self, layer, local_width, output_size):
        leaf, = self.leaf_specs
        global_width = getattr(layer, "org_vocab_size", output_size)
        require(leaf.logical_shape == (self.d, global_width)
                and getattr(layer, "num_embeddings", global_width) == global_width,
                f"{self.prefix} invalid vocabulary shape or added vocabulary")
        shard = getattr(layer, "shard_indices", None)
        if shard is None:
            require(getattr(layer, "tp_size", 1) == 1, f"{self.prefix} missing original vocabulary shard bounds")
            start, end = 0, global_width
        else:
            start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
        require(type(start) is int and type(end) is int and 0 <= start <= end <= global_width
                and end - start <= local_width,
                f"{self.prefix} invalid vocabulary shard")
        if leaf.quant_format == QUANT_FORMAT_UTQ1:
            require(start % TILE == end % TILE == 0,
                    f"{self.prefix} invalid or unaligned UTQ1 vocabulary shard")
        elif leaf.quant_format in NATIVE_FORMATS:
            if leaf.plan.weight_scale_name == "weight_scale_inv" and (end - start) < global_width:
                require(start % PAD_TO == 0 and (end % PAD_TO == 0 or end == global_width),
                        f"{self.prefix} unaligned block FP8 vocabulary shard")
            if leaf.plan.is_rotated and leaf.rotation["sides"] in ("out_only", "in_out"):
                require(start % PAD_TO == 0 and end % PAD_TO == 0,
                        f"{self.prefix} unaligned rotated native vocabulary shard")
        self._virtual_out = local_width - (end - start)
        return end - start, (1, ((start, end),))

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        # A vocabulary layer stores its alignment unit here, even with no extra rows.
        padding = getattr(layer, "padding_size", 0)
        if self.is_lm_head and hasattr(layer, "num_embeddings_padded"):
            padding = layer.num_embeddings_padded - layer.num_embeddings
        if padding and not ((self._utq1 or self._has_native) and self.is_lm_head):
            raise ValueError(f"{self.prefix} unsupported padding_size={padding}")
        widths = tuple(output_partition_sizes)
        require(widths and all(type(n) is int and n > 0 for n in (input_size_per_partition, *widths)),
                f"{self.prefix} invalid partition width")
        require(params_dtype in _INPUT_DTYPES, f"{self.prefix} expected FP16 or BF16 params_dtype")
        count = len(widths)
        leaves = len(self.leaf_specs)
        size, rank = getattr(layer, "tp_size", 1), getattr(layer, "tp_rank", 0)
        tp_spans.require_tp(rank, size)
        replicas = getattr(layer, "num_kv_head_replicas", 1)
        modes = self.partition_modes
        # Direct callers can specify a uniform mode for a single fused leaf.
        shorthand = self.config is None and leaves == 1 and count > 1 and self.shard_groups is None
        if modes is None or (shorthand and modes == ("column",)):
            if isinstance(layer, QKVParallelLinear) and count == 3:
                modes = ("column", "kv", "kv")
            else:
                mode = "row" if isinstance(layer, RowParallelLinear) else (
                    "replicated" if isinstance(layer, ReplicatedLinear) else "column")
                modes = (mode,) * count
        elif shorthand and modes == ("replicated",):
            modes *= count
        require(len(modes) == count and 0 < leaves <= count, f"{self.prefix} component count mismatch")
        self.partition_modes, self.d = tuple(modes), input_size_per_partition
        full = tuple((self.d if mode == "row" else n) * tp_spans.partition_count(mode, size, replicas)
                     for n, mode in zip(widths, modes))
        groups = self.shard_groups
        if groups is not None or leaves < count or (self._utq1 or self._has_native) and count > 1:
            self._check_outputs(layer, widths, full, modes, size, replicas)
        if groups is not None or leaves < count:
            require("row" not in modes, f"{self.prefix} row partition cannot split fused outputs")
            if groups is not None:
                groups = tp_spans.validate_shard_groups(groups, leaves, count)
            else:
                groups = (tuple(range(count)),) if leaves == 1 else tp_spans.infer_shard_groups(full, self.leaf_specs)
        else:
            groups = tuple((i,) for i in range(count))
        self.shard_groups = groups
        self.ns = tuple(sum(widths[j] for j in g) for g in groups)
        self.in_pad, self.params_dtype = ops.pad_128(self.d), params_dtype
        self.slices, self.expected = [], {}
        for i, (s, n) in enumerate(zip(self.leaf_specs, self.ns)):
            if s.quant_format == "bf16":
                kinds = {"weight": "weight"}
            elif s.quant_format in NATIVE_FORMATS:
                kinds = native_leaf_kinds(s)
            else:
                kinds = ops.wire_kinds(s, allow_extended_half=True)
            if ops.is_extended_half_rate(s):
                ops.require_ext_rates_dims(self.in_pad, n)
            group = groups[i]
            if (self._utq1 or self._has_native) and self.is_lm_head:
                local, bounds = self._head_partition(layer, n, output_size)
                self.ns = (local,)
                self.slices.append(bounds)
            else:
                self.slices.append(self._partition(layer, s, n, tuple(full[j] for j in group),
                                                   tuple(modes[j] for j in group)))
            for kind, norm in kinds.items():
                self.expected[kind, i] = norm
        layer._pqx_loaded_shards = set()
        layer._pqx_ready = False
        for kind in dict.fromkeys(k for k, _ in self.expected):
            dtype = ops.WIRE_DTYPES[kind] if kind in ops.WIRE_DTYPES else native_placeholder_dtype(kind, params_dtype)
            param = nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": self._make_weight_loader(layer, kind)})
            layer.register_parameter(kind, param)
        if self.config is not None and any(s.has_bias for s in self.leaf_specs):
            self._wrap_bias_loader(layer)

    def _shard_index_map(self):
        by_id = {g if len(g) > 1 else g[0]: i for i, g in enumerate(self.shard_groups)}
        for alias, i in self.shard_id_map.items():
            if type(alias) is tuple or (type(alias) is int and len(self.ns) < len(self.partition_modes)
                                       and 0 <= alias < len(self.partition_modes)):
                continue
            if i < len(self.ns) and (len(self.shard_groups[i]) == 1 or alias is None and len(self.ns) == 1):
                by_id[alias] = i
        return by_id

    def _wrap_bias_loader(self, layer):
        by_id = self._shard_index_map()

        def wrap_fn(orig):
            if getattr(orig, "_pqx_bias_wrapped", False):
                return orig

            def wrapped(param, loaded_weight, *args, **kwargs):
                res = orig(param, loaded_weight, *args, **kwargs)
                bias_param = getattr(layer, "bias", None)
                if bias_param is not None and param is bias_param and self.config is not None:
                    raw = kwargs.get("loaded_shard_id")
                    if raw is None and args:
                        raw = args[0]
                    if raw is None:
                        raw = getattr(loaded_weight, "shard_id", None)
                    valid = raw is None or type(raw) in (int, str) or (
                        type(raw) is tuple and all(type(j) is int for j in raw)
                    )
                    idx = by_id.get(raw) if valid else None
                    if type(idx) is int and self.leaf_specs[idx].has_bias:
                        if ("bias", idx) not in layer._pqx_loaded_shards:
                            self.config._record_shard(self.leaf_specs[idx], "bias", f"{self.prefix}.bias", raw)
                            layer._pqx_loaded_shards.add(("bias", idx))
                return res

            wrapped._pqx_bias_wrapped = True
            return wrapped

        layer_wl = getattr(layer, "weight_loader", None)
        if callable(layer_wl):
            layer.weight_loader = wrap_fn(layer_wl)
        bias_param = getattr(layer, "bias", None)
        if bias_param is not None:
            bias_wl = getattr(bias_param, "weight_loader", None)
            if callable(bias_wl):
                set_weight_attrs(bias_param, {"weight_loader": wrap_fn(bias_wl)})

    def _make_weight_loader(self, layer, kind):
        by_id = self._shard_index_map()

        def weight_loader(param, loaded_weight, loaded_shard_id=None):
            raw = loaded_shard_id if loaded_shard_id is not None else getattr(loaded_weight, "shard_id", None)
            valid = raw is None or type(raw) in (int, str) or type(raw) is tuple and all(type(j) is int for j in raw)
            i = by_id.get(raw) if valid else None
            if type(i) is not int or (kind, i) not in self.expected:
                raise ValueError(f"{self.prefix} unexpected {kind} shard {raw}")
            norm = self.expected[kind, i]
            if (norm, i) in layer._pqx_loaded_shards:
                raise ValueError(f"{self.prefix} duplicate {kind} shard {raw}")
            spec = self.leaf_specs[i]
            if spec.quant_format == "bf16":
                t = load_stacked_bf16(param, loaded_weight, spec, *self.slices[i], self.params_dtype)
            elif spec.quant_format in NATIVE_FORMATS:
                t = load_native_shard(param, loaded_weight, spec, kind, *self.slices[i], discard=self.ns[i] == 0)
            else:
                t = ops.load_shard(param, loaded_weight, spec, kind, norm, *self.slices[i], discard=self.ns[i] == 0)
            if self.config:
                self.config._record_shard(self.leaf_specs[i], kind, f"{self.prefix}.{kind}", raw)
            if t is not None:
                layer.register_buffer(f"_pqx_{norm}_{i}", t, persistent=False)
            layer._pqx_loaded_shards.add((norm, i))
            if hasattr(layer, "loaded_shard_ids"):
                ids = raw if type(raw) is tuple else (raw,)
                if raw is None and len(self.ns) == 1:
                    ids = getattr(layer, "shard_ids", ids)
                layer.loaded_shard_ids.setdefault(norm, set()).update(ids)
        return weight_loader

    def _bind_mixed_slots(self, layer, device):
        self._utq_handle = None
        self._utq_slots = []
        self._utq_width = 0
        self._native_runners = []
        legacy_width = 0
        planes, names = [], []
        if self.is_lm_head:
            ops.require_a16_role(self.prefix, "output heads", self.leaf_specs)
        if self._utq1:
            ops.get_utq_ext(device)
        profile = (getattr(self.config, "_hardware_profile", None) if self.config else None) or detect_hardware_profile(device)
        native_registry = self.config.native if self.config else None
        for i, (s, n) in enumerate(zip(self.leaf_specs, self.ns)):
            if s.quant_format == QUANT_FORMAT_UTQ1:
                self._utq_slots.append(("utq1", self._utq_width, self._utq_width + n, None))
                self._utq_width += n
                if n:
                    planes.append((*[getattr(layer, f"_pqx_{p}_{i}") for p in ("trellis", "suh", "svh")], s.plan.k2, ops.utq1_activation_format(s)))
                    names.append(s.name)
            elif s.quant_format == "bf16":
                self._utq_slots.append(("bf16", 0, n, getattr(layer, f"_pqx_weight_{i}")))
            elif s.quant_format in NATIVE_FORMATS:
                if n == 0:
                    self._utq_slots.append(("zero", 0, 0, None))
                else:
                    runner = build_native_slice_runner(
                        s, layer, i, device, self.d, n, self.params_dtype,
                        profile=profile, native_registry=native_registry, prefix=f"{self.prefix}.slot_{i}",
                        activation_bits=DEFAULT_ACTIVATION_BITS if self.is_lm_head else None,
                    )
                    self._native_runners.append((s.quant_format, runner))
                    self._utq_slots.append(("native", 0, n, runner))
            else:
                self._utq_slots.append(("legacy", legacy_width, legacy_width + n, None))
                legacy_width += n
        if planes:
            _, rows = ops.utq1_capture_bounds()
            sidecar_sha256 = getattr(getattr(self.config, "checkpoint", None), "sidecar_sha256", "")
            tp_rank = getattr(layer, "tp_rank", 0)
            tp_size = getattr(layer, "tp_size", 1)
            self._utq_handle = ops.prepare_utq1_linear(
                *zip(*planes), self._utq_pool, names=names, rows=rows, head=self.is_lm_head,
                sidecar_sha256=sidecar_sha256, prefix=self.prefix,
                tp_rank=0 if tp_rank is None else tp_rank,
                tp_size=1 if tp_size is None else tp_size,
            )
            x = layer.utq1_trellis.new_zeros((min(rows, self._utq_handle.info["m_gemv"] + 1), self.d),
                                             dtype=self.params_dtype)
            with self._utq_pool.suppress_dispatch():
                for warm in (x[:1], x):
                    ops.pqx_utq1_linear_fwd(warm, self._utq_handle.plan_id, self._utq_width, False, None)
                if self.is_lm_head:
                    ids = x.new_zeros((1,), dtype=torch.int32)
                    ops.pqx_utq1_columns_fwd(x[:1], ids, self._utq_handle.plan_id, False, None)
                    ops.pqx_utq1_tiles_fwd(ids, self._utq_handle.plan_id, self.d)
        if self._utq1:
            layer._pqx_utq1_plans = (self._utq_handle,) if self._utq_handle else ()
            layer._pqx_utq1_workspace = self._utq_pool
        ops.register_custom_ops()

    def _layer_device(self, layer):
        for kind in ("utq1_trellis", "trellis", "weight_packed", "weight"):
            if hasattr(layer, kind):
                return getattr(layer, kind).device
        raise ValueError(f"{self.prefix} missing registered weight parameter")

    def process_weights_after_loading(self, layer):
        self._ready = layer._pqx_ready = False
        layer._pqx_routes = ()
        expected = {(norm, i) for (_, i), norm in self.expected.items()}
        missing = expected - layer._pqx_loaded_shards
        if missing:
            raise ValueError(f"{self.prefix} missing shards {missing}")
        if self.config:
            self.config.verify_complete_consumption()
        device = self._device = self._layer_device(layer)
        self._is_cuda = device.type == "cuda"
        if self._utq1 or self._has_native:
            if self._utq1:
                require(not getattr(layer, "_pqx_utq1_plans", ()), f"{self.prefix} UTQ1 requires a fresh layer binding")
            self._bind_mixed_slots(layer, device)
        self.plan, exts = [], []
        peak, start = None, 0
        bf16 = self.params_dtype == torch.bfloat16
        safe = bf16 and self.rescale_mode == "auto"
        self._legacy_dispatch = []
        routes = []
        native_iter = iter(self._native_runners) if (self._utq1 or self._has_native) else iter(())
        for i, (s, n) in enumerate(zip(self.leaf_specs, self.ns)):
            if s.quant_format == QUANT_FORMAT_UTQ1:
                if n:
                    routes.append(("utq1", "native"))
                continue
            if s.quant_format == "bf16":
                if n:
                    routes.append(("bf16", "plain"))
                continue
            if s.quant_format in NATIVE_FORMATS:
                if n:
                    fmt, runner = next(native_iter)
                    routes.append((fmt, runner.route_kind))
                continue
            b, u, v = (getattr(layer, f"_pqx_{plane}_{i}") for plane in ("trellis", "suh", "svh"))
            for plane, t in zip(("trellis", "suh", "svh"), (b, u, v)):
                if t is None or t.device != device:
                    raise ValueError(f"{self.prefix} {plane} must be on {device}")
            sides = s.rotation["sides"]
            path = "fused" if sides == "in_out" else "reconstruct"
            gain = 1.0
            if s.rotation["scale_dtype"] == "bf16":
                factors = factor_bf16_scales(u, v)
                if factors.is_zero:
                    path = "zero"
                elif factors.mode == "fp32_fallback":
                    path = factors.mode
                else:
                    gain = factors.alpha_u * factors.alpha_v
                    u, v = factors.suh_f16, factors.svh_f16
                    setattr(layer, f"_pqx_suh_{i}", u)
                    setattr(layer, f"_pqx_svh_{i}", v)
            ext_handle = None
            if path != "zero" and ops.is_extended_half_rate(s):
                wide = path == "fp32_fallback"
                ext_handle = ops.prepare_ext_rates(b, u, v, s.bits_per_weight, self.in_pad, n, sides=sides, wide=wide)
                if wide:
                    path = "ext_rates_wide"
                else:
                    path = "ext_rates" if sides in ("in_out", "in_only") else "ext_rates_reconstruct"
            elif path in ("fused", "reconstruct"):
                probe = b.new_empty((0, self.in_pad), dtype=torch.half)
                ops._operands(probe, b, u, v, n, s.bits_per_weight)
            if path in ("fused", "reconstruct", "ext_rates", "ext_rates_reconstruct"):
                values = u.float().abs()
                peak = values if peak is None else torch.maximum(peak, values)
            force_fp32 = safe or self.is_lm_head or gain != 1 or s.name.endswith((".down_proj", ".o_proj"))
            if path == "fused":
                ops.assert_a16_decode_env(name=self.prefix)
            ext = ops.get_ext() if path == "fused" else None
            contract_active = self._activation_precision_contract_active()
            fused_leaf_act_bits = max(int(getattr(sp, "activation_bits", 16)) for sp in self.leaf_specs)
            allow_int8_prefill = bool(getattr(ext, "HAS_INT8_PREFILL", False)) and (
                (not contract_active) or (fused_leaf_act_bits <= 8)
            )
            hint = resolve_compute_hint(s.compute_hint, bits_per_weight=s.bits_per_weight,
                                        layer_name=s.name, force_fp32_out=force_fp32,
                                        has_int8_prefill=allow_int8_prefill)
            if contract_active and hint.prefill == "int8":
                assert_activation_precision_monotonic(fused_leaf_act_bits, 8, name=self.prefix)
            exts.append(ext if ext_handle is None else ext_handle.ext)
            self.plan.append(_Projection(float(s.bits_per_weight), n, hint.out_dtype == "fp32",
                                         hint.prefill, path, sides, gain, ext_handle, b, u, v,
                                         path in ("fp32_fallback", "ext_rates_wide"), path in _RATES_PATHS,
                                         ext and ext.exl3_gemm, start, start + n, gain != 1))
            if path != "zero":
                codec = "mul1" if s.quant_format == QUANT_FORMAT_EXL3 else s.quant_format
                route = "native" if path == "fused" or path in _RATES_PATHS else "fallback"
                routes.append((codec, route))
                if self._utq1:
                    self._legacy_dispatch.append((codec, route))
            start += n
        top = None if peak is None else peak.amax().clamp(min=1.0)
        norm = None if peak is None else peak / top
        for name, t in (("abs", peak), ("max", top), ("norm", norm)):
            layer.register_buffer(f"_pqx_suh_{name}", t, persistent=False)
        self._suh_abs, self._suh_max, self._suh_norm = peak, top, norm
        self._total_out, self._need_pad = start, self.d != self.in_pad
        self._need_bf16_rescale = bf16 and peak is not None
        if self.plan:
            self._bind_fused_bf16(exts)
        self._is_cuda = device.type == "cuda"
        if self._is_cuda and self.plan:
            ops.register_custom_ops()
            self.warmup(layer, ops.CAPTURE_SIZES, self.config._warm_keys if self.config else set())
        layer._pqx_routes = tuple(routes)
        self._ready = layer._pqx_ready = True

    def _bind_fused_bf16(self, exts):
        """Bind the optional fused BF16 kernels once, from the one extension that serves the leaves, and the leaf
        lists of pqx_bf16_linear_fwd. apply() then reads attributes and never looks a kernel up per step."""
        found = {id(e): e for e in exts if e is not None}
        ext = next(iter(found.values())) if len(found) == 1 else None
        kernels = ops.fused_bf16_kernels(ext)
        rescale = self._need_bf16_rescale
        self._rescale_fn = kernels["bf16_rescale_to_fp16"] if rescale else None
        self._unscale_fn = kernels["fp32_unscale_to_bf16_into"] if rescale else None
        # Each leaf unscales its BF16 output, so it can add its columns of a BF16 bias there.
        self._bias_fusable = rescale and all(p.path != "zero" and not p.has_gain and not p.wide for p in self.plan)
        # The stacked epilogue reads mul1 leaves that rotate both sides: exl3_gemm and in_out ExtRatesPlan leaves.
        fns = ops.epilogue_fns(kernels) if self._bias_fusable and all(
            p.path in ("fused", "ext_rates") and p.sides == "in_out" for p in self.plan) else None
        plan = fns and ops.epilogue_plan(ext, self._device, self.in_pad, [p.b for p in self.plan],
                                         [p.v for p in self.plan], [p.width for p in self.plan])
        fused = all(p.path == "fused" for p in self.plan)
        # One registered op for 1 to 4 such leaves, and one launch for exl3_gemm decode.
        self._bf16_linear = (self._bias_fusable and len(self.plan) <= ops.MAX_MULTI_GEMV_LEAVES
                             and (fused or plan is not None))
        # trellises, suhs, svhs, widths, ks, fp32_flags and int8_prefills, in output order. The epilogue
        # computes the input Hadamard once for each suh with distinct FP16 bits.
        suhs = ops.canonical_suhs([p.u for p in self.plan]) if plan else [p.u for p in self.plan]
        for p, u in zip(self.plan, suhs):
            if p.ext_handle is not None and u is not p.u:
                ops.register_ext_rates_suh_alias(p.ext_handle, u)
        self._bf16_leaves = tuple(zip(*((p.b, u, p.v, p.width, p.k, p.fp32, p.prefill == "int8")
                                        for p, u in zip(self.plan, suhs)))) if self._bf16_linear else None
        self._plan_ids = None if fused or not self._bf16_linear else tuple(
            p.ext_handle.plan_id if p.rates else 0 for p in self.plan)
        self._multi_gemv_fn = kernels["pqx_multi_gemv_bf16"] if self._bf16_linear and fused else None
        self._epilogue = self._epilogue_auto = None
        self._epilogue_max_rows = 0
        ops.epilogue_mode()  # refuse an invalid VLLM_PQX_EPILOGUE at load
        if plan:
            # fns, the distinct suhs, the suh index and first column of each leaf, n_pads and k2s
            unique, index = ops.dedup_suhs(suhs)
            widths = self._bf16_leaves[3]
            self._epilogue = (fns, tuple(unique), tuple(index), tuple(itertools.accumulate(widths[:-1], initial=0)),
                              *plan[:2])
            self._epilogue_auto = plan[2]
            self._epilogue_max_rows = ops.epilogue_max_rows(widths)

    def warmup(self, layer, capture_sizes, seen_keys):
        epilogue_setting = ops.epilogue_mode()
        sizes = tuple(capture_sizes)
        has_positive = any(0 < m for m in sizes)
        for plan in self.plan:
            b, u, v = plan.b, plan.u, plan.v
            if plan.path == "ext_rates":
                if has_positive:
                    key = ("ext_rates", self.in_pad, v.numel(), b.device, _stream_id(b.device))
                    if key not in seen_keys:
                        x = torch.zeros((1, self.in_pad), dtype=torch.half, device=b.device)
                        ops.pqx_ext_rates_fwd(x, u, v, plan.width, plan.sides, plan.fp32, False,
                                              plan.ext_handle.plan_id)
                        seen_keys.add(key)
                continue
            # pqx_multi_gemv_bf16 runs exl3_gemm for each leaf, so its warmup below covers the leaves.
            if plan.path != "fused" or self._multi_gemv_fn is not None:
                continue
            for m in sizes:
                if not 0 < m <= ops.MAX_DECODE_ROWS:
                    continue
                bucket = m if m <= 4 else ops.m_bucket(m)
                key = (bucket, self.in_pad, v.numel(), plan.k, plan.fp32, b.device, _stream_id(b.device))
                if key not in seen_keys:
                    x = torch.zeros((bucket, self.in_pad), dtype=torch.half, device=b.device)
                    ops.pqx_gemm_fwd(x, b, u, v, plan.fp32, plan.width)
                    seen_keys.add(key)
        if self._multi_gemv_fn is not None:
            device = self._device
            b, u, v, widths, ks, fp32_flags, _ = self._bf16_leaves
            for m in dict.fromkeys(sizes):
                key = ("multi_gemv_bf16", m, self.in_pad, widths, tuple(t.numel() for t in v), ks, fp32_flags,
                       self.rescale_mode, device, _stream_id(device))
                if 0 < m <= ops.MAX_DECODE_ROWS and key not in seen_keys:
                    # The first call grows the stream's four scratch buffers to MAX_DECODE_ROWS rows.
                    self._multi_gemv(torch.zeros((m, self.in_pad), dtype=torch.bfloat16, device=device), None)
                    seen_keys.add(key)
        if self._epilogue is not None and ops.epilogue_enabled(self._epilogue_auto, mode=epilogue_setting):
            device = self._device
            _, suhs, _, _, n_pads, k2s = self._epilogue
            for m in dict.fromkeys(sizes):
                key = ("epilogue", m, self.in_pad, len(suhs), n_pads, k2s, self.rescale_mode, device,
                       _stream_id(device))
                if 0 < m <= self._epilogue_max_rows and key not in seen_keys:
                    # The first call grows the stream's epilogue scratch for every 1..EPILOGUE_MAX_ROWS rows.
                    self._epilogue_gemv(torch.zeros((m, self.in_pad), dtype=torch.bfloat16, device=device), None)
                    seen_keys.add(key)

    def _multi_gemv(self, x, bias):
        b, u, v, widths, _, fp32_flags, _ = self._bf16_leaves
        return ops.multi_gemv_bf16(self._multi_gemv_fn, x, b, u, v, widths, fp32_flags, self._suh_abs,
                                   self._suh_max, self.rescale_mode, bias)

    def _epilogue_gemv(self, x, bias):
        fns, suhs, index, cols, n_pads, k2s = self._epilogue
        b, _, v, widths, _, _, _ = self._bf16_leaves
        return ops.epilogue_gemv_bf16(fns, x, b, suhs, index, v, widths, cols, n_pads, k2s, self._suh_abs,
                                      self._suh_max, self.rescale_mode, bias)

    def apply(self, layer, x, bias=None):
        if not self._ready or not layer._pqx_ready:
            raise ValueError(f"{self.prefix} weights are not ready")
        if x.shape[-1] != self.d or x.dtype != self.params_dtype:
            raise ValueError(f"{self.prefix} expected {self.params_dtype} input width {self.d}")
        if x.device != self._device:
            raise ValueError(f"{self.prefix} expected input on {self._device}, got {x.device}")
        shape = x.shape
        x = x.reshape(-1, self.d)
        out = self._apply_utq(x, bias) if (self._utq1 or self._has_native) else self._apply_legacy(x, bias)
        return out.reshape(*shape[:-1], out.shape[-1])

    def _apply_utq(self, x, bias):
        compiling = torch.compiler.is_compiling()
        kernel = torch.ops.vllm if compiling else ops
        total_out = sum(self.ns)
        if total_out == 0:
            return x.new_zeros((x.shape[0], self._virtual_out))
        pure_utq = self._utq1 and self._utq_width == total_out
        fused_bias, tail_bias = None, bias
        if pure_utq and bias is not None:
            eff_bias = bias[:self._utq_width] if self._virtual_out else bias
            if (eff_bias.dtype == x.dtype and eff_bias.shape == (self._utq_width,)
                    and eff_bias.device == self._device
                    and (compiling or (not eff_bias.is_neg() and not eff_bias.is_conj()))):
                fused_bias, tail_bias = eff_bias, None
        grouped = (kernel.pqx_utq1_linear_fwd(x, self._utq_handle.plan_id, self._utq_width, False, fused_bias)
                   if self._utq_handle is not None else None)
        if pure_utq:
            out = grouped
        else:
            legacy = self._apply_legacy(x, None) if self.plan else None
            if not compiling and self._utq_pool is not None:
                for codec, route in self._legacy_dispatch:
                    self._utq_pool.record(codec, route)
            slots = []
            for codec, start, end, extra in self._utq_slots:
                if codec == "zero":
                    slots.append(x.new_zeros((x.shape[0], 0)))
                elif codec == "bf16":
                    slots.append(nn.functional.linear(x, extra))
                    if not compiling and self._utq_pool is not None:
                        self._utq_pool.record(codec, "plain")
                elif codec == "native":
                    slots.append(extra.apply(x, kernel))
                    if not compiling and self._utq_pool is not None:
                        self._utq_pool.record(extra.key.quant_format, extra.route_kind)
                else:
                    value = grouped if codec == "utq1" else legacy
                    slots.append(value[:, start:end])
            if len(slots) == 1:
                out = slots[0]
            elif compiling:
                out = torch.cat(slots, dim=-1)
            else:
                out = x.new_empty((x.shape[0], total_out))
                start = 0
                for width, slot in zip(self.ns, slots):
                    if width:
                        out[:, start:start + width].copy_(slot)
                    start += width
        if tail_bias is not None:
            out = out + (tail_bias[:total_out] if self._virtual_out else tail_bias)
        return nn.functional.pad(out, (0, self._virtual_out)) if self._virtual_out else out

    def _check_utq_head(self, layer, ids, ndim):
        require(self._utq1 and self.is_lm_head and self._ready and layer._pqx_ready,
                f"{self.prefix} selective decode requires a ready UTQ1 head")
        require(ids.device == self._device and ids.dtype == torch.int32 and ids.ndim in ndim,
                f"{self.prefix} invalid UTQ1 selection IDs")

    def decode_tiles(self, layer, tile_ids):
        self._check_utq_head(layer, tile_ids, (1,))
        if self._utq_handle is None:
            return tile_ids.new_zeros((tile_ids.shape[0], self.d, TILE), dtype=torch.half)
        kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
        return kernel.pqx_utq1_tiles_fwd(tile_ids, self._utq_handle.plan_id, self.d)

    def apply_selected(self, layer, x, local_ids, bias=None):
        self._check_utq_head(layer, local_ids, (1, 2))
        require(x.ndim == 2 and x.shape[-1] == self.d and x.dtype == self.params_dtype and x.device == self._device
                and (local_ids.ndim == 1 or local_ids.shape[0] == x.shape[0]), f"{self.prefix} invalid selection shape")
        if self._utq_handle is None:
            return x.new_full((x.shape[0], local_ids.shape[-1]), float("-inf"))
        if bias is not None and self._virtual_out:
            bias = bias[:self._utq_width]
        kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
        return kernel.pqx_utq1_columns_fwd(x, local_ids, self._utq_handle.plan_id, False, bias)

    def _apply_legacy(self, x, bias):
        if self._need_pad:
            x = nn.functional.pad(x, (0, self.in_pad - self.d))
        original = x if x.is_contiguous() else x.contiguous()
        m = original.shape[0]
        # Eager CUDA calls the kernels bound at load. load already checked the weight operands, so only the
        # activation and the bias need a check here, before a kernel reads their storage. torch.compile traces
        # the registered ops instead, which check them when they run; test is_compiling() first so tracing
        # never guards the dynamic batch size, and read no layout of a traced tensor.
        compiling = torch.compiler.is_compiling()
        epilogue_setting = None if compiling else ops.epilogue_mode()
        eager = self._is_cuda and not compiling
        fused = (self._is_cuda and self._bias_fusable and bias is not None and bias.dtype == torch.bfloat16
                 and bias.shape == (self._total_out,) and bias.device == self._device)
        fused_bias, tail = (bias, None) if fused else (None, bias)
        if eager:
            original, fused_bias = ops.plain(original, 16), ops.plain(fused_bias)
        if (eager and 0 < m <= self._epilogue_max_rows and self._epilogue is not None
                and ops.epilogue_enabled(self._epilogue_auto, mode=epilogue_setting)):
            out = self._epilogue_gemv(original, fused_bias)
        elif not (self._bf16_linear and self._is_cuda) or (eager and self._plan_ids is not None):
            # Eager ExtRatesPlan leaves keep their direct decode path.
            out = self._project_all(original, m, eager, compiling, fused_bias)
        elif eager and 0 < m <= ops.MAX_DECODE_ROWS and self._multi_gemv_fn is not None:
            out = self._multi_gemv(original, fused_bias)
        else:
            # One node in a traced graph, with no branch on the batch size.
            out = (torch.ops.vllm if compiling else ops).pqx_bf16_linear_fwd(
                original, *self._bf16_leaves, self._suh_abs, self._suh_max, self._suh_norm, self.rescale_mode,
                fused_bias, self._plan_ids)
        if tail is not None:
            out = out + tail
        return out

    def _project_all(self, original, m, eager, compiling, bias):
        """Return the projection of every leaf, with bias added by the unscale of each leaf when given."""
        scale = None
        if not self._need_bf16_rescale:
            x = original
        elif compiling and self._is_cuda:
            x, scale = torch.ops.vllm.pqx_bf16_rescale_fwd(original, self._suh_abs, self._suh_max, self._suh_norm,
                                                           self.rescale_mode)
            scale = scale if self.rescale_mode == "auto" else None
        elif eager:
            x, scale = ops.bf16_safe_rescale_fused(self._rescale_fn, original, self._suh_abs, self._suh_max,
                                                   self._suh_norm, self.rescale_mode)
        else:
            x, scale = ops.bf16_safe_rescale(original, self._suh_abs, self._suh_max, self.rescale_mode,
                                             suh_norm=self._suh_norm)
        direct = eager and 0 < m <= ops.MAX_DECODE_ROWS
        args = (x, original, scale, torch.ops.vllm if self._is_cuda else ops, direct, eager, compiling, bias)
        if len(self.plan) == 1:
            return self._project(self.plan[0], *args)
        if compiling:
            return torch.cat([self._project(p, *args) for p in self.plan], dim=-1)
        # Eager: each projection writes its columns of one output, with no concatenation copy.
        out = original.new_empty((m, self._total_out))
        for p in self.plan:
            self._project(p, *args, out)
        return out

    def _project(self, plan, x, original, scale, kernel, direct, eager, compiling, bias, out=None):
        """Return the projection in the input dtype, plus its columns of bias when given. With out, the stacked
        output, write the projection into its columns and return out."""
        n, dtype, start, end = plan.width, original.dtype, plan.out_start, plan.out_end
        if plan.path == "zero":
            return original.new_zeros((x.shape[0], n)) if out is None else out[:, start:end].zero_()
        activation = original if plan.wide else x
        fp32 = plan.fp32 or scale is not None
        if plan.rates:
            if direct and plan.path == "ext_rates":
                y = ops.ext_rates_forward(x, plan.ext_handle, plan.u, plan.v, n, sides=plan.sides, fp32=fp32)
            else:
                y = kernel.pqx_ext_rates_fwd(activation, plan.u, plan.v, n, plan.sides, fp32, plan.wide,
                                             plan.ext_handle.plan_id)
        elif plan.path != "fused":
            y = kernel.pqx_reconstruct_fwd(activation, plan.b, plan.u, plan.v, plan.sides)
        elif direct:
            ops.assert_a16_decode_env(name=self.prefix)
            y = ops.gemm_unchecked(plan.ext_gemm, x, plan.b, plan.u, plan.v, fp32, n)
        elif not compiling and x.shape[0] <= ops.MAX_DECODE_ROWS:
            ops.assert_a16_decode_env(name=self.prefix)
            y = kernel.pqx_gemm_fwd(x, plan.b, plan.u, plan.v, fp32, n)
        elif plan.prefill == "int8":
            if (not self._activation_precision_contract_active()
                    or self.effective_activation_bits(hw_min_supported_act_bits=8, is_decode=False) <= 8):
                y = kernel.pqx_int8_prefill(x, plan.b, plan.u, plan.v, plan.k, fp32, n)
            else:
                y = kernel.pqx_fp16_prefill(x, plan.b, plan.u, plan.v, plan.k, fp32, n)
        else:
            y = kernel.pqx_fp16_prefill(x, plan.b, plan.u, plan.v, plan.k, fp32, n)
        if self._need_bf16_rescale and not plan.wide and not plan.has_gain:
            # The unscale crops y to n columns. The kernel output y is private, so the unscale may write it.
            leaf_bias = None if bias is None else bias[start:end]
            if compiling and self._is_cuda:
                return torch.ops.vllm.pqx_bf16_unscale_fwd(y, scale, n, leaf_bias)
            if eager:
                if out is None:
                    out, start = y.new_empty((y.shape[0], n), dtype=dtype), 0
                return ops.bf16_unscale_fused(self._unscale_fn, ops.plain(y), scale, out, start, n, leaf_bias,
                                              inplace=True)
            if scale is not None:
                return ops.bf16_unscale(y[:, :n], scale, inplace=True,
                                        out=None if out is None else out[:, start:end])
        y = y[:, :n]
        if plan.has_gain:
            y = y.double() * plan.gain
            if scale is not None:
                first, second = ops.scale_factors(scale)
                limit = torch.finfo(dtype).max
                y = (y * first * second).clamp(-limit, limit)
        if out is not None:
            return out[:, start:end].copy_(y)
        return y if y.dtype == dtype else y.to(dtype)

    def _activation_precision_contract_active(self) -> bool:
        """True when per-leaf activation precision is active for this checkpoint or layer. The v2 token covers UTQ1 leaves only."""
        ckpt = getattr(getattr(self, "config", None), "checkpoint", None)
        if ckpt is not None and "per_leaf_activation_precision" in getattr(ckpt, "must_understand", ()):
            return True
        return any(
            getattr(sp, "activation_precision_explicit", hasattr(sp, "activation_bits"))
            for sp in self.leaf_specs
        )

    def effective_activation_bits(self, *, hw_min_supported_act_bits: int, is_decode: bool = False) -> int:
        """Resolve monotonic activation precision for this linear layer (fused siblings joined by max)."""
        leaf_bits = [int(getattr(s, "activation_bits", 16)) for s in self.leaf_specs]
        eff = resolve_fused_group_activation_bits(
            leaf_bits,
            hw_min_supported_act_bits=hw_min_supported_act_bits,
            is_decode=is_decode,
        )
        assert_activation_precision_monotonic(max(leaf_bits), eff, name=self.prefix)
        return eff
