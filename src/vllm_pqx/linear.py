"""Keep one packed matrix and pair of scales per checkpoint leaf."""

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearMethodBase, QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from . import mxl1, ops, tp_spans
from .delegate import load_stacked_bf16
from .native_dispatch import (
    build_native_slice_runner,
    check_native_partition,
    detect_hardware_profile,
    load_mx_shard,
    load_mxl1_shard,
    load_native_shard,
    native_leaf_kinds,
    native_placeholder_dtype,
)
from .stacked_linear import stack_planes
from .spec_ext import (
    DEFAULT_ACTIVATION_BITS,
    MXFP8,
    MXL1,
    NATIVE_FORMATS,
    PAD_TO,
    QUANT_FORMAT_URTQ1,
    TILE,
    assert_activation_precision_monotonic,
    require,
    resolve_fused_group_activation_bits,
)


_INPUT_DTYPES = (torch.bfloat16, torch.float16)


class PqxLinearMethod(LinearMethodBase):
    def __init__(self, leaf_specs, *, prefix="", is_lm_head=False, config=None,
                 partition_modes=None, shard_id_map=None, shard_groups=None):
        self.leaf_specs, self.prefix = leaf_specs, prefix
        self.is_lm_head, self.config = is_lm_head, config
        self._urtq1 = any(s.quant_format == QUANT_FORMAT_URTQ1 for s in leaf_specs)
        self._abi2 = ops.uses_abi2(leaf_specs)
        require(not (is_lm_head and self._abi2), f"{prefix} output heads cannot use quarter rates")
        self._has_native = any(s.quant_format in NATIVE_FORMATS for s in leaf_specs)
        self._mxl1 = any(s.quant_format == MXL1 for s in leaf_specs)
        counted = self._urtq1 or self._mxl1 or any(s.quant_format == MXFP8 for s in leaf_specs)
        self._urtq_pool = (config._urtq_pool if config else ops.Urtq1WorkspacePool()) if counted else None
        self._virtual_out = 0
        self.discard = False
        self.out_fp32 = False  # A model that adds or gathers this output in FP32 sets it before the plan is bound.
        self.partition_modes, self.shard_groups = partition_modes, shard_groups
        self.shard_id_map = {"q": 0, "k": 1, "v": 2, None: 0} | (shard_id_map or {})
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
        require(spec.quant_format in (QUANT_FORMAT_URTQ1, "bf16", MXFP8, MXL1) or spec.quant_format in NATIVE_FORMATS,
                f"{spec.name} unsupported linear quant_format {spec.quant_format!r}")
        require(spec.logical_shape == full, f"{spec.name} shape does not match {full}")
        if spec.quant_format == QUANT_FORMAT_URTQ1:
            return dim, tp_spans.urtq1_ranges(segments)
        if spec.quant_format in NATIVE_FORMATS:
            check_native_partition(spec, dim, segments, full_widths, total, self.prefix)
        if spec.quant_format == MXL1:
            unit = 16 if dim else 32
            require(self.params_dtype == torch.bfloat16 and all(a % unit == b % unit == 0 for a, b in segments),
                    f"{spec.name} MXL1 requires BF16 and whole blocks")
        if spec.quant_format == MXFP8:
            require(self.params_dtype == torch.bfloat16 and all(a % 32 == b % 32 == 0 for a, b in segments),
                    f"{spec.name} MXFP8 requires BF16 and whole 32x32 blocks")
        return dim, tuple((first, first + width) for first, width in tp_spans.coalesce_segments(segments))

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
        if leaf.quant_format == QUANT_FORMAT_URTQ1:
            require(start % TILE == end % TILE == 0,
                    f"{self.prefix} invalid or unaligned URTQ1 vocabulary shard")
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
        if padding and not self.is_lm_head:
            raise ValueError(f"{self.prefix} unsupported padding_size={padding}")
        widths = tuple(output_partition_sizes)
        require(widths and all(type(n) is int and n > 0 for n in (input_size_per_partition, *widths)),
                f"{self.prefix} invalid partition width")
        require(params_dtype in _INPUT_DTYPES, f"{self.prefix} expected FP16 or BF16 params_dtype")
        if getattr(self.config, "joins_moe_fp32", False):
            require(params_dtype == torch.bfloat16, f"{self.prefix} DSV4.1 requires BF16")
        if self._mxl1:
            require(not self.is_lm_head, "MXL1 cannot serve an output head")
            ops.require_mxl1(torch.get_default_device())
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
        if groups is not None or leaves < count or (self._urtq1 or self._mxl1 or self._has_native) and count > 1:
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
            elif s.quant_format == MXL1:
                kinds = mxl1.KINDS
            elif s.quant_format == MXFP8:
                kinds = {"weight": "weight", "scale": "scale"}
            elif s.quant_format in NATIVE_FORMATS:
                kinds = native_leaf_kinds(s)
            else:
                kinds = ops.wire_kinds(s)
            group = groups[i]
            if self.is_lm_head:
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
                            self.config._record_shard(self.leaf_specs[idx], "bias", f"{self.prefix}.bias", raw,
                                                      held=param[:self.ns[idx]])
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
            discard = self.discard or self.ns[i] == 0
            if spec.quant_format == "bf16":
                t = load_stacked_bf16(param, loaded_weight, spec, *self.slices[i], self.params_dtype, discard=discard)
            elif spec.quant_format == MXL1:
                t = load_mxl1_shard(param, loaded_weight, spec, kind, *self.slices[i], discard=discard)
            elif spec.quant_format == MXFP8:
                t = load_mx_shard(param, loaded_weight, spec, kind, *self.slices[i], discard=discard)
            elif spec.quant_format in NATIVE_FORMATS:
                t = load_native_shard(param, loaded_weight, spec, kind, *self.slices[i], discard=discard)
            else:
                t = ops.load_shard(param, loaded_weight, spec, kind, norm, *self.slices[i], discard=discard)
            if self.config:
                self.config._record_shard(spec, kind, f"{self.prefix}.{kind}", raw, held=t, discard=self.discard)
            if kind == "mxl1_plane" and t is not None:
                setattr(layer, f"_pqx_{norm}_{i}", t)
            elif t is not None:
                layer.register_buffer(f"_pqx_{norm}_{i}", t, persistent=False)
            layer._pqx_loaded_shards.add((norm, i))
            if hasattr(layer, "loaded_shard_ids"):
                ids = raw if type(raw) is tuple else (raw,)
                if raw is None and len(self.ns) == 1:
                    ids = getattr(layer, "shard_ids", ids)
                layer.loaded_shard_ids.setdefault(norm, set()).update(ids)
        return weight_loader

    def _bind_mixed_slots(self, layer, device):
        self._urtq_handle = None
        self._urtq_slots = []
        self._urtq_width = 0
        self._native_runners = []
        planes, names = [], []
        if self.is_lm_head:
            ops.require_a16_role(self.prefix, "output heads", self.leaf_specs)
        if self._urtq1:
            ops.get_urtq_ext(device)
        profile = (getattr(self.config, "_hardware_profile", None) if self.config else None) or detect_hardware_profile(device)
        native_registry = self.config.native if self.config else None
        for i, (s, n) in enumerate(zip(self.leaf_specs, self.ns)):
            if s.quant_format == QUANT_FORMAT_URTQ1:
                self._urtq_slots.append(("urtq1", self._urtq_width, self._urtq_width + n, None))
                self._urtq_width += n
                if n:
                    planes.append(stack_planes(layer, i, s, ops.urtq1_activation_format(s)))
                    names.append(s.name)
            elif s.quant_format == MXL1:
                tr = getattr(layer, f"_pqx_mxl1_trellis_{i}")
                plane = layer.__dict__.pop(f"_pqx_mxl1_plane_{i}")
                h = ops.Mxl1Handle(layer, s.name, [(tr, plane)])
                self._urtq_slots.append((MXL1, 0, n, h))
            elif s.quant_format in ("bf16", MXFP8):
                slot = (getattr(layer, f"_pqx_weight_{i}"), getattr(layer, f"_pqx_scale_{i}", None)) if n else None
                if n and s.quant_format == MXFP8:
                    ops.pqx_mx_linear_fwd(slot[0].new_zeros((1, self.d), dtype=self.params_dtype), *slot, self.out_fp32)
                self._urtq_slots.append((s.quant_format if n else "zero", 0, n, slot))
            elif s.quant_format in NATIVE_FORMATS:
                if n == 0:
                    self._urtq_slots.append(("zero", 0, 0, None))
                else:
                    runner = build_native_slice_runner(
                        s, layer, i, device, self.d, n, self.params_dtype,
                        profile=profile, native_registry=native_registry, prefix=f"{self.prefix}.slot_{i}",
                        activation_bits=DEFAULT_ACTIVATION_BITS if self.is_lm_head else None,
                    )
                    self._native_runners.append((s.quant_format, runner))
                    self._urtq_slots.append(("native", 0, n, runner))
            else:
                raise ValueError(f"{s.name} unsupported linear quant_format {s.quant_format!r}")
        require(not self.out_fp32 or not self._has_native, f"{self.prefix} delegated FP8 cannot return FP32")
        if planes:
            _, rows = ops.urtq1_capture_bounds()
            sidecar_sha256 = getattr(getattr(self.config, "checkpoint", None), "sidecar_sha256", "")
            tp_rank = getattr(layer, "tp_rank", 0)
            tp_size = getattr(layer, "tp_size", 1)
            trellises, su, sv, rates, act = zip(*planes)
            self._urtq_handle = ops.prepare_urtq1_linear(
                trellises, su, sv, act=act, pool=self._urtq_pool, **ops.plan_rates(self._abi2, rates),
                names=names, rows=rows, head=self.is_lm_head,
                sidecar_sha256=sidecar_sha256, prefix=self.prefix,
                tp_rank=0 if tp_rank is None else tp_rank,
                tp_size=1 if tp_size is None else tp_size,
            )
            x = layer.urtq1_trellis.new_zeros((min(rows, self._urtq_handle.info["m_gemv"] + 1), self.d),
                                             dtype=self.params_dtype)
            with self._urtq_pool.suppress_dispatch():
                for warm in (x[:1], x):
                    ops.pqx_urtq1_linear_fwd(warm, self._urtq_handle, self._urtq_width, self.out_fp32, None)
                if self.is_lm_head:
                    ids = x.new_zeros((1,), dtype=torch.int32)
                    ops.pqx_urtq1_columns_fwd(x[:1], ids, self._urtq_handle, self.out_fp32, None)
                    ops.pqx_urtq1_tiles_fwd(ids, self._urtq_handle, self.d)
        if self._urtq_pool is not None:
            layer._pqx_urtq1_plans = (self._urtq_handle,) if self._urtq_handle else ()
            layer._pqx_urtq1_workspace = self._urtq_pool
        ops.register_custom_ops()

    def _layer_device(self, layer):
        for kind in ("urtq1_trellis", "mxl1_trellis", "weight"):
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
        if self._urtq1 or self._mxl1:
            require(not getattr(layer, "_pqx_urtq1_plans", ()) and not getattr(layer, "_pqx_mxl1_plans", ()), f"{self.prefix} URTQ1 requires a fresh layer binding")
        self._bind_mixed_slots(layer, device)
        routes = []
        native_iter = iter(self._native_runners)
        for s, n in zip(self.leaf_specs, self.ns):
            if not n:
                continue
            if s.quant_format in (QUANT_FORMAT_URTQ1, MXFP8, MXL1):
                routes.append((s.quant_format, "native"))
            elif s.quant_format == "bf16":
                routes.append(("bf16", "plain"))
            elif s.quant_format in NATIVE_FORMATS:
                fmt, runner = next(native_iter)
                routes.append((fmt, runner.route_kind))
        layer._pqx_routes = tuple(routes)
        self._ready = layer._pqx_ready = True

    def apply(self, layer, x, bias=None):
        if not self._ready or not layer._pqx_ready:
            raise ValueError(f"{self.prefix} weights are not ready")
        if x.shape[-1] != self.d or x.dtype != self.params_dtype:
            raise ValueError(f"{self.prefix} expected {self.params_dtype} input width {self.d}")
        if x.device != self._device:
            raise ValueError(f"{self.prefix} expected input on {self._device}, got {x.device}")
        shape = x.shape
        x = x.reshape(-1, self.d)
        out = self._apply_urtq(x, bias)
        return out.reshape(*shape[:-1], out.shape[-1])

    def _apply_urtq(self, x, bias):
        compiling = torch.compiler.is_compiling()
        kernel = torch.ops.vllm if compiling else ops
        total_out, dtype = sum(self.ns), torch.float32 if self.out_fp32 else x.dtype
        if total_out == 0:
            return x.new_zeros((x.shape[0], self._virtual_out), dtype=dtype)
        pure_urtq = self._urtq1 and self._urtq_width == total_out
        fused_bias, tail_bias = None, bias
        if pure_urtq and bias is not None:
            eff_bias = bias[:self._urtq_width] if self._virtual_out else bias
            if (eff_bias.dtype == dtype and eff_bias.shape == (self._urtq_width,)
                    and eff_bias.device == self._device
                    and (compiling or (not eff_bias.is_neg() and not eff_bias.is_conj()))):
                fused_bias, tail_bias = eff_bias, None
        grouped = (kernel.pqx_urtq1_linear_fwd(x, ops.plan_ref(self._urtq_handle), self._urtq_width, self.out_fp32, fused_bias)
                   if self._urtq_handle is not None else None)
        if pure_urtq:
            out = grouped
        else:
            slots = []
            for codec, start, end, extra in self._urtq_slots:
                if codec == "zero":
                    slots.append(x.new_zeros((x.shape[0], 0)))
                elif codec == "bf16":
                    w = extra[0]
                    if self.out_fp32:
                        slots.append(torch.mm(x, w.t(), out_dtype=torch.float32) if x.is_cuda else torch.mm(x.float(), w.t().float()))
                    else:
                        slots.append(nn.functional.linear(x, w))
                    if not compiling and self._urtq_pool is not None:
                        self._urtq_pool.record(codec, "plain")
                elif codec in (MXFP8, MXL1):
                    slots.append(kernel.pqx_mxl1_linear_fwd(x, ops.plan_ref(extra), end, self.out_fp32) if codec == MXL1 else
                                 kernel.pqx_mx_linear_fwd(x, *extra, self.out_fp32))
                    if not compiling and x.numel():
                        self._urtq_pool.record(codec, "native")
                elif codec == "native":
                    slots.append(extra.apply(x, kernel))
                    if not compiling and self._urtq_pool is not None:
                        self._urtq_pool.record(extra.key.quant_format, extra.route_kind)
                else:
                    slots.append(grouped[:, start:end])
            if len(slots) == 1:
                out = slots[0]
            elif compiling:
                out = torch.cat(slots, dim=-1)
            else:
                out = x.new_empty((x.shape[0], total_out), dtype=dtype)
                start = 0
                for width, slot in zip(self.ns, slots):
                    if width:
                        out[:, start:start + width].copy_(slot)
                    start += width
        if tail_bias is not None:
            out = out + (tail_bias[:total_out] if self._virtual_out else tail_bias)
        return nn.functional.pad(out, (0, self._virtual_out)) if self._virtual_out else out

    def _check_urtq_head(self, layer, ids, ndim):
        require(self._urtq1 and self.is_lm_head and self._ready and layer._pqx_ready,
                f"{self.prefix} selective decode requires a ready URTQ1 head")
        require(ids.device == self._device and ids.dtype == torch.int32 and ids.ndim in ndim,
                f"{self.prefix} invalid URTQ1 selection IDs")

    def decode_tiles(self, layer, tile_ids):
        self._check_urtq_head(layer, tile_ids, (1,))
        if self._urtq_handle is None:
            return tile_ids.new_zeros((tile_ids.shape[0], self.d, TILE), dtype=torch.half)
        kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
        return kernel.pqx_urtq1_tiles_fwd(tile_ids, ops.plan_ref(self._urtq_handle), self.d)

    def apply_selected(self, layer, x, local_ids, bias=None):
        self._check_urtq_head(layer, local_ids, (1, 2))
        require(x.ndim == 2 and x.shape[-1] == self.d and x.dtype == self.params_dtype and x.device == self._device
                and (local_ids.ndim == 1 or local_ids.shape[0] == x.shape[0]), f"{self.prefix} invalid selection shape")
        if self._urtq_handle is None:
            return x.new_full((x.shape[0], local_ids.shape[-1]), float("-inf"), dtype=torch.float32 if self.out_fp32 else x.dtype)
        if bias is not None and self._virtual_out:
            bias = bias[:self._urtq_width]
        kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
        return kernel.pqx_urtq1_columns_fwd(x, local_ids, ops.plan_ref(self._urtq_handle), self.out_fp32, bias)

    def _activation_precision_contract_active(self) -> bool:
        """True when per-leaf activation precision is active for this checkpoint or layer."""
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
