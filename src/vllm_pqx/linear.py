"""Keep one packed matrix and pair of scales per checkpoint leaf."""

from typing import NamedTuple

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearMethodBase, QKVParallelLinear, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from . import ops, tp_spans
from ._runtime import env_with_fallback
from .hints import resolve_compute_hint
from .spec_ext import PAD_TO, factor_bf16_scales, require


class _Projection(NamedTuple):
    k: float
    width: int
    fp32: bool
    prefill: str
    path: str
    sides: str
    gain: float
    ext_handle: object | None = None


def _buffers(layer, i):
    return (getattr(layer, f"_pqx_trellis_{i}"), getattr(layer, f"_pqx_suh_{i}"),
            getattr(layer, f"_pqx_svh_{i}"))


def _stream_id(device):
    return torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else 0


class PqxLinearMethod(LinearMethodBase):
    def __init__(self, leaf_specs, *, prefix="", is_lm_head=False, config=None,
                 partition_modes=None, shard_id_map=None, shard_groups=None):
        self.leaf_specs, self.prefix = leaf_specs, prefix
        self.is_lm_head, self.config = is_lm_head, config
        self.partition_modes, self.shard_groups = partition_modes, shard_groups
        self.shard_id_map = {"q": 0, "k": 1, "v": 2, None: 0} | (shard_id_map or {})
        self.rescale_mode = env_with_fallback("PQX_BF16_INPUT_RESCALE", "EXL3_BF16_INPUT_RESCALE", "auto")
        if self.rescale_mode not in ops.RESCALE_MODES:
            raise ValueError(f"unknown BF16 rescale mode {self.rescale_mode}")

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

        def unaligned(first, width):
            raise ValueError(f"{self.prefix} needs block_size={PAD_TO} alignment dim={dim} first={first} "
                             f"last={first + width} tp_size={size}. Use shard offsets and widths divisible "
                             f"by {PAD_TO} or replicate the layer or KV segment")

        # Test every split boundary before merging adjacent ranges, even on ranks that hide it.
        base = 0
        for (first, width), full in zip(segments, full_widths):
            if full > width and (base % PAD_TO or width % PAD_TO):
                unaligned(first, width)
            base += full
        ranges = tuple((first, ops.pad_128(first + width)) for first, width in tp_spans.coalesce_segments(segments))
        full = (self.d, total) if dim else (total, n)
        if ((spec.in_pad, spec.out_pad) != tuple(map(ops.pad_128, full))
                or (spec.logical_shape and tuple(spec.logical_shape) != full)):
            raise ValueError(f"{spec.name} shape does not match {full}")
        return dim, ranges

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        # A vocabulary layer stores its alignment unit here, even with no extra rows.
        padding = getattr(layer, "padding_size", 0)
        if self.is_lm_head and hasattr(layer, "num_embeddings_padded"):
            padding = layer.num_embeddings_padded - layer.num_embeddings
        if padding:
            raise ValueError(f"{self.prefix} unsupported padding_size={padding}")
        widths = tuple(output_partition_sizes)
        require(widths and all(type(n) is int and n > 0 for n in (input_size_per_partition, *widths)),
                f"{self.prefix} invalid partition width")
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
        if groups is not None or leaves < count:
            require("row" not in modes, f"{self.prefix} row partition cannot split fused outputs")
            self._check_outputs(layer, widths, full, modes, size, replicas)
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
            kinds = ops.wire_kinds(s, allow_extended_half=True)
            if ops.is_extended_half_rate(s):
                ops.require_ext_rates_dims(self.in_pad, n)
            group = groups[i]
            self.slices.append(self._partition(layer, s, n, tuple(full[j] for j in group),
                                               tuple(modes[j] for j in group)))
            for kind, norm in kinds.items():
                self.expected[kind, i] = norm
        layer._pqx_loaded_shards = set()
        layer._pqx_ready = False
        for kind in dict.fromkeys(k for k, _ in self.expected):
            param = nn.Parameter(torch.empty(0, dtype=ops.WIRE_DTYPES[kind]), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": self._make_weight_loader(layer, kind)})
            layer.register_parameter(kind, param)

    def _make_weight_loader(self, layer, kind):
        by_id = {g if len(g) > 1 else g[0]: i for i, g in enumerate(self.shard_groups)}
        for alias, i in self.shard_id_map.items():
            if type(alias) is tuple or (type(alias) is int and len(self.ns) < len(self.partition_modes)
                                       and 0 <= alias < len(self.partition_modes)):
                continue
            if i < len(self.ns) and (len(self.shard_groups[i]) == 1 or alias is None and len(self.ns) == 1):
                by_id[alias] = i

        def weight_loader(param, loaded_weight, loaded_shard_id=None):
            raw = loaded_shard_id if loaded_shard_id is not None else getattr(loaded_weight, "shard_id", None)
            valid = raw is None or type(raw) in (int, str) or type(raw) is tuple and all(type(j) is int for j in raw)
            i = by_id.get(raw) if valid else None
            if type(i) is not int or (kind, i) not in self.expected:
                raise ValueError(f"{self.prefix} unexpected {kind} shard {raw}")
            norm = self.expected[kind, i]
            if (norm, i) in layer._pqx_loaded_shards:
                raise ValueError(f"{self.prefix} duplicate {kind} shard {raw}")
            t = ops.load_shard(param, loaded_weight, self.leaf_specs[i], kind, norm, *self.slices[i])
            if self.config:
                self.config._record_shard(self.leaf_specs[i], kind, f"{self.prefix}.{kind}", raw)
            layer.register_buffer(f"_pqx_{norm}_{i}", t, persistent=False)
            layer._pqx_loaded_shards.add((norm, i))
            if hasattr(layer, "loaded_shard_ids"):
                ids = raw if type(raw) is tuple else (raw,)
                if raw is None and len(self.ns) == 1:
                    ids = getattr(layer, "shard_ids", ids)
                layer.loaded_shard_ids.setdefault(norm, set()).update(ids)
        return weight_loader

    def process_weights_after_loading(self, layer):
        expected = {(norm, i) for (_, i), norm in self.expected.items()}
        missing = expected - layer._pqx_loaded_shards
        if missing:
            raise ValueError(f"{self.prefix} missing shards {missing}")
        if self.config:
            self.config.verify_complete_consumption()
        self.plan = []
        peak = None
        safe = self.params_dtype == torch.bfloat16 and self.rescale_mode == "auto"
        for i, (s, n) in enumerate(zip(self.leaf_specs, self.ns)):
            b, u, v = _buffers(layer, i)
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
            hint = resolve_compute_hint(s.compute_hint, bits_per_weight=s.bits_per_weight,
                                        layer_name=s.name, force_fp32_out=force_fp32,
                                        has_int8_prefill=path == "fused" and
                                        getattr(ops.get_ext(), "HAS_INT8_PREFILL", False))
            self.plan.append(_Projection(float(s.bits_per_weight), n, hint.out_dtype == "fp32",
                                         hint.prefill, path, sides, gain, ext_handle))
        layer.register_buffer("_pqx_suh_abs", peak, persistent=False)
        layer.register_buffer("_pqx_suh_max", None if peak is None else peak.amax().clamp(min=1.0), persistent=False)
        if layer.trellis.is_cuda:
            ops.register_custom_ops()
            self.warmup(layer, ops.CAPTURE_SIZES, self.config._warm_keys if self.config else set())
        layer._pqx_ready = True

    def warmup(self, layer, capture_sizes, seen_keys):
        sizes = tuple(capture_sizes)
        has_positive = any(0 < m for m in sizes)
        for i, plan in enumerate(self.plan):
            if plan.path == "ext_rates":
                if has_positive:
                    b, u, v = _buffers(layer, i)
                    key = ("ext_rates", self.in_pad, v.numel(), b.device, _stream_id(b.device))
                    if key not in seen_keys:
                        x = torch.zeros((1, self.in_pad), dtype=torch.half, device=b.device)
                        ops.pqx_ext_rates_fwd(x, u, v, plan.width, plan.sides, plan.fp32, False,
                                              plan.ext_handle.plan_id)
                        seen_keys.add(key)
                continue
            if plan.path != "fused":
                continue
            b, u, v = _buffers(layer, i)
            for m in sizes:
                if not 0 < m <= ops.MAX_DECODE_ROWS:
                    continue
                bucket = m if m <= 4 else ops.m_bucket(m)
                key = (bucket, self.in_pad, v.numel(), plan.k, plan.fp32, b.device)
                if key not in seen_keys:
                    x = torch.zeros((bucket, self.in_pad), dtype=torch.half, device=b.device)
                    ops.pqx_gemm_fwd(x, b, u, v, plan.fp32, plan.width)
                    seen_keys.add(key)

    def apply(self, layer, x, bias=None):
        if not getattr(layer, "_pqx_ready", False):
            raise ValueError(f"{self.prefix} weights are not ready")
        if x.shape[-1] != self.d or x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(f"{self.prefix} expected FP16 or BF16 input width {self.d}")
        shape = x.shape
        x = x.reshape(-1, self.d)
        if self.d != self.in_pad:
            x = nn.functional.pad(x, (0, self.in_pad - self.d))
        original = x.contiguous()
        dtype, scale = original.dtype, None
        if dtype == torch.bfloat16 and layer._pqx_suh_abs is not None:
            x, scale = ops.bf16_safe_rescale(original, layer._pqx_suh_abs, layer._pqx_suh_max, self.rescale_mode)
        else:
            x = original
        kernel = torch.ops.vllm if x.is_cuda else ops
        outputs = []
        for i, plan in enumerate(self.plan):
            n = plan.width
            if plan.path == "zero":
                outputs.append(original.new_zeros((x.shape[0], n)))
                continue
            wide = plan.path in ("fp32_fallback", "ext_rates_wide")
            activation = original if wide else x
            b, u, v = _buffers(layer, i)
            args = (activation, b, u, v)
            fp32 = plan.fp32 or scale is not None
            if plan.path in ("ext_rates", "ext_rates_reconstruct", "ext_rates_wide"):
                y = kernel.pqx_ext_rates_fwd(activation, u, v, n, plan.sides, fp32, wide, plan.ext_handle.plan_id)
            elif plan.path != "fused":
                y = kernel.pqx_reconstruct_fwd(*args, plan.sides)[:, :n]
            elif not torch.compiler.is_compiling() and x.shape[0] <= ops.MAX_DECODE_ROWS:
                y = kernel.pqx_gemm_fwd(*args, fp32, n)
            elif plan.prefill == "int8":
                y = kernel.pqx_int8_prefill(*args, plan.k, fp32, n)
            else:
                y = kernel.pqx_fp16_prefill(*args, plan.k, fp32, n)
            if plan.gain != 1:
                y = y.double() * plan.gain
                if scale is not None:
                    y = y * scale[0] * scale[1]
                    limit = torch.finfo(dtype).max
                    y = y.clamp(-limit, limit)
            elif scale is not None and not wide:
                y = ops.bf16_unscale(y, scale)
            outputs.append(y.to(dtype))
        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
        if bias is not None:
            out = out + bias
        return out.reshape(*shape[:-1], out.shape[-1])
