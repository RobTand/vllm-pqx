"""Keep a separate packed matrix and pair of scales for each projection."""

from typing import NamedTuple

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearMethodBase, ReplicatedLinear, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from . import ops
from ._runtime import env_with_fallback
from .hints import resolve_compute_hint
from .spec_ext import PAD_TO, factor_bf16_scales


class _Projection(NamedTuple):
    k: float
    width: int
    fp32: bool
    prefill: str
    path: str
    sides: str
    gain: float


def _buffers(layer, i):
    return (getattr(layer, f"_pqx_trellis_{i}"), getattr(layer, f"_pqx_suh_{i}"),
            getattr(layer, f"_pqx_svh_{i}"))


class PqxLinearMethod(LinearMethodBase):
    def __init__(self, leaf_specs, *, prefix="", is_lm_head=False, config=None,
                 partition_modes=None, shard_id_map=None):
        self.leaf_specs, self.prefix = leaf_specs, prefix
        self.is_lm_head, self.config = is_lm_head, config
        self.partition_modes = partition_modes
        self.shard_id_map = {"q": 0, "k": 1, "v": 2, None: 0} | (shard_id_map or {})
        self.rescale_mode = env_with_fallback("PQX_BF16_INPUT_RESCALE", "EXL3_BF16_INPUT_RESCALE", "auto")
        if self.rescale_mode not in ops.RESCALE_MODES:
            raise ValueError(f"unknown BF16 rescale mode {self.rescale_mode}")

    def tie_weights(self, layer, embed_tokens):
        if self.config and self.config._tied:
            raise ValueError("cannot tie quantized lm_head to embed_tokens")
        return layer

    def _partition(self, layer, i, spec, d, n):
        size, rank = getattr(layer, "tp_size", 1), getattr(layer, "tp_rank", 0)
        mode = self.partition_modes[i]
        partitions = size
        if mode == "kv":
            replicas = getattr(layer, "num_kv_head_replicas", 1)
            if replicas <= 0 or size % replicas:
                raise ValueError(f"{self.prefix} invalid KV replicas")
            rank, partitions = rank // replicas, size // replicas
        elif mode == "replicated":
            rank, partitions = 0, 1
        dim, width = (0, d) if mode == "row" else (1, n)
        first = rank * width
        last = first + width
        if size > 1 and mode != "replicated" and (first % PAD_TO or width % PAD_TO):
            raise ValueError(f"{self.prefix} needs 128 alignment dim={dim} first={first} last={last} tp_size={size}")
        full = (d * partitions, n) if mode == "row" else (d, n * partitions)
        if ((spec.in_pad, spec.out_pad) != tuple(map(ops.pad_128, full))
                or (spec.logical_shape and tuple(spec.logical_shape) != full)):
            raise ValueError(f"{spec.name} shape does not match {full}")
        return dim, first, ops.pad_128(last)

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        # A vocabulary layer stores its alignment unit here, even with no extra rows.
        padding = getattr(layer, "padding_size", 0)
        if self.is_lm_head and hasattr(layer, "num_embeddings_padded"):
            padding = layer.num_embeddings_padded - layer.num_embeddings
        if padding:
            raise ValueError(f"{self.prefix} unsupported padding_size={padding}")
        if self.partition_modes is None:
            mode = "row" if isinstance(layer, RowParallelLinear) else (
                "replicated" if isinstance(layer, ReplicatedLinear) else "column")
            self.partition_modes = (mode,) * len(self.leaf_specs)
        if len(self.leaf_specs) == 1 and len(output_partition_sizes) > 1:
            if getattr(layer, "tp_size", 1) > 1 and self.partition_modes != ("replicated",):
                raise NotImplementedError(f"{self.prefix} single-leaf multi-output linear requires tp_size=1")
            output_partition_sizes = (sum(output_partition_sizes),)
        if not len(self.partition_modes) == len(self.leaf_specs) == len(output_partition_sizes):
            raise ValueError(f"{self.prefix} component count mismatch")
        self.d, self.ns = input_size_per_partition, tuple(output_partition_sizes)
        self.in_pad, self.params_dtype = ops.pad_128(self.d), params_dtype
        self.slices, self.expected = [], {}
        for i, (s, n) in enumerate(zip(self.leaf_specs, self.ns)):
            kinds = ops.wire_kinds(s)
            self.slices.append(self._partition(layer, i, s, self.d, n))
            for kind, norm in kinds.items():
                self.expected[kind, i] = norm
        layer._pqx_loaded_shards = set()
        layer._pqx_ready = False
        for kind in dict.fromkeys(k for k, _ in self.expected):
            param = nn.Parameter(torch.empty(0, dtype=ops.WIRE_DTYPES[kind]), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": self._make_weight_loader(layer, kind)})
            layer.register_parameter(kind, param)

    def _make_weight_loader(self, layer, kind):
        def weight_loader(param, loaded_weight, loaded_shard_id=None):
            raw = loaded_shard_id if loaded_shard_id is not None else getattr(loaded_weight, "shard_id", None)
            i = self.shard_id_map.get(raw, raw)
            if type(i) is not int or (kind, i) not in self.expected:
                raise ValueError(f"{self.prefix} unexpected {kind} shard {raw}")
            norm = self.expected[kind, i]
            if (norm, i) in layer._pqx_loaded_shards:
                raise ValueError(f"{self.prefix} duplicate {kind} shard {raw}")
            t = ops.load_shard(param, loaded_weight, self.leaf_specs[i], kind, norm, *self.slices[i])
            layer.register_buffer(f"_pqx_{norm}_{i}", t, persistent=False)
            layer._pqx_loaded_shards.add((norm, i))
            if hasattr(layer, "loaded_shard_ids"):
                ids = getattr(layer, "shard_ids", (raw,)) if raw is None and len(self.ns) == 1 else (raw,)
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
            if path in ("fused", "reconstruct"):
                probe = b.new_empty((0, self.in_pad), dtype=torch.half)
                ops._operands(probe, b, u, v, n, s.bits_per_weight)
                values = u.float().abs()
                peak = values if peak is None else torch.maximum(peak, values)
            force_fp32 = safe or self.is_lm_head or gain != 1 or s.name.endswith((".down_proj", ".o_proj"))
            hint = resolve_compute_hint(s.compute_hint, bits_per_weight=s.bits_per_weight,
                                        layer_name=s.name, force_fp32_out=force_fp32,
                                        has_int8_prefill=path == "fused" and
                                        getattr(ops.get_ext(), "HAS_INT8_PREFILL", False))
            self.plan.append(_Projection(float(s.bits_per_weight), n, hint.out_dtype == "fp32",
                                         hint.prefill, path, sides, gain))
        layer.register_buffer("_pqx_suh_abs", peak, persistent=False)
        layer.register_buffer("_pqx_suh_max", None if peak is None else peak.amax().clamp(min=1.0), persistent=False)
        if layer.trellis.is_cuda:
            ops.register_custom_ops()
            self.warmup(layer, ops.CAPTURE_SIZES, self.config._warm_keys if self.config else set())
        layer._pqx_ready = True

    def warmup(self, layer, capture_sizes, seen_keys):
        for i, plan in enumerate(self.plan):
            if plan.path != "fused":
                continue
            b, u, v = _buffers(layer, i)
            for m in capture_sizes:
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
            wide = plan.path == "fp32_fallback"
            args = (original if wide else x, *_buffers(layer, i))
            fp32 = plan.fp32 or scale is not None
            if plan.path != "fused":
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
