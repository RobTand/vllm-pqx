"""Select stock vLLM linear methods and apply signed activation transforms."""

from dataclasses import dataclass
from functools import cache
import math

from .spec_ext import (DEFAULT_ACTIVATION_BITS, DEFAULT_DECODE_M_THRESHOLD, DEFAULT_NATIVE_ROTATION, PAD_TO,
                       assert_activation_precision_monotonic, native_rotation_tokens, require,
                       validate_native_layout, validate_native_leaf)


@dataclass(frozen=True)
class DelegateKey:
    quant_format: str
    scale_strategy: str
    group_size: int | None = None
    block_structure: tuple | None = None
    weight_scale_name: str = "weight_scale"

    def __post_init__(self):
        if isinstance(self.block_structure, list):
            object.__setattr__(self, "block_structure", tuple(self.block_structure))
        if self.weight_scale_name.startswith("."):
            object.__setattr__(self, "weight_scale_name", self.weight_scale_name[1:])


def _config_args(key):
    if key.weight_scale_name == "weight_scale_inv":
        return "Fp8Config", dict(is_checkpoint_fp8_serialized=True,
                                 weight_block_size=list(key.block_structure))
    weights = dict(type="float", num_bits=8, dynamic=False, symmetric=True, strategy=key.scale_strategy)
    group = dict(targets=["Linear", "ParallelLMHead"], weights=weights, input_activations=None)
    return "CompressedTensorsConfig", dict(format="float-quantized", config_groups={"native": group})


def _stock_config(kind, args):
    if kind == "Fp8Config":
        from vllm.model_executor.layers.quantization.fp8 import Fp8Config
        return Fp8Config(**args)
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    return CompressedTensorsConfig.from_config(args)


def load_stacked_bf16(param, weight, leaf, dim, ranges, params_dtype):
    """Load a plain BF16 slot in its normal linear weight orientation."""
    import torch

    require(weight.dtype == torch.bfloat16 and weight.shape == (leaf.out_pad, leaf.in_pad)
            and not weight.is_neg() and not weight.is_conj() and dim == 1, f"{leaf.name} invalid BF16 slot storage")
    if len(ranges) == 1:
        start, end = ranges[0]
        weight = weight[start:end]
    else:
        weight = torch.cat([weight[start:end] for start, end in ranges], dim=0)
    return weight.to(device=param.device, dtype=params_dtype, copy=True, memory_format=torch.contiguous_format)


def native_executed_activation_bits(key):
    """The activation bits that stock vLLM executes for a native DelegateKey: block FP8 runs W8A8, channel FP8 runs W8A16."""
    return 8 if key.weight_scale_name == "weight_scale_inv" else DEFAULT_ACTIVATION_BITS


def declared_activation_bits(leaf, tokens):
    """The activation bits of a leaf under a per-leaf activation contract, or None when it has no contract."""
    if leaf.activation_precision_explicit or bool(set(tokens) & {"per_leaf_activation_precision", "per_leaf_activation_precision_v2"}):
        return leaf.activation_bits
    return None


class NativeDelegationRegistry:
    def __init__(self, must_understand, *, config_factory=None, decode_method_factory=None,
                 decode_m_threshold=DEFAULT_DECODE_M_THRESHOLD):
        require(not isinstance(must_understand, str), "expected must_understand tokens")
        require(type(decode_m_threshold) is int and decode_m_threshold > 0,
                f"decode_m_threshold must be a positive int, got {decode_m_threshold!r}")
        self.tokens = frozenset(must_understand)
        self._factory = config_factory or _stock_config
        self._decode_method_factory = decode_method_factory
        self._decode_m_threshold = decode_m_threshold
        self._configs = {}
        self._mappers = []

    def get_config(self, key):
        require("native_fp8_fp4" in self.tokens, "undeclared native_fp8_fp4")
        validate_native_layout(key.quant_format, key.scale_strategy, key.group_size,
                               key.block_structure, key.weight_scale_name)
        if key not in self._configs:
            config = self._factory(*_config_args(key))
            for mapper in self._mappers:
                config.apply_vllm_mapper(mapper)
            self._configs[key] = config
        return self._configs[key]

    def apply_vllm_mapper(self, mapper):
        self._mappers.append(mapper)
        for config in self._configs.values():
            config.apply_vllm_mapper(mapper)

    def get_quant_method(self, key, layer, prefix, *, rotation=None, leaf_activation_bits=None,
                         decode_method=None, decode_m_threshold=None):
        contract_active = (
            leaf_activation_bits is not None
            or bool(self.tokens & {"per_leaf_activation_precision", "per_leaf_activation_precision_v2"})
            or decode_method is not None
            or self._decode_method_factory is not None
        )
        executed_bits = native_executed_activation_bits(key)
        if contract_active:
            resolved_leaf_bits = (
                DEFAULT_ACTIVATION_BITS if leaf_activation_bits is None else leaf_activation_bits
            )
            assert_activation_precision_monotonic(resolved_leaf_bits, executed_bits, name=prefix)
        config = self.get_config(key)
        inner = config.get_quant_method(layer, prefix)
        if inner is None or type(inner).__name__.startswith("Unquantized"):
            raise NotImplementedError(f"{prefix} no native method for {key.quant_format}")
        if contract_active and executed_bits < DEFAULT_ACTIVATION_BITS:
            resolved_decode = decode_method
            if resolved_decode is None and self._decode_method_factory is not None:
                resolved_decode = self._decode_method_factory(key, layer, prefix)
            threshold = self._decode_m_threshold if decode_m_threshold is None else decode_m_threshold
            decode_cls = (
                _vllm_decode_a16_guarded_type()
                if self._factory is _stock_config
                else _DecodeA16GuardedNativeMethod
            )
            inner = decode_cls(
                inner,
                decode_method=resolved_decode,
                decode_m_threshold=threshold,
                prefix=prefix,
                executed_act_bits=executed_bits,
            )
        if rotation is None or rotation == DEFAULT_NATIVE_ROTATION:
            return inner
        wrapper = _vllm_rotation_type() if self._factory is _stock_config else RotatedNativeLinearMethod
        return wrapper(inner, rotation, must_understand=self.tokens)


@cache
def _vllm_decode_a16_guarded_type():
    from vllm.model_executor.layers.linear import LinearMethodBase, register_weight_loader_v2_supported_method

    @register_weight_loader_v2_supported_method
    class DecodeA16GuardedNativeLinear(_DecodeA16GuardedNativeMethod, LinearMethodBase):
        pass

    return DecodeA16GuardedNativeLinear


class _DecodeA16GuardedNativeMethod:
    """Enforce the A16 decode invariant (M <= decode_m_threshold) on W8A8 native delegates.

    - Prefill rows (M > decode_m_threshold) dispatch to ``inner`` (native W8A8 delegate).
    - Decode rows (0 < M <= decode_m_threshold) route to an A16-activation ``decode_method`` when
      supplied, or fail closed with ``RuntimeError`` so decode never silently drops below A16.
    """

    def __init__(
        self,
        inner,
        *,
        decode_method=None,
        decode_m_threshold=DEFAULT_DECODE_M_THRESHOLD,
        prefix="",
        executed_act_bits=DEFAULT_ACTIVATION_BITS,
    ):
        require(
            type(decode_m_threshold) is int and decode_m_threshold > 0,
            f"{prefix} decode_m_threshold must be a positive int, got {decode_m_threshold!r}",
        )
        self.inner = inner
        self.decode_method = decode_method
        self.decode_m_threshold = decode_m_threshold
        self.prefix = prefix
        self.executed_act_bits = executed_act_bits

    def create_weights(self, layer, *args, **kwargs):
        res = self.inner.create_weights(layer, *args, **kwargs)
        # Opt out of vLLM fused pre-quantization so decode rows receive unquantized A16 activations.
        layer.requires_unquantized_input = True
        return res

    def process_weights_after_loading(self, layer):
        res = self.inner.process_weights_after_loading(layer)
        if self.decode_method is not None and hasattr(self.decode_method, "process_weights_after_loading"):
            self.decode_method.process_weights_after_loading(layer)
        return res

    def apply(self, layer, x, bias=None):
        import torch

        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"{self.prefix} _DecodeA16GuardedNativeMethod requires an unquantized Tensor input, "
                f"got {type(x).__name__}"
            )
        m = math.prod(x.shape[:-1]) if x.ndim >= 1 else 0
        if 0 < m <= self.decode_m_threshold:
            if self.decode_method is None:
                prefix = f"{self.prefix}: " if self.prefix else ""
                raise RuntimeError(
                    f"{prefix}decode A16 activation invariant violation: refused to run "
                    f"A{self.executed_act_bits} native delegate on decode rows "
                    f"(M={m} <= decode_m_threshold={self.decode_m_threshold}) without an A16 decode_method"
                )
            if callable(self.decode_method):
                return self.decode_method(layer, x, bias=bias)
            return self.decode_method.apply(layer, x, bias=bias)
        return self.inner.apply(layer, x, bias=bias)

    def __getattr__(self, item):
        return getattr(self.inner, item)


def dequant_native_reference(key, weight, weight_scale):
    """Decode logical [out, in] weights in binary64."""
    import torch

    tags = {torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3"}
    parts = {"weight": (tags.get(weight.dtype), weight.shape),
             key.weight_scale_name: (tags.get(weight_scale.dtype), weight_scale.shape)}
    validate_native_leaf("weight", key.quant_format, parts, key.scale_strategy, key.group_size,
                         key.block_structure, DEFAULT_NATIVE_ROTATION)
    scale = weight_scale.double()
    if key.block_structure:
        n, d = weight.shape
        scale = scale.repeat_interleave(PAD_TO, 0).repeat_interleave(PAD_TO, 1)[:n, :d]
    return weight.double() * scale


def fwht_128(x):
    """Apply the normalized Sylvester transform to independent groups of 128."""
    import torch

    require(x.size(-1) % PAD_TO == 0, "Hadamard width must be divisible by 128")
    y = x if x.dtype == torch.float64 else x.float()
    step = 1
    while step < PAD_TO:
        a, b = y.reshape(-1, 2, step).unbind(1)
        y = torch.stack((a + b, a - b), 1)
        step *= 2
    return (y.reshape_as(x) * (PAD_TO ** -0.5)).to(x.dtype)


@cache
def _vllm_rotation_type():
    from vllm.model_executor.layers.linear import LinearMethodBase, register_weight_loader_v2_supported_method

    @register_weight_loader_v2_supported_method
    class RotatedLinear(RotatedNativeLinearMethod, LinearMethodBase):
        pass

    return RotatedLinear


class RotatedNativeLinearMethod:
    def __init__(self, inner, rotation, *, must_understand, had_fn=fwht_128):
        tokens = native_rotation_tokens("native", rotation, PAD_TO, PAD_TO)
        require("custom_rotation" in tokens, "expected custom_rotation")
        missing = tokens - set(must_understand)
        require(not missing, f"undeclared {sorted(missing)}")
        self.inner, self.rotation, self.had = inner, rotation.copy(), had_fn

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **attrs):
        import torch

        require(len(output_partition_sizes) == 1, "custom_rotation requires one native projection")
        d, n = input_size_per_partition, output_partition_sizes[0]
        native_rotation_tokens("native", self.rotation, d, n)
        rank = getattr(layer, "tp_rank", 0)
        dtype = torch.bfloat16 if self.rotation["scale_dtype"] == "bf16" else torch.half
        self.inner.create_weights(layer, d, output_partition_sizes, input_size, output_size,
                                  params_dtype, **attrs)
        # Opt out of vLLM fused act+quant (quant_activation.py:84): inputs must be rotated first.
        layer.requires_unquantized_input = True
        self._loaded = set()

        def register(name, local, full):
            start = 0 if local == full else rank * local
            require(local > 0 and full % local == 0 and 0 <= start <= full - local, f"{name} TP range")

            def load(param, tensor):
                require(name not in self._loaded and tensor.shape == (full,) and tensor.dtype == dtype,
                        f"invalid or duplicate {name}")
                param.copy_(tensor[start:start + local])
                self._loaded.add(name)

            param = torch.nn.Parameter(torch.empty(local, dtype=dtype), requires_grad=False)
            param.weight_loader = load
            layer.register_parameter(name, param)

        self.scales = set()
        if self.rotation["sides"] in ("in_only", "in_out"):
            register("suh", d, input_size)
            self.scales.add("suh")
        if self.rotation["sides"] in ("out_only", "in_out"):
            register("svh", n, output_size)
            self.scales.add("svh")

    def process_weights_after_loading(self, layer):
        import torch

        missing = self.scales - self._loaded
        require(not missing, f"missing rotation scales {sorted(missing)}")
        require(all(torch.isfinite(getattr(layer, name)).all() for name in self.scales),
                "non-finite rotation scales")
        self.inner.process_weights_after_loading(layer)

    def apply(self, layer, x, bias=None):
        import torch

        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"RotatedNativeLinearMethod requires an unquantized Tensor input, got {type(x).__name__}"
            )
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if "suh" in self.scales:
            x = self.had(x.to(dtype) * layer.suh).to(x.dtype)
        y = self.inner.apply(layer, x, bias=None).to(dtype)
        if "svh" in self.scales:
            y = self.had(y) * layer.svh
        return (y if bias is None else y + bias).to(x.dtype)
