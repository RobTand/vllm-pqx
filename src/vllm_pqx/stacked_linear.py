"""Describe the wire leaves and tensor partitions of a fused linear layer."""

from dataclasses import dataclass
from typing import Literal, get_args

from .spec_ext import NATIVE_FORMATS, QUANT_FORMAT_URTQ1, TORCH_TO_WIRE_DTYPE, require
from .tp_spans import validate_shard_groups

PartitionMode = Literal["column", "kv", "replicated", "row"]


@dataclass(frozen=True)
class StackedLinearSpec:
    components: tuple[str, ...]
    partition_modes: tuple[PartitionMode, ...]
    kind: str = "custom"
    shard_id_map: dict[object, int] | None = None
    shard_groups: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self):
        if self.shard_groups is not None:
            groups = validate_shard_groups(self.shard_groups, len(self.components), len(self.partition_modes))
            object.__setattr__(self, "shard_groups", groups)
        elif not self.components or len(self.components) != len(self.partition_modes):
            raise ValueError("components and partition_modes must have the same nonzero length")
        if any(mode not in get_args(PartitionMode) for mode in self.partition_modes):
            raise ValueError("invalid partition_modes")
        if any(type(i) is not int or not 0 <= i < len(self.components)
               for i in (self.shard_id_map or {}).values()):
            raise ValueError("invalid shard_id_map")


_REGISTRY: dict[str, StackedLinearSpec] = {}
_EP_LOADED = False


def register_stacked_linear(class_name: str, spec: StackedLinearSpec) -> None:
    _REGISTRY[class_name] = spec


def lookup_stacked_linear(layer) -> StackedLinearSpec | None:
    global _EP_LOADED
    inline = getattr(layer, "pqx_stacked_spec", None)
    if inline is not None:
        return inline
    if not _EP_LOADED:
        from importlib.metadata import entry_points
        for ep in entry_points(group="vllm_pqx.stacked_linears"):
            spec = ep.load()
            register_stacked_linear(ep.name, spec() if callable(spec) else spec)
        _EP_LOADED = True
    for cls in type(layer).__mro__:
        if cls.__name__ in _REGISTRY:
            return _REGISTRY[cls.__name__]
    return None


def stack_planes(layer, index, leaf, activation):
    """Keep each local trellis, scale pair and rate in the same stack slot."""
    planes = (getattr(layer, f"_pqx_{p}_{index}") for p in ("trellis", "suh", "svh"))
    return (*planes, leaf.plan.k4, activation)


def urtq1_stack_leaves(leaves):
    """Normalize stacked leaves when URTQ1 or native 8-bit formats participate in the projection."""
    if not any(leaf.quant_format == QUANT_FORMAT_URTQ1 or leaf.quant_format in NATIVE_FORMATS for leaf in leaves):
        return leaves
    # The partition planner needs each plain BF16 and native slot's exact physical dimensions.
    from dataclasses import replace

    result = []
    for leaf in leaves:
        if leaf.quant_format == QUANT_FORMAT_URTQ1:
            result.append(leaf)
        elif leaf.quant_format in NATIVE_FORMATS:
            require(leaf.plan is not None, f"{leaf.name} missing validated native leaf plan")
            k, n = leaf.plan.in_features, leaf.plan.out_features
            result.append(replace(leaf, in_pad=k, out_pad=n, logical_shape=(k, n)))
        else:
            desc = leaf.stored_tensors.get(f"{leaf.raw_name}.weight", {})
            dims = desc.get("shape", ())
            dtype = desc.get("dtype")
            require(leaf.quant_format in (None, "bf16") and TORCH_TO_WIRE_DTYPE.get(dtype, dtype) == "BF16"
                    and len(dims) == 2 and min(dims) > 0, f"{leaf.name} mixed stack needs a plain BF16 slot")
            n, k = dims
            result.append(replace(leaf, quant_format="bf16", in_pad=k, out_pad=n, logical_shape=(k, n)))
    return result
