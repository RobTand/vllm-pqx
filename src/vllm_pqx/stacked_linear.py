"""Describe the wire leaves and tensor partitions of a fused linear layer."""

from dataclasses import dataclass
from typing import Literal, get_args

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
