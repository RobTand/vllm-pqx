"""Serve a grouped output projection: group g of the input meets only the weights of leaf g."""

import re
from functools import partial

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearMethodBase

from . import ops
from .linear import PqxLinearMethod
from .runtime_contract import MAX_URTQ1_PLAN_LEAVES as PLAN_LEAVES, URTQ1_RUNTIME_CONTRACT  # TP2 owns 4 groups: one launch
from .spec_ext import MXFP8, MXL1, QUANT_FORMAT_URTQ1, require
from .stacked_linear import urtq1_stack_leaves

# vLLM module classes with one independent input per group. They call grouped_forward and never the flat apply.
GROUPED_LINEARS = frozenset(URTQ1_RUNTIME_CONTRACT["grouped_linear"]["layer_classes"])


def is_grouped_linear(layer):
    return any(cls.__name__ in GROUPED_LINEARS for cls in type(layer).__mro__)


def group_leaves(leaves, prefix):
    """The leaves `prefix.g0`, `prefix.g1`, ... in order. One leaf for the whole projection is refused: it has one input."""
    require(prefix not in leaves, f"{prefix} is one leaf; a grouped projection needs one leaf per group ({prefix}.g0, ...)")
    found = {int(m[1]): leaf for name, leaf in leaves.items() if (m := re.fullmatch(re.escape(prefix) + r"\.g(0|[1-9][0-9]*)", name))}
    require(found and sorted(found) == list(range(len(found))), f"{prefix} missing group leaves, found {sorted(found)}")
    group = urtq1_stack_leaves([found[g] for g in range(len(found))])
    for leaf in group:
        require(leaf.quant_format in (QUANT_FORMAT_URTQ1, MXL1, MXFP8, "bf16") and not leaf.has_bias and not leaf.is_ring_embedding,
                f"{leaf.name} needs URTQ1, MXL1, MXFP8 or BF16 without bias")
    require(len({leaf.logical_shape for leaf in group}) == 1, f"{prefix} group shapes differ")
    ops.require_a16_role(prefix, "grouped projections", group)
    return group


class PqxGroupedLinearMethod(LinearMethodBase):
    """Each rank owns whole groups. Consecutive URTQ1 groups share a plan."""

    def __init__(self, leaves, *, prefix, config):
        self.leaves, self.prefix, self.config = leaves, prefix, config
        self.methods = [PqxLinearMethod([leaf], prefix=leaf.name, config=config) for leaf in leaves]

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size, params_dtype,
                       **extra_weight_attrs):
        count, size, rank = len(self.leaves), layer.tp_size, layer.tp_rank
        require(count % size == 0 and output_size % count == 0, f"{self.prefix} {count} groups do not split over {size} ranks")
        self.k, self.width, self.local = input_size, output_size // count, count // size
        self.first, self.dtype = rank * self.local, params_dtype
        require(input_size_per_partition == input_size and sum(output_partition_sizes) == self.local * self.width
                and self.leaves[0].logical_shape == (self.k, self.width),
                f"{self.prefix} group shape {self.leaves[0].logical_shape} does not match {(self.k, self.width)}")
        for g, (leaf, method) in enumerate(zip(self.leaves, self.methods)):
            child = nn.Module()                                      # its parameters take the checkpoint names of leaf g
            child.tp_size, child.tp_rank = 1, 0                      # a group is never split again
            layer.add_module(f"g{g}", child)
            method.discard = not self.first <= g < self.first + self.local
            if method.discard:
                self.config.expect_discards(leaf.stored_tensors)
            method.create_weights(child, self.k, [self.width], self.k, self.width, params_dtype)
        self._abi2 = ops.uses_abi2(self.leaves)
        if any(method._urtq1 for method in self.methods):
            name = "Urtq1LinearPlanV2" if self._abi2 else "Urtq1LinearPlan"
            ops.require_keywords(ops.get_urtq_ext(torch.get_default_device()), name)
        layer.grouped_forward = partial(self.grouped_forward, layer)

    def process_weights_after_loading(self, layer):
        require(layer.n_local_groups == self.local, f"{self.prefix} has {layer.n_local_groups} local groups, the checkpoint {self.local}")
        require(not getattr(layer, "_pqx_ready", False), f"{self.prefix} requires a fresh layer binding")
        own = [(self.leaves[g], getattr(layer, f"g{g}")) for g in range(self.first, self.first + self.local)]
        for g, method in enumerate(self.methods):
            require(len(getattr(layer, f"g{g}")._pqx_loaded_shards) == len(method.expected), f"{method.prefix} missing shards")
        self.config.verify_complete_consumption()
        ops.register_custom_ops()
        _, rows = ops.urtq1_capture_bounds()
        pool, handles = self.config._urtq_pool, []
        self.parts, a = [], 0
        while a < self.local:
            method = self.methods[self.first + a]
            if not method._urtq1:
                child = own[a][1]
                method.process_weights_after_loading(child)
                self.parts.append((a, None, partial(method.apply, child)))
                a += 1
                continue
            b = a + 1
            while b < min(a + PLAN_LEAVES, self.local) and own[b][0].quant_format == QUANT_FORMAT_URTQ1:
                b += 1
            leaves, children = zip(*own[a:b])
            planes = [[getattr(child, f"_pqx_{p}_0") for child in children] for p in ("trellis", "suh", "svh")]
            handles.append(ops.prepare_urtq1_linear(
                *planes, **ops.plan_rates(self._abi2, [leaf.plan.k4 for leaf in leaves]),
                act=[ops.urtq1_activation_format(leaf) for leaf in leaves], pool=pool, names=[leaf.name for leaf in leaves], rows=rows,
                grouped=True, sidecar_sha256=self.config.checkpoint.sidecar_sha256, prefix=f"{self.prefix}[{a}]", tp_rank=layer.tp_rank,
                tp_size=layer.tp_size))
            self.parts.append((a, handles[-1], None))
            a = b
        layer._pqx_urtq1_plans, layer._pqx_urtq1_workspace = tuple(handles), pool
        layer._pqx_routes = tuple(("urtq1", "native") for leaf, _ in own if leaf.quant_format == QUANT_FORMAT_URTQ1)
        with pool.suppress_dispatch():                                # both routes run once outside graph capture
            for m in (1, min(rows, handles[0].info["m_gemv"] + 1 if handles else 5)):
                self.project(layer, next(layer.parameters()).new_zeros((m, self.local, self.k), dtype=self.dtype))
        layer._pqx_ready = True

    def project(self, layer, x):
        """[T, local groups, K] -> [T, local groups, N] in producer order."""
        require(x.ndim == 3 and x.shape[1:] == (self.local, self.k) and x.dtype == self.dtype,
                f"{self.prefix} expected {self.dtype} [T, {self.local}, {self.k}], got {x.dtype} {tuple(x.shape)}")
        kernel = torch.ops.vllm if torch.compiler.is_compiling() else ops
        parts = [apply(x[:, i]) if h is None else kernel.pqx_urtq1_linear_fwd(
            x[:, i:i + h.k // self.k].reshape(x.shape[0], h.k), ops.plan_ref(h), h.n, False, None) for i, h, apply in self.parts]
        return (parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)).view(x.shape[0], self.local, self.width)

    def grouped_forward(self, layer, o, positions, cos_sin_cache, *, n_groups, heads_per_group, nope_dim, rope_dim, o_lora_rank, **_):
        """The vLLM contract of wo_a: inverse RoPE of the attention output, then one GEMM per group. The input stays BF16 (A16)."""
        require((n_groups, o_lora_rank) == (self.local, self.width), f"{self.prefix} expected {(self.local, self.width)} groups and width")
        return self.project(layer, layer.grouped_input(o, positions, cos_sin_cache, n_groups=n_groups, heads_per_group=heads_per_group,
                                                       nope_dim=nope_dim, rope_dim=rope_dim))

    def apply(self, layer, x, bias=None):
        raise RuntimeError(f"{self.prefix} has one input per group; call grouped_forward")
