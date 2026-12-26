"""Clean-room Qwen4 (Qwen4Exp / Qwen4Moe) model registration and PLE serving for PQX v1.0."""

from collections.abc import MutableMapping
from contextlib import contextmanager
from copy import copy as shallow_copy
from dataclasses import replace
from functools import cache
import importlib
from importlib.metadata import entry_points
import inspect
import os
from pathlib import Path
from threading import RLock, get_ident

import torch
import torch.nn.functional as F
from torch import nn

from . import ops, spec, stacked_linear
from .qwen4_ple import (
    BINDING,
    BUFFERS,
    COMPANIONS,
    PLE_SIDECAR_OWNER,
    PqxPleRingEmbedding,
    read_and_validate_ple_companions,
    resolve_ple_sidecar_binding,
)
from .tiering import (
    ALLOW_CUDAGRAPH_ENV,
    EMBED_MODE_ENV,
    PLE_MODE_ENV,
    PLE_SOURCE_ENV,
    RDMA_SHA256_ENV,
    STREAMING_SOURCES,
    check_ple_source,
    detect_host_topology,
    parse_allow_cudagraph,
    parse_embed_mode,
    parse_ple_mode,
    parse_ple_source,
    parse_rdma_sha256,
    select_embed_placement,
    select_ple_placement,
)
from .uva_gather import resolve_tier_plan_activations
from .spec import in_component
from .spec_ext import SIDECAR_NGRAM, require, split_tensor_key

LANG = "model.language_model"
EMBED = LANG + ".embed_tokens"
DOWN, INJECT = "input_mix_weight_down", "block_inject_weight"
STACK = "input_mix_weight_down_block_inject.weight"
QSA = "Qwen4ExpQSAQKVIndexerLinear"
AMD_PLE_OPS = ("qwen4_exp_amd_ple_ngram_ids", "qwen4_exp_amd_ple_ngram_embedding")
_PLATFORMS = {"amd": "ROCm", "nvidia": "CUDA"}
_QWEN4_ARCHITECTURES = (
    "Qwen4MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpMTP",
)
_CONSTRUCTION = RLock()


def _get(config, name, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def build_gdn_auxiliary_groups(text_config=None) -> tuple[spec.AuxiliaryGroupSpec, ...]:
    """Return GDN A_log and dt_bias auxiliary groups for Qwen4 linear-attention layers."""
    types = _get(text_config, "layer_types")
    indices = (i for i in range(40) if i % 4 != 3) if types is None else (
        i for i, kind in enumerate(types) if kind == "linear_attention")
    tensor = spec.AuxiliaryTensorSpec("BF16", (_get(text_config, "linear_num_value_heads", 32),))
    return tuple(spec.AuxiliaryGroupSpec(f"{LANG}.layers.{i}.linear_attn",
                                         {"A_log": tensor, "dt_bias": tensor}) for i in indices)


def register_gdn_auxiliary_groups(*, text_config=None, registry=None):
    registry = spec._AUXILIARY_GROUPS if registry is None else registry
    for group in build_gdn_auxiliary_groups(text_config):
        if group.owner in registry:
            require(registry[group.owner] == group, f"conflicting auxiliary group {group.owner}")
        else:
            spec.register_auxiliary_group(group, registry=registry)


def register_hc_stacked_raw(cfg):
    """Register packed hyper-connection down+inject raw weight pairs for every active HC parent."""
    suffix = "." + DOWN
    parents = sorted(
        name[:-len(suffix)]
        for name in cfg._raw_leaves
        if name.endswith(suffix) and (name[:-len(suffix)] + "." + INJECT) in cfg._raw_leaves
    )
    for parent in parents:
        names = (f"{parent}.{DOWN}", f"{parent}.{INJECT}")
        if any(cfg._raw_leaves[n].name in cfg._excluded_leaves for n in names):
            continue
        keys = [n + ".weight" for n in names]
        mapped = [cfg._raw_leaves[n].name.rsplit(".", 1)[0] for n in names]
        require(mapped[0] == mapped[1], f"split HC destination {parent}")
        dest = f"{mapped[0]}.{STACK}"
        if not all(cfg._stacked_raw.get(k) == dest for k in keys):
            cfg.register_stacked_raw(dest, keys)


def make_qsa_stacked_spec():
    return stacked_linear.StackedLinearSpec(
        ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"),
        ("column", "kv", "kv", "replicated"),
    )


def register_qwen4_stacked_linears():
    existing = stacked_linear._REGISTRY.get(QSA)
    if existing is None:
        stacked_linear.register_stacked_linear(QSA, make_qsa_stacked_spec())
    else:
        require(existing == make_qsa_stacked_spec(), "conflicting QSA spec")


def register_qwen4_sidecar():
    from . import config

    resolvers = [e.load() for e in entry_points(group="vllm_pqx.sidecar_bindings") if e.name == BINDING]
    if BINDING in config._SIDECAR_BINDINGS:
        resolvers.append(config._SIDECAR_BINDINGS[BINDING])
    if not resolvers:
        config.register_sidecar_binding(BINDING, resolve_ple_sidecar_binding)
    else:
        require(resolvers == [resolve_ple_sidecar_binding], "conflicting PLE binding")


def _is_cuda_or_rocm(platform):
    """True on CUDA and ROCm. Prefer vLLM's is_cuda_alike(); a platform without it answers is_cuda() or is_rocm()."""
    alike = getattr(platform, "is_cuda_alike", None)
    if callable(alike):
        return bool(alike())
    is_cuda, is_rocm = getattr(platform, "is_cuda", None), getattr(platform, "is_rocm", None)
    return bool((callable(is_cuda) and is_cuda()) or (callable(is_rocm) and is_rocm()))


def _is_rocm(platform):
    is_rocm = getattr(platform, "is_rocm", None)
    return bool(callable(is_rocm) and is_rocm())


def _alias_config_class(base_cls, model_type):
    """Build a thin subclass whose model_type matches the registered alias for transformers AutoConfig.register."""
    name = "".join(part.capitalize() for part in model_type.split("_")) + "Config"
    return type(name, (base_cls,), {"model_type": model_type, "__module__": __name__})


def _register_rocm_config_aliases():
    """On stock vllm-rocm builds that register qwen4_exp without qwen4_moe, alias both registries."""
    has_exp = False
    has_exp_text = False
    try:
        from vllm.transformers_utils.config import _CONFIG_REGISTRY
    except ImportError:
        _CONFIG_REGISTRY = None
    if isinstance(_CONFIG_REGISTRY, MutableMapping):
        has_exp = "qwen4_exp" in _CONFIG_REGISTRY
        has_exp_text = "qwen4_exp_text" in _CONFIG_REGISTRY
        if has_exp and "qwen4_moe" not in _CONFIG_REGISTRY:
            _CONFIG_REGISTRY["qwen4_moe"] = _CONFIG_REGISTRY["qwen4_exp"]
        if has_exp_text and "qwen4_moe_text" not in _CONFIG_REGISTRY:
            _CONFIG_REGISTRY["qwen4_moe_text"] = _CONFIG_REGISTRY["qwen4_exp_text"]
    if not (has_exp or has_exp_text):
        return
    try:
        import transformers
        from vllm.transformers_utils.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
    except ImportError:
        return
    mapping = getattr(transformers, "CONFIG_MAPPING", ())
    auto_cfg = getattr(transformers, "AutoConfig", None)
    if auto_cfg is None or not callable(getattr(auto_cfg, "register", None)):
        return
    if has_exp and "qwen4_moe" not in mapping:
        auto_cfg.register("qwen4_moe", _alias_config_class(Qwen4ExpConfig, "qwen4_moe"), exist_ok=True)
    if has_exp_text and "qwen4_moe_text" not in mapping:
        auto_cfg.register("qwen4_moe_text", _alias_config_class(Qwen4ExpTextConfig, "qwen4_moe_text"), exist_ok=True)


def register_qwen4():
    """Register Qwen4 auxiliary groups, QSA stacked linear, PLE sidecar binding, ROCm aliases and models."""
    register_gdn_auxiliary_groups()
    register_qwen4_stacked_linears()
    try:
        import vllm
    except ModuleNotFoundError as exc:
        if exc.name != "vllm":
            raise
        return
    register_qwen4_sidecar()
    try:
        from vllm.platforms import current_platform
    except ModuleNotFoundError as exc:
        if exc.name not in ("vllm", "vllm.platforms"):
            raise
        return
    if _is_rocm(current_platform):
        _register_rocm_config_aliases()
    model_registry = getattr(vllm, "ModelRegistry", None)
    if model_registry is not None and _is_cuda_or_rocm(current_platform):
        for arch in _QWEN4_ARCHITECTURES:
            cls = arch.replace("Moe", "Exp")
            model_registry.register_model(arch, f"{__name__}:Pqx{cls}")


def _qwen4_backend():
    """Upstream order: XPU and TPU are refused, ROCm loads amd, every other platform loads nvidia."""
    try:
        from vllm.platforms import current_platform
    except ModuleNotFoundError as exc:
        if exc.name not in ("vllm", "vllm.platforms"):
            raise
        return "nvidia"  # No platform module (CPU unit tests): the upstream non-ROCm branch.

    def flag(name):
        fn = getattr(current_platform, name, None)
        return callable(fn) and bool(fn())

    if flag("is_xpu") or flag("is_tpu"):
        raise NotImplementedError("Qwen4Exp supports CUDA and ROCm only")
    return "amd" if flag("is_rocm") else "nvidia"


def _qwen4_modules(backend):
    """(model, ple_layer) of one backend. A missing backend fails closed; ROCm never falls back to nvidia."""
    platform = _PLATFORMS[backend]
    if backend == "amd":
        loaders = (
            ("vllm.models.qwen4_exp.amd.model", lambda: importlib.import_module("vllm.models.qwen4_exp.amd.model")),
            ("vllm.models.qwen4_exp.amd.ple_layer",
             lambda: importlib.import_module("vllm.models.qwen4_exp.amd.ple_layer")),
        )
    else:
        loaders = (
            ("vllm.models.qwen4_exp.nvidia.model",
             lambda: importlib.import_module("vllm.models.qwen4_exp.nvidia.model")),
            ("vllm.models.qwen4_exp.nvidia.ple_layer",
             lambda: importlib.import_module("vllm.models.qwen4_exp.nvidia.ple_layer")),
        )
    modules = []
    for path, load in loaders:
        try:
            modules.append(load())
        except ImportError as exc:
            raise RuntimeError(f"Qwen4Exp on {platform}: cannot import {path} ({exc}); the active vLLM runtime "
                               f"lacks qwen4_exp model support for {platform}") from exc
    return tuple(modules)


def _qwen4_mtp_module(backend):
    """MTP module of one backend. A missing backend fails closed; ROCm never falls back to nvidia."""
    platform = _PLATFORMS[backend]
    if backend == "amd":
        path, load = "vllm.models.qwen4_exp.amd.mtp", lambda: importlib.import_module("vllm.models.qwen4_exp.amd.mtp")
    else:
        path, load = ("vllm.models.qwen4_exp.nvidia.mtp",
                      lambda: importlib.import_module("vllm.models.qwen4_exp.nvidia.mtp"))
    try:
        return load()
    except ImportError as exc:
        raise RuntimeError(f"Qwen4ExpMTP on {platform}: cannot import {path} ({exc}); the active vLLM runtime "
                           f"lacks qwen4_exp MTP support for {platform}") from exc


def _amd_ple_ops():
    """The AMD n-gram ID and resident lookup custom ops, or None for an op this vLLM did not register."""
    return tuple(getattr(torch.ops.vllm, name, None) for name in AMD_PLE_OPS)


def _validate_step_tuple(primary, cpu):
    """Validate one authoritative step tuple; reject partial CPU tuples, mixed devices, and stale CPU copies."""
    if cpu is not None:
        require(len(cpu) == 3 and all(t is not None for t in cpu),
                "partial CPU prefetch tuple: provide input_ids_cpu, query_start_loc_cpu and ngram_context_cpu")
        require(all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in cpu),
                "CPU prefetch inputs must be CPU tensors")
        for p, c in zip(primary, cpu):
            if p is not None:
                require(isinstance(p, torch.Tensor) and p.shape == c.shape and p.dtype == c.dtype,
                        "incompatible metadata between primary and CPU step inputs")
                if p.device.type == "cpu":
                    require(torch.equal(p, c), "stale CPU prefetch input differs from primary step input")
        require(len({p.device for p in primary if p is not None}) <= 1, "mixed-device PLE step inputs are unsupported")
        return cpu, True
    require(all(isinstance(t, torch.Tensor) for t in primary), "missing PLE step inputs")
    require(len({t.device for t in primary}) == 1, "mixed-device PLE step inputs are unsupported")
    return primary, primary[0].device.type == "cpu"


class StreamingNGramMixin:
    """Start the PLE gather once per step and consume it at the owning layer. Resident tables skip both.

    NVIDIA calls (hidden_states, input_ids, query_start_loc, ngram_context) and owns compute_ngram_ids. AMD calls
    (input_ids, query_start_loc, ngram_context) and hashes and looks up through Dynamo-opaque custom ops (or
    buffered PyTorch ops on older vllm-rocm builds)."""

    _upstream_ids = False  # True where the upstream class defines compute_ngram_ids (nvidia or older amd).
    _upstream_ids_has_output = False

    def start_prefetch(self, input_ids, query_start_loc, ngram_context, cpu=None):
        # _PqxQwen4Model.forward may already have started this step's gather before embed_tokens.
        # CPU tokens (or validated CPU copies) are hashed on the host with no device read-back. Device-only
        # callers keep upstream compute_ngram_ids and a synchronizing .cpu() in start_prefetch.
        if not self.ngram_embedding.supports_prefetch or self._step_prefetched:
            return
        (ids, qsl, context), use_cpu = _validate_step_tuple((input_ids, query_start_loc, ngram_context), cpu)
        require(ids.numel() <= self._prefetch_ids.shape[0], "PLE prefetch exceeds max_total_tokens")
        if use_cpu:
            self.ngram_embedding.start_prefetch_from_tokens(ids, qsl, context, eos_token=self.eos_token_id)
            return
        require(ids.device == self.ngram_embedding.head_bias.device, "PLE step inputs must match execution device")
        ngram_ids = self._compute_ngram_ids(ids, qsl, context, output=self._prefetch_ids[: ids.numel()])
        self.ngram_embedding.start_prefetch(ngram_ids)

    def _compute_ngram_ids_buffered(self, flat, query_start_loc, ngram_context, out):
        """Exact PyTorch fallback matching upstream compute_ngram_ids using preallocated positions/padded buffers."""
        num_tokens = flat.shape[0]
        num_reqs = query_start_loc.numel() - 1
        if num_tokens == 0:
            return out
        require(self.positions_buffer.device == flat.device and self.padded_buffer.device == flat.device,
                "PLE buffer device mismatch")
        require(num_tokens <= self.positions_buffer.shape[0], "PLE tokens exceed max_total_tokens")
        require(0 < num_reqs <= self.padded_buffer.shape[0], "PLE requests exceed max_num_reqs")
        require(ngram_context.ndim == 2 and ngram_context.shape[0] >= num_reqs
                and ngram_context.shape[1] == self.ngram_size - 1, "invalid ngram_context shape")
        input_ids = flat.long()
        qsl = query_start_loc.long()
        positions = self.positions_buffer[:num_tokens]
        packed = self.padded_buffer[:num_reqs, :num_tokens]
        packed.fill_(self.eos_token_id)
        request_indices = torch.searchsorted(qsl, positions, right=True) - 1
        request_indices = request_indices.clamp(0, num_reqs - 1)
        columns = (positions - qsl[request_indices]).clamp(0, num_tokens - 1)
        packed[request_indices, columns] = input_ids
        ctx = ngram_context[:num_reqs].to(device=input_ids.device, dtype=torch.int64)
        context = torch.cat([ctx, packed], dim=-1)
        width = context.shape[1]
        pos_2d = torch.arange(width, device=input_ids.device, dtype=torch.int64)
        eos_pos = torch.where(context == self.eos_token_id, pos_2d, -1)
        prev_eos_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((num_reqs, 1), -1), prev_eos_inc[:, :-1]], dim=1)
        in_seg = pos_2d.unsqueeze(0) - prev_eos - 1
        shifted = [context]
        for shift in range(1, self.ngram_size):
            src = pos_2d - shift
            gather_idx = src.clamp_min(0).unsqueeze(0).expand(num_reqs, -1)
            gathered = context.gather(1, gather_idx)
            valid = (src.unsqueeze(0) >= 0) & (in_seg >= shift)
            shifted.append(torch.where(valid, gathered, context.new_full((), self.eos_token_id)))
        heads_offsets, heads_vocab_sizes, layer_mults = self._companion_tensors(input_ids.device)
        adj_cols = columns + (self.ngram_size - 1)
        mixed = shifted[0] * layer_mults[0]
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = torch.bitwise_xor(mixed, shifted[ngram - 1] * layer_mults[ngram - 1])
            sizes = heads_vocab_sizes[start:end]
            offsets = heads_offsets[start:end]
            ids = torch.remainder(mixed.unsqueeze(-1), sizes) + offsets
            out[:, start:end].copy_(ids[request_indices, adj_cols])
        return out

    def _companion_tensors(self, device):
        trusted = getattr(self.ngram_embedding, "_trusted_companions", None)
        if trusted is not None and trusted[0].device == device:
            return trusted
        return self.ngram_heads_offsets, self.ngram_heads_vocab_sizes, self.layer_multipliers

    def _call_opaque_ple_ngram_ids(self, flat, query_start_loc, ngram_context, output=None):
        """Invoke upstream ple_ngram_ids through Dynamo-opaque torch.ops.vllm.pqx_ple_ngram_ids with frozen companions."""
        heads_offsets, heads_vocab_sizes, layer_mults = self._companion_tensors(flat.device)
        if torch.compiler.is_compiling():
            res = torch.ops.vllm.pqx_ple_ngram_ids(
                flat,
                query_start_loc,
                ngram_context,
                layer_mults,
                heads_vocab_sizes,
                heads_offsets,
                int(self.eos_token_id),
                int(self.heads_per_ngram),
            )
            if output is not None:
                output.copy_(res)
                return output
            return res
        return ops._run_ple_ngram_ids(
            flat,
            query_start_loc,
            ngram_context,
            layer_mults,
            heads_vocab_sizes,
            heads_offsets,
            int(self.eos_token_id),
            int(self.heads_per_ngram),
            output=output,
        )

    def _compute_ngram_ids(self, input_ids, query_start_loc, ngram_context, output=None):
        if self._upstream_ids:  # nvidia or older amd
            flat = input_ids.reshape(-1)
            if flat.is_cuda:
                has_vllm_op = getattr(self, "_has_vllm_ple_ngram_ids", None)
                if has_vllm_op is None:
                    has_vllm_op = ops._resolve_vllm_ple_ngram_ids(required=False) is not None
                if has_vllm_op:
                    return self._call_opaque_ple_ngram_ids(flat, query_start_loc, ngram_context, output=output)
            if output is None:
                return self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
            if self._upstream_ids_has_output:
                return self.compute_ngram_ids(input_ids, query_start_loc, ngram_context, output=output)
            result = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
            output.copy_(result)
            return output
        flat = input_ids.reshape(-1)
        out = flat.new_empty((flat.shape[0], self.ngram_heads), dtype=torch.int64) if output is None else output
        if self._amd_ids_op is not None:  # Upstream amd: outside Inductor's FX graph, safe under HIP graph capture.
            self._amd_ids_op(flat, query_start_loc, ngram_context, out, self.layer_name)
        elif self._ple_ngram_ids is not None:
            if flat.is_cuda and getattr(self, "_ple_ngram_ids_is_vllm", False):
                return self._call_opaque_ple_ngram_ids(flat, query_start_loc, ngram_context, output=output)
            heads_offsets, heads_vocab_sizes, layer_mults = self._companion_tensors(flat.device)
            self._ple_ngram_ids(input_ids=flat, query_start_loc=query_start_loc, ngram_context=ngram_context,
                                layer_multipliers=layer_mults,
                                ngram_heads_vocab_sizes=heads_vocab_sizes,
                                ngram_heads_offsets=heads_offsets, eos_token_id=self.eos_token_id,
                                heads_per_ngram=self.heads_per_ngram, output=out)
        elif getattr(self, "positions_buffer", None) is not None and flat.device.type in ("cpu", "cuda"):
            self._compute_ngram_ids_buffered(flat, query_start_loc, ngram_context, out)
        elif flat.device.type == "cpu":
            out.copy_(self.ngram_embedding.ngram_ids_cpu(flat, query_start_loc, ngram_context,
                                                         eos_token=self.eos_token_id))
        else:
            raise RuntimeError(f"PLE n-gram IDs on {flat.device} need torch.ops.vllm.{AMD_PLE_OPS[0]} or the AMD "
                               "ple_ngram_ids kernel; this vLLM provides neither")
        return out

    def _validate_trusted_ngram_inputs(self, input_ids, query_start_loc, ngram_context, table):
        """Validate step inputs and bound companions before trusted internal UVA PLE gather.

        Runs zero-sync host-metadata validation during torch.compile and CUDA/HIP graph capture, and verifies
        exact query_start_loc boundaries and public companion values on eager non-capturing calls.
        """
        exec_dev = table.head_bias.device
        require(
            isinstance(input_ids, torch.Tensor)
            and isinstance(query_start_loc, torch.Tensor)
            and isinstance(ngram_context, torch.Tensor),
            "missing PLE step inputs",
        )
        require(
            input_ids.device == exec_dev and query_start_loc.device == exec_dev and ngram_context.device == exec_dev,
            "PLE step inputs must match execution device",
        )
        require(
            input_ids.dtype in (torch.int32, torch.int64)
            and query_start_loc.dtype in (torch.int32, torch.int64)
            and ngram_context.dtype in (torch.int32, torch.int64),
            "PLE step inputs must be integer tensors",
        )
        if not torch.compiler.is_compiling():
            require(
                not input_ids.is_neg() and not query_start_loc.is_neg() and not ngram_context.is_neg(),
                "PLE step inputs must not be lazy-negative views",
            )
        require(input_ids.shape[0] <= self.max_total_tokens, "PLE tokens exceed max_total_tokens")
        require(query_start_loc.ndim == 1 and query_start_loc.shape[0] >= 1, "invalid query_start_loc")
        num_reqs = query_start_loc.shape[0] - 1
        require(input_ids.shape[0] == 0 or num_reqs > 0, "invalid query_start_loc for non-empty batch")
        if self.max_num_reqs is not None:
            require(num_reqs <= self.max_num_reqs, "PLE requests exceed max_num_reqs")
        require(
            ngram_context.ndim == 2
            and ngram_context.shape[1] == self.ngram_size - 1
            and ngram_context.shape[0] >= num_reqs,
            "invalid ngram_context shape",
        )
        require(self.ngram_heads == table.spec.num_heads and self.ngram_size == table.spec.num_layers,
                "PLE head/layer metadata mismatch")
        bound = table._bound_companions
        trusted = table._trusted_companions
        require(bound is not None and len(bound) == 3 and trusted is not None and len(trusted) == 3,
                "PLE companions not bound before trusted UVA lookup")
        offsets, vocab_sizes, multipliers = (
            self.ngram_heads_offsets,
            self.ngram_heads_vocab_sizes,
            self.layer_multipliers,
        )
        require(
            offsets is bound[0] and vocab_sizes is bound[1] and multipliers is bound[2],
            "PLE companion buffers changed after bind",
        )
        require(
            offsets.device == exec_dev and offsets.shape == (table.spec.num_heads,) and offsets.dtype == torch.int64
            and vocab_sizes.device == exec_dev and vocab_sizes.shape == (table.spec.num_heads,)
            and vocab_sizes.dtype == torch.int64
            and multipliers.device == exec_dev and multipliers.shape == (table.spec.num_layers,)
            and multipliers.dtype == torch.int64
            and trusted[0].device == exec_dev and trusted[1].device == exec_dev and trusted[2].device == exec_dev,
            "PLE companion buffer metadata mismatch",
        )
        compiling = torch.compiler.is_compiling()
        capturing = False if compiling else (ops._capturing_device(exec_dev) or table._capturing(input_ids))
        if not compiling and not capturing:
            # Eager non-capturing paths check public companion values against private frozen snapshots (defending
            # upstream/AMD ID producers against in-place mutation) and validate query_start_loc boundaries directly.
            require(
                torch.equal(offsets, trusted[0])
                and torch.equal(vocab_sizes, trusted[1])
                and torch.equal(multipliers, trusted[2]),
                "PLE companion buffer values mutated after bind",
            )
            qsl_cpu = query_start_loc.detach().to(device="cpu", dtype=torch.int64)
            num_tokens = int(input_ids.shape[0])
            require(
                int(qsl_cpu[0].item()) == 0
                and int(qsl_cpu[-1].item()) == num_tokens
                and (qsl_cpu.numel() <= 1 or bool((qsl_cpu[1:] >= qsl_cpu[:-1]).all().item())),
                "invalid query_start_loc values: must start at 0, be non-decreasing, and end at num_tokens",
            )

    def forward(self, *args):
        require(len(args) in (3, 4), "PLE embedding takes (input_ids, query_start_loc, ngram_context) after an "
                                     "optional hidden_states")
        input_ids, query_start_loc, ngram_context = args[-3:]
        require(input_ids is not None and query_start_loc is not None and ngram_context is not None,
                "missing PLE step inputs")
        require(input_ids.ndim >= 1, "PLE input_ids must have at least 1 dimension")
        input_ids, table = input_ids.reshape(-1), self.ngram_embedding
        if table.supports_prefetch and table.has_pending_prefetch:
            self._step_prefetched = False
            return table.finalize_prefetch(total_tokens=input_ids.shape[0])
        if table.is_uva_pinned:
            self._validate_trusted_ngram_inputs(input_ids, query_start_loc, ngram_context, table)
        ngram_ids = self._compute_ngram_ids(input_ids, query_start_loc, ngram_context)
        if table.is_uva_pinned:
            require(
                ngram_ids.ndim == 2
                and ngram_ids.shape == (input_ids.shape[0], table.spec.num_heads)
                and ngram_ids.dtype in (torch.int64, torch.int32)
                and ngram_ids.device == table.head_bias.device
                and (torch.compiler.is_compiling() or not ngram_ids.is_neg()),
                "PLE internal n-gram IDs output geometry mismatch",
            )
            return table.forward_trusted(ngram_ids).flatten(-2)
        if self._amd_embed_op is None or table.supports_prefetch:
            return table(ngram_ids).flatten(-2)
        # amd resident: the large table stays outside Dynamo, as upstream keeps its device table.
        output = ngram_ids.new_empty((ngram_ids.shape[0], self.embedding_dim), dtype=table.params_dtype)
        self._amd_embed_op(ngram_ids, output, self.layer_name)
        return output

    def process_weights_after_loading(self):
        dev = self.ngram_embedding.weight.device
        if dev.type == "meta":
            raise RuntimeError("PLE process_weights_after_loading requires a materialized execution device, not meta")
        if self._prefetch_ids.is_meta or self._prefetch_ids.device != dev:
            self._prefetch_ids = torch.empty_like(self._prefetch_ids, device=dev)
        if getattr(self, "max_num_reqs", None) is not None:
            self.positions_buffer = torch.arange(self.max_total_tokens, dtype=torch.int64, device=dev)
            self.padded_buffer = torch.full((self.max_num_reqs, self.max_total_tokens), self.eos_token_id,
                                            dtype=torch.int64, device=dev)
        self.ngram_embedding._bind_companions(self, dev)


def _has_ple_sidecar(cfg):
    return getattr(getattr(cfg, "checkpoint", None), "has_ngram_sidecar", False)


@contextmanager
def install_pqx_ple_embedding(quant_config, layout, *, tp_size=None, ep_size=1, sequence_parallel=False,
                              host_ram_embed=False, backend=None):
    if not _has_ple_sidecar(quant_config):
        yield
        return
    if tp_size is None:
        from vllm.distributed import get_tensor_model_parallel_world_size
        tp_size = get_tensor_model_parallel_world_size()
    require(tp_size == ep_size == 1 and not sequence_parallel, "resident PLE requires TP=1 EP=1 and no SP")
    resolved_backend = backend or _qwen4_backend()
    model, ple_layer = _qwen4_modules(resolved_backend)

    ck, thread = quant_config.checkpoint, get_ident()
    require(ck.sidecar_spec == layout.spec, "PLE checkpoint mismatch")
    embed = quant_config._raw_leaves[EMBED]
    owner = quant_config._raw_leaves[PLE_SIDECAR_OWNER].name
    with _CONSTRUCTION:
        vocab, original = model.VocabParallelEmbedding, ple_layer.Qwen4ExpNGramEmbedding
        base_original = getattr(original, "_pqx_original", original)
        # Upstream amd/model.py omits quant_config on ParallelLMHead (nvidia passes it); inject it for AMD only.
        lm_head_orig = model.ParallelLMHead if resolved_backend == "amd" else None

        def lm_head(*args, **kwargs):
            if get_ident() == thread:
                if "quant_config" in kwargs:
                    if kwargs["quant_config"] is None:
                        kwargs = dict(kwargs, quant_config=quant_config)
                elif len(args) >= 7:
                    if args[6] is None:
                        args = (*args[:6], quant_config, *args[7:])
                else:
                    kwargs = dict(kwargs, quant_config=quant_config)
            return lm_head_orig(*args, **kwargs)

        def tokens(*args, **kwargs):
            if get_ident() == thread:
                if embed.is_ring_embedding:
                    kwargs.update(quant_config=quant_config, prefix=embed.name)
                    return vocab(*args, **kwargs)
                if host_ram_embed:
                    exec_dev = torch.get_default_device()
                    require(exec_dev.type in ("cpu", "cuda"),
                            "host_ram embed_tokens requires cpu or cuda execution device; meta unsupported")
                    with torch.device("cpu"):
                        mod = vocab(*args, **kwargs)
                    _allocate_host_ram_embedding(
                        mod, copy=False, pin=(exec_dev.type == "cuda" and torch.cuda.is_available()),
                    )
                    return mod
            return vocab(*args, **kwargs)

        orig_compute = getattr(base_original, "compute_ngram_ids", None)
        has_upstream_ids = callable(orig_compute)
        has_upstream_output = False
        if has_upstream_ids:
            try:
                params = inspect.signature(orig_compute).parameters
                has_upstream_output = "output" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                has_upstream_output = False

        class PqxQwen4ExpNGramEmbedding(StreamingNGramMixin, base_original):
            _upstream_ids = has_upstream_ids
            _upstream_ids_has_output = has_upstream_output

            # Supports nvidia (4 pos + prefix kw), amd newer (6 pos: ..., prefix, layer_name), and
            # amd builds with max_num_reqs (7 pos: ..., max_num_reqs, prefix, layer_name, no quant_config).
            def __init__(self, config, embedding_dim, ple_dense_layer_id, max_total_tokens,
                         prefix_or_max_reqs=None, layer_name_or_prefix=None, layer_name=None, *,
                         max_num_reqs=None, data_parallel_rank=0, prefix=None, quant_config=None,
                         params_dtype=None, use_sequence_parallel=False):
                nn.Module.__init__(self)
                s = layout.spec
                require(isinstance(max_total_tokens, int) and not isinstance(max_total_tokens, bool)
                        and max_total_tokens > 0, "PLE max_total_tokens must be a positive int")
                if isinstance(prefix_or_max_reqs, int) and not isinstance(prefix_or_max_reqs, bool):
                    require(max_num_reqs is None and prefix is None, "ambiguous PLE max_num_reqs or prefix")
                    max_num_reqs = prefix_or_max_reqs
                    prefix = layer_name_or_prefix
                elif prefix_or_max_reqs is not None:
                    require(not isinstance(prefix_or_max_reqs, bool), "PLE max_num_reqs must be a positive int")
                    require(prefix is None and layer_name is None, "ambiguous PLE prefix or layer_name")
                    prefix = prefix_or_max_reqs
                    layer_name = layer_name_or_prefix
                else:
                    require(layer_name_or_prefix is None, "unexpected positional PLE argument")
                require(max_num_reqs is None or (isinstance(max_num_reqs, int)
                                                 and not isinstance(max_num_reqs, bool) and max_num_reqs > 0),
                        "PLE max_num_reqs must be a positive int")
                require(isinstance(prefix, str) and (layer_name is None or isinstance(layer_name, str) and layer_name),
                        "PLE prefix and layer_name must be strings")
                require(not use_sequence_parallel and ple_dense_layer_id == 0 and prefix + ".ngram_embedding" == owner
                        and embedding_dim == s.num_heads * s.row_dim, "unsupported PLE layer, prefix or SP")
                self.layer_name = layer_name
                self.max_total_tokens = max_total_tokens
                self.max_num_reqs = max_num_reqs
                self._amd_ids_op, self._amd_embed_op = (None, None) if layer_name is None else _amd_ple_ops()
                self._ple_ngram_ids = getattr(ple_layer, "ple_ngram_ids", None)
                resolved_ple_ids = ops._resolve_vllm_ple_ngram_ids(required=False)
                self._has_vllm_ple_ngram_ids = resolved_ple_ids is not None
                self._ple_ngram_ids_is_vllm = (
                    self._ple_ngram_ids is not None and self._ple_ngram_ids is resolved_ple_ids
                )
                self.embedding_dim, self.head_dim = int(embedding_dim), s.row_dim
                self.ngram_size, self.heads_per_ngram = int(config.ngram_size), int(config.heads_per_ngram)
                self.ngram_heads, self.split_ngram_parts = s.num_heads, len(s.shard_names)
                self.eos_token_id, self.unigram_vocab_size = int(config.eos_token_id), int(config.vocab_size)
                self.use_sequence_parallel = self.use_reduce_scatter = False
                self.ngram_embedding = PqxPleRingEmbedding(layout, out_dtype=params_dtype or torch.bfloat16)
                dev = self.ngram_embedding.weight.device
                for name, suffix in zip(BUFFERS, COMPANIONS[1:]):
                    self.register_buffer(name, torch.empty_like(getattr(layout.adapter, suffix), device=dev))
                self.register_buffer("_prefetch_ids", torch.empty(max_total_tokens, s.num_heads, dtype=torch.long,
                                                                  device=dev), persistent=False)
                if max_num_reqs is not None:
                    self.register_buffer("positions_buffer",
                                         torch.arange(max_total_tokens, dtype=torch.int64, device=dev),
                                         persistent=False)
                    self.register_buffer("padded_buffer",
                                         torch.full((max_num_reqs, max_total_tokens), self.eos_token_id,
                                                    dtype=torch.int64, device=dev), persistent=False)
                self._step_prefetched = False

        def ngrams(*args, **kwargs):
            qc = kwargs.get("quant_config")
            matched = qc is quant_config or (resolved_backend == "amd" and qc is None)
            local = get_ident() == thread and matched
            return (PqxQwen4ExpNGramEmbedding if local else original)(*args, **kwargs)

        ngrams._pqx_original = base_original

        try:
            ple_layer.Qwen4ExpNGramEmbedding, model.VocabParallelEmbedding = ngrams, tokens
            if lm_head_orig is not None:
                model.ParallelLMHead = lm_head
            yield
        finally:
            ple_layer.Qwen4ExpNGramEmbedding, model.VocabParallelEmbedding = original, vocab
            if lm_head_orig is not None:
                model.ParallelLMHead = lm_head_orig


def _get_submodule_or_none(model, path):
    if model is None or not path:
        return None
    try:
        return model.get_submodule(path)
    except AttributeError:
        return None


def _raw_destination(cfg, key, leaf, *, model=None):
    if key in cfg._stacked_raw:
        return cfg._stacked_raw[key], (DOWN, INJECT).index(leaf.raw_name.rsplit(".", 1)[1])
    dest = spec.mapped_tensor_key(leaf, key, ext_key_map=cfg._ext_key_map)
    if leaf.mapped_key is not None and len(leaf.stored_tensors) == 1:
        return dest, None
    suffix = key[len(leaf.raw_name):]
    # Packed unquantized MoE experts (e.g. experts.gate_up_proj, experts.down_proj).
    if (leaf.name == "experts" or leaf.name.endswith(".experts")) and suffix in (".gate_up_proj", ".down_proj"):
        param = "w13_weight" if suffix == ".gate_up_proj" else "w2_weight"
        if model is None or _get_submodule_or_none(model, f"{leaf.name}.routed_experts") is not None:
            return f"{leaf.name}.routed_experts.{param}", None
        return f"{leaf.name}.{param}", None
    if suffix != ".weight":
        return dest, None
    # Unpacked per-expert unquantized MoE weights (e.g. experts.0.gate_proj.weight).
    if "experts." in leaf.name and (exp_match := spec._EXPERT_LEAF.fullmatch(leaf.name)):
        exp_prefix, _, proj = exp_match.groups()
        if proj in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
            param = "w2_weight" if proj in ("down_proj", "w2") else "w13_weight"
            if model is None or _get_submodule_or_none(model, f"{exp_prefix}.routed_experts") is not None:
                return f"{exp_prefix}.routed_experts.{param}", None
            return f"{exp_prefix}.{param}", None
    parent, _, part = leaf.name.rpartition(".")
    for group, stacked, parts in (("linear_attn", "in_proj_ba", ("in_proj_b", "in_proj_a")),
                                  ("ple", "kv_proj", ("key_proj", "value_proj"))):
        if (parent == group or parent.endswith("." + group)) and part in parts:
            if group == "ple":
                parent_mod = _get_submodule_or_none(model, parent)
                if parent_mod is None or getattr(parent_mod, stacked, None) is None:
                    return dest, None
            return f"{parent}.{stacked}.weight", parts.index(part)
    # Unquantized stacked attention/MLP projections (e.g. BF16 MTP self_attn and shared_expert).
    if model is not None:
        if (parent == "self_attn" or parent.endswith(".self_attn")) and part in ("q_proj", "k_proj", "v_proj"):
            attn = _get_submodule_or_none(model, parent)
            if attn is not None and getattr(attn, "qkv_proj", None) is not None:
                if getattr(attn, "fuse_indexer_projection", False):
                    return f"{parent}.qkv_proj.weight", ("q_proj", "k_proj", "v_proj").index(part)
                return f"{parent}.qkv_proj.weight", {"q_proj": "q", "k_proj": "k", "v_proj": "v"}[part]
        if part == "index_qk_proj" and parent.endswith(".indexer"):
            attn_path = parent.removesuffix(".indexer")
            attn = _get_submodule_or_none(model, attn_path)
            if attn is not None and getattr(attn, "fuse_indexer_projection", False):
                return f"{attn_path}.qkv_proj.weight", 3
        if (part in ("gate_proj", "up_proj")
                and (parent in ("shared_expert", "mlp") or parent.endswith((".shared_expert", ".mlp")))):
            parent_mod = _get_submodule_or_none(model, parent)
            if parent_mod is not None and getattr(parent_mod, "gate_up_proj", None) is not None:
                return f"{parent}.gate_up_proj.weight", ("gate_proj", "up_proj").index(part)
    return dest, None


def record_raw_weights(cfg, raw_keys, loaded, *, model=None):
    """Credit a raw key only if supplied, in loaded, and (for stacked shards) in loaded_shard_ids."""
    for key in raw_keys:
        leaf = cfg._raw_leaves[split_tensor_key(key)[0]]
        require(leaf.quant_format in (None, "fp16", "bf16") and not leaf.is_ring_embedding and not leaf.is_ple_sidecar,
                f"not a raw weight {key}")
        dest, shard = _raw_destination(cfg, key, leaf, model=model)
        require(key in leaf.stored_tensors and dest in loaded, f"missing raw write {key} -> {dest}")
        if shard is not None:
            mod_name, _, param_name = dest.rpartition(".")
            loaded_shards = model.get_submodule(mod_name).loaded_shard_ids.get(param_name, ()) if model is not None else ()
            require(shard in loaded_shards, f"missing raw shard {key} -> {dest}[{shard}]")
        cfg.record_write(key, dest, shard)


def _allocate_host_ram_embedding(embed, *, copy=False, pin=False):
    """Allocate/move embed_tokens storage on CPU (optionally pinned) without binding UVA or running canary."""
    param = embed.weight
    require(not param.is_meta, "host_ram embed_tokens does not support meta storage")
    qm = getattr(embed, "quant_method", None)
    if qm is not None and getattr(qm, "requires_device_loading", False):
        embed.quant_method = shallow_copy(qm)
        embed.quant_method.requires_device_loading = False
    want_pin = bool(pin)
    if not (param.device.type == "cpu" and param.is_contiguous() and param.is_pinned() == want_pin):
        host = torch.empty(param.shape, dtype=param.dtype, device="cpu", pin_memory=want_pin)
        if copy:
            host.copy_(param.data)
        param.data = host
        ops.invalidate_host_ram_uva_view(embed)
    if hasattr(embed, "use_fused_embedding"):
        embed.use_fused_embedding = False


def _host_ram_embedding(embed, *, copy=True, target_device=None, device_provider=None, topology=None):
    """Finalize post-load Host-RAM embedding: ensure pinned CPU storage, run definitive UVA bind + canary
    on the explicit execution device, freeze binding, and install the runtime forward."""
    param = embed.weight
    require(not param.is_meta, "host_ram embed_tokens does not support meta storage")
    exec_dev = torch.device(param.device if target_device is None else target_device)
    require(exec_dev.type in ("cpu", "cuda"), "host_ram embed_tokens requires cpu or cuda execution device")
    if exec_dev.type == "cuda" and exec_dev.index is None and torch.cuda.is_available():
        exec_dev = torch.device("cuda", torch.cuda.current_device())
    want_pin = exec_dev.type == "cuda"
    _allocate_host_ram_embedding(embed, copy=copy, pin=want_pin)
    ops.register_custom_ops()
    if exec_dev.type == "cuda":
        # Unconditionally bind, canary-verify loaded weights, and freeze (no pin-state early return).
        ops.invalidate_host_ram_uva_view(embed)
        ops.ensure_host_ram_uva_view(embed, embed.weight, exec_dev, freeze=True,
                                     **({} if topology is None else {"topology": topology}))

    def forward(input_ids):
        w = embed.weight
        require(not w.is_meta and w.device.type == "cpu", "host_ram embed_tokens weight moved off CPU")
        dest = torch.device(embed._pqx_exec_device_fn() if embed._pqx_exec_device_fn is not None
                            else embed._pqx_host_ram_target)
        require(dest.type in ("cpu", "cuda"), "host_ram embed_tokens invalid execution device")
        if dest.type == "cpu":
            return F.embedding(input_ids, w)
        if dest.index is None and torch.cuda.is_available():
            dest = torch.device("cuda", torch.cuda.current_device())
        if input_ids.device.type == "cuda":
            require(input_ids.device == dest, "host_ram embed_tokens input_ids device mismatch")
            return ops.host_ram_embedding_forward(input_ids, w, owner=embed)
        if torch.compiler.is_compiling() or ops._capturing_device(dest):
            raise RuntimeError(
                "host_ram embed_tokens refuses CPU input_ids during CUDA/HIP graph capture or torch.compile"
            )
        require(input_ids.device.type == "cpu",
                f"host_ram embed_tokens unsupported input_ids device {input_ids.device}")
        return ops.host_ram_embedding_forward(input_ids.to(dest), w, owner=embed)

    embed._pqx_host_ram_target = exec_dev
    embed._pqx_exec_device_fn = device_provider
    embed.forward = forward


def _is_qwen4_mtp_speculative(spec_cfg) -> bool:
    if spec_cfg is None:
        return False
    method = getattr(spec_cfg, "method", None)
    if method in ("mtp", "qwen4_exp_mtp"):
        return True
    draft_mc = getattr(spec_cfg, "draft_model_config", None)
    draft_hf = getattr(draft_mc, "hf_config", None)
    if getattr(draft_hf, "model_type", None) == "qwen4_exp_mtp":
        return True
    archs = getattr(draft_hf, "architectures", None) or ()
    return "Qwen4ExpMTP" in archs


def _same_checkpoint_dir(target_model, draft_model) -> bool:
    if not draft_model:
        return True
    try:
        return Path(target_model).resolve() == Path(draft_model).resolve()
    except OSError:
        return str(target_model) == str(draft_model)


def _estimate_kv_bytes(vllm_config, topology, *, pre_load_free: int | None = None) -> int | None:
    """Return explicit kv_cache_memory_bytes, or estimate Qwen4 KV + unrequested utilization reserve when
    cache_config supplies gpu_memory_utilization. Returns None if cache_config is absent."""
    cache_cfg = getattr(vllm_config, "cache_config", None)
    if cache_cfg is None:
        return None
    raw_kv = getattr(cache_cfg, "kv_cache_memory_bytes", None)
    if type(raw_kv) is int and raw_kv > 0:
        return raw_kv
    util = getattr(cache_cfg, "gpu_memory_utilization", None)
    if not isinstance(util, (int, float)) or isinstance(util, bool) or not (0.0 < util <= 1.0):
        return None
    mc = getattr(vllm_config, "model_config", None)
    text_cfg = getattr(mc, "hf_text_config", None)
    min_kv = 1 << 30
    if text_cfg is not None:
        types = _get(text_cfg, "layer_types")
        if isinstance(types, (list, tuple)) and types:
            full = types.count("full_attention")
            if _is_qwen4_mtp_speculative(getattr(vllm_config, "speculative_config", None)):
                mtp_layers = _get(text_cfg, "mtp_num_hidden_layers", 1)
                if type(mtp_layers) is int and mtp_layers > 0:
                    full += mtp_layers
            linear = types.count("linear_attention")
            kv_heads = _get(text_cfg, "num_key_value_heads")
            head_dim = _get(text_cfg, "head_dim")
            lk_heads = _get(text_cfg, "linear_num_key_heads")
            lv_heads = _get(text_cfg, "linear_num_value_heads")
            lk_dim = _get(text_cfg, "linear_key_head_dim")
            lv_dim = _get(text_cfg, "linear_value_head_dim")
            conv_dim = _get(text_cfg, "linear_conv_kernel_dim")
            ngram_size = _get(text_cfg, "ngram_size")
            hc_count = _get(text_cfg, "hc_count")
            hidden_size = _get(text_cfg, "hidden_size")
            ple_ids = _get(text_cfg, "ple_layer_ids")
            ple_conv_k = _get(text_cfg, "ple_conv_kernel_size")
            fields = (kv_heads, head_dim, lk_heads, lv_heads, lk_dim, lv_dim, conv_dim,
                      ngram_size, hc_count, hidden_size, ple_conv_k)
            if all(type(v) is int and v > 0 for v in fields) and isinstance(ple_ids, (list, tuple)):
                raw_len = getattr(mc, "max_model_len", None)
                seq_len = min(raw_len if type(raw_len) is int and raw_len > 0 else 2048, 4096)
                sched_cfg = getattr(vllm_config, "scheduler_config", None)
                raw_seqs = getattr(sched_cfg, "max_num_seqs", None)
                seqs = min(raw_seqs if type(raw_seqs) is int and raw_seqs > 0 else 1, 4)
                qsa = seqs * seq_len * full * kv_heads * head_dim * 4
                values = lv_heads * lv_dim
                conv = (conv_dim - 1) * (2 * lk_heads * lk_dim + values) * 2
                gdn = seqs * linear * (values * lk_dim * 4 + conv)
                width = ngram_size * hc_count * hidden_size
                ple_conv = seqs * len(ple_ids) * (ple_conv_k - 1) * width * 2
                min_kv = max(min_kv, 4 * (qsa + gdn + ple_conv))
    total = topology.device_total_bytes
    if type(total) is int and total > 0:
        requested = int(util * total)
        baseline = (max(pre_load_free, topology.device_free_bytes)
                    if type(pre_load_free) is int and pre_load_free > 0 else total)
        unreserved = max(0, min(baseline, total) - requested)
    else:
        unreserved = 0
    return min_kv + unreserved


def _ensure_qwen4_checkpoint_loaded(cfg, root, mc):
    text_cfg = getattr(mc, "hf_text_config", None)
    if cfg.checkpoint is None:
        for group in build_gdn_auxiliary_groups(text_cfg):
            existing = spec._AUXILIARY_GROUPS.get(group.owner)
            if existing is not None:
                require(existing == group, f"conflicting auxiliary group {group.owner}")
            elif group.owner in cfg._auxiliary_groups:
                require(cfg._auxiliary_groups[group.owner] == group, f"conflicting {group.owner}")
            else:
                cfg.add_auxiliary_group(group)
        if cfg._sidecar_override is None:
            cfg.set_sidecar_binding(resolve_ple_sidecar_binding)
        cfg.maybe_update_config(str(root), hf_config=getattr(mc, "hf_config", None))
    return text_cfg


def _prepare_native_qwen4_config(cfg, root, mc, *, speculative_config=None) -> int:
    """Ensure a strict-native pqx-1.0 Qwen4 checkpoint is validated with GDN groups, exclusions and HC stacks.
    Returns exact active mtp.* byte size when MTP speculative decoding is enabled on this checkpoint, else 0."""
    text_cfg = _ensure_qwen4_checkpoint_loaded(cfg, root, mc)
    require(all(g.owner in cfg._raw_leaves for g in build_gdn_auxiliary_groups(text_cfg)),
            "missing GDN auxiliary owner in checkpoint")
    mtp_active = sorted(name for name in cfg.checkpoint.leaves
                        if in_component(name, "mtp") and name not in cfg._excluded_leaves)
    mtp_bytes = 0
    if _is_qwen4_mtp_speculative(speculative_config):
        draft_mc = getattr(speculative_config, "draft_model_config", None)
        if _same_checkpoint_dir(root, getattr(draft_mc, "model", None)):
            require(bool(mtp_active),
                    "MTP speculative decoding requested, but checkpoint has no active mtp.* weights")
            mtp_bytes = sum(desc["n_bytes"]
                            for name in mtp_active
                            for desc in cfg.checkpoint.leaves[name].stored_tensors.values())
            # Target model drops mtp.* tensors; PqxQwen4ExpMTP owns and verifies every mtp.* leaf.
            cfg.exclude_leaves(mtp_active, reason="mtp_loaded_by_draft")
        elif mtp_active:
            cfg.exclude_leaves(mtp_active, reason="mtp_excluded")
    elif mtp_active:
        # MTP speculative decoding is disabled; drop mtp.* leaves for 0 B overhead.
        cfg.exclude_leaves(mtp_active, reason="mtp_excluded")
    mm = getattr(mc, "multimodal_config", None)
    visual_active = [name for name in cfg.checkpoint.leaves
                     if (in_component(name, "visual") or in_component(name, "model.visual"))
                     and name not in cfg._excluded_leaves]
    if mm is not None:
        if mm.language_model_only:
            if visual_active:
                cfg.exclude_leaves(sorted(visual_active), reason="language_model_only")
        else:
            require(bool(visual_active), "checkpoint has no vision weights; pass --language-model-only")
    if getattr(cfg, "_vllm_mappers", None) or cfg._raw_leaves[EMBED].name != EMBED:
        register_hc_stacked_raw(cfg)
    return mtp_bytes


def _prepare_draft_qwen4_config(draft_cfg, draft_mc, *, mtp_start_layer_idx, num_mtp_layers, mtp_prefix="mtp"):
    """Scope a draft PqxConfig to active mtp.* leaves and remap mtp.layers.{i} -> {mtp_prefix}.layers.{start+i}."""
    _ensure_qwen4_checkpoint_loaded(draft_cfg, Path(draft_mc.model), draft_mc)
    mtp_active = sorted(
        name for name in draft_cfg.checkpoint.leaves
        if in_component(name, "mtp") and name not in draft_cfg._excluded_leaves
    )
    require(bool(mtp_active),
            "MTP speculative decoding requested, but checkpoint has no active mtp.* weights")
    non_mtp = sorted(
        name for name in draft_cfg.checkpoint.leaves
        if not in_component(name, "mtp") and name not in draft_cfg._excluded_leaves
    )
    if non_mtp:
        draft_cfg.exclude_leaves(non_mtp, reason="non_mtp_excluded", drop_sidecars=True)
    from vllm.model_executor.models.utils import WeightsMapper

    pre_map = {
        f"mtp.layers.{i}.": f"{mtp_prefix}.layers.{mtp_start_layer_idx + i}."
        for i in reversed(range(num_mtp_layers))
    }
    if mtp_prefix != "mtp":
        pre_map["mtp."] = f"{mtp_prefix}."
    if pre_map:
        draft_cfg.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix=pre_map))


@contextmanager
def _install_pqx_draft_config(backend, *, mtp_prefix, capture):
    from .config import PqxConfig

    mtp_mod = _qwen4_mtp_module(backend)
    thread = get_ident()
    with _CONSTRUCTION:
        orig = mtp_mod._make_draft_vllm_config

        def wrapped(vllm_config, mtp_start_layer_idx, num_mtp_layers):
            draft_vllm_config = orig(vllm_config, mtp_start_layer_idx, num_mtp_layers)
            if get_ident() == thread:
                draft_cfg = draft_vllm_config.quant_config
                if isinstance(draft_cfg, PqxConfig):
                    pc = vllm_config.parallel_config
                    require(getattr(vllm_config, "lora_config", None) is None, "Qwen4 MTP excludes LoRA")
                    require(pc.pipeline_parallel_size == 1 and not pc.enable_expert_parallel
                            and not pc.use_sequence_parallel_moe,
                            "Qwen4 MTP requires PP=1 EP=1 and no SP")
                    _prepare_draft_qwen4_config(
                        draft_cfg,
                        draft_vllm_config.model_config,
                        mtp_start_layer_idx=mtp_start_layer_idx,
                        num_mtp_layers=num_mtp_layers,
                        mtp_prefix=mtp_prefix,
                    )
                    capture["cfg"] = draft_cfg
                    capture["start"] = mtp_start_layer_idx
                    capture["num_layers"] = num_mtp_layers
            return draft_vllm_config

        mtp_mod._make_draft_vllm_config = wrapped
        try:
            yield
        finally:
            mtp_mod._make_draft_vllm_config = orig


def _planned_modes(plan, embed_mode, ple_mode, ple_source):
    """Translate the two in-memory assignments before either table is allocated."""
    for a in plan.assignments:
        if a.kind not in ("embed_tokens", "ngram_embedding"):
            continue
        resident = a.tier_id == "device"
        require(resident or (a.tier_id == "pinned_host" and a.gather_mode == "uva_zero_copy"),
                f"{a.name}: Qwen4 placement plan requires device or pinned_host UVA")
        if a.kind == "embed_tokens":
            embed_mode = "resident" if resident else "host_ram"
        else:
            ple_mode, ple_source = ("resident", "device") if resident else ("streaming", "pinned_ram")
    return embed_mode, ple_mode, ple_source


class _PqxQwen4Model:
    _pqx_backend = None  # "amd" or "nvidia", set by build_qwen4_model_classes.

    def __init__(self, *, vllm_config, prefix=""):
        cfg = vllm_config.quant_config
        if not _has_ple_sidecar(cfg):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        pc, mc = vllm_config.parallel_config, vllm_config.model_config
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        require(getattr(vllm_config, "lora_config", None) is None, "resident PLE excludes LoRA")
        require(spec_cfg is None or _is_qwen4_mtp_speculative(spec_cfg),
                "resident PLE supports only Qwen4 MTP speculative decoding")
        require(pc.pipeline_parallel_size == 1 and not pc.enable_expert_parallel
                and not pc.use_sequence_parallel_moe, "resident PLE requires PP=1 EP=1 and no SP")
        # Parse and freeze policy at startup so env drift cannot bypass graph checks or mutate storage mid-load.
        allow = parse_allow_cudagraph(os.environ.get(ALLOW_CUDAGRAPH_ENV))
        ple_mode = parse_ple_mode(os.environ.get(PLE_MODE_ENV))
        embed_mode = parse_embed_mode(os.environ.get(EMBED_MODE_ENV))
        require(embed_mode not in ("nvme", "rdma"), f"{EMBED_MODE_ENV}={embed_mode} is not available for Qwen4")
        ple_source = parse_ple_source(os.environ.get(PLE_SOURCE_ENV))
        plan = getattr(vllm_config, "_pqx_placement_plan", getattr(cfg, "_pqx_placement_plan", None))
        if plan is not None:
            self._pqx_placement_plan = plan
            embed_mode, ple_mode, ple_source = _planned_modes(plan, embed_mode, ple_mode, ple_source)
        check_ple_source(ple_mode, ple_source)
        parse_rdma_sha256(os.environ.get(RDMA_SHA256_ENV))  # Validated here; topology detection reads it again.
        exec_dev = torch.get_default_device()
        pre_topo = (detect_host_topology(device=exec_dev)
                    if exec_dev.type == "cuda" and torch.cuda.is_available() else None)
        if not mc.enforce_eager:
            require(allow, f"{ALLOW_CUDAGRAPH_ENV}=0 requires enforce_eager")
            require(ple_source not in ("file", "rdma"),
                    f"{PLE_SOURCE_ENV}={ple_source} streams PLE, which cannot run under CUDA graphs; set enforce_eager")
            if ple_mode == "streaming" or ple_source == "pinned_ram":
                require(pre_topo is None or pre_topo.is_uma is False,
                        f"{PLE_MODE_ENV}={ple_mode} ({PLE_SOURCE_ENV}={ple_source}) cannot run under CUDA graphs "
                        "on unified/unknown memory; set enforce_eager")
        root = Path(mc.model)
        mtp_bytes = _prepare_native_qwen4_config(cfg, root, mc, speculative_config=spec_cfg)
        path = root / SIDECAR_NGRAM
        layout = read_and_validate_ple_companions(path, mc.hf_text_config)
        if cfg.release is not None:
            cfg.release.require_same(SIDECAR_NGRAM, layout.file_id)
        token_leaf = cfg._raw_leaves[EMBED]
        pre_embed_decision = None
        if embed_mode == "host_ram":
            require(exec_dev.type in ("cpu", "cuda"),
                    "host_ram embed_tokens requires cpu or cuda execution device; meta unsupported")
            pre_topo = pre_topo or detect_host_topology(device=exec_dev)
            pre_embed_decision = select_embed_placement(pre_topo, embed_bytes=0, mode=embed_mode,
                                                        is_ring_embedding=token_leaf.is_ring_embedding)
        pre_load_free = None if pre_topo is None else pre_topo.device_free_bytes
        with install_pqx_ple_embedding(cfg, layout, tp_size=pc.tensor_parallel_size,
                                       host_ram_embed=(embed_mode == "host_ram"), backend=self._pqx_backend):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._pqx_source = (cfg, path, vllm_config, bool(mc.enforce_eager),
                            allow, ple_mode, embed_mode, pre_embed_decision, ple_source, pre_load_free, mtp_bytes)

    def load_weights(self, weights):
        if not hasattr(self, "_pqx_source"):
            return super().load_weights(weights)
        (cfg, path, vllm_config, eager, allow, ple_mode, embed_mode,
         pre_embed_decision, ple_source, pre_load_free, mtp_bytes) = self._pqx_source
        override_ple = getattr(self, "_pqx_ple_mode", None)
        if override_ple is not None:
            ple_mode = parse_ple_mode(override_ple)
            if not eager:
                require(allow, f"{ALLOW_CUDAGRAPH_ENV}=0 requires enforce_eager")
        register_hc_stacked_raw(cfg)
        owner = cfg._raw_leaves[PLE_SIDECAR_OWNER].name
        parent = self.get_submodule(owner.rsplit(".", 1)[0])
        table = parent.ngram_embedding
        require(isinstance(table, PqxPleRingEmbedding), "PLE constructor was bypassed")
        require(not table._bound, "duplicate PLE load")
        cfg.verify_complete_consumption()
        raw_keys = []

        def active():
            for key, tensor in weights:
                if key in cfg.checkpoint.pad_tensors:
                    continue
                name, _ = split_tensor_key(key)
                leaf = cfg._raw_leaves.get(name)
                require(leaf is not None and key in leaf.stored_tensors and not leaf.is_ple_sidecar,
                        f"unexpected indexed key {key}")
                if leaf.name in cfg._excluded_leaves:
                    continue
                if leaf.quant_format in (None, "fp16", "bf16") and not leaf.is_ring_embedding:
                    raw_keys.append(key)
                yield key, tensor

        token = cfg._raw_leaves[EMBED]
        embed = self.get_submodule(token.name)
        ring_embed = token.is_ring_embedding
        embed_bytes = 0 if ring_embed else embed.weight.numel() * embed.weight.element_size()
        injected_topo = getattr(self, "_pqx_ple_topology", None)
        plan = getattr(self, "_pqx_placement_plan", None)
        if plan is not None:
            embed_mode, ple_mode, ple_source = _planned_modes(plan, embed_mode, ple_mode, ple_source)
            snapshot = injected_topo or detect_host_topology(device=table.weight.device)
            self._pqx_activations = resolve_tier_plan_activations(plan, snapshot, device=table.weight.device)
            for a in self._pqx_activations.values():
                if a.table_kind in ("embed_tokens", "ngram_embedding"):
                    require(a.runtime_backend in ("resident_device", "native_uva", "triton_uva"),
                            f"{a.table_name}: cannot activate Qwen4 placement: {a.reason}")
            if embed_mode == "host_ram" and pre_embed_decision is None:
                pre_embed_decision = select_embed_placement(snapshot, embed_bytes=embed_bytes, mode=embed_mode,
                                                           is_ring_embedding=ring_embed)
        embed_decision = None
        if embed_mode == "host_ram":
            if injected_topo is not None:
                embed_decision = select_embed_placement(injected_topo, embed_bytes=embed_bytes, body_bytes=mtp_bytes,
                                                        mode=embed_mode, is_ring_embedding=ring_embed)
            else:
                embed_decision = replace(pre_embed_decision, weight_bytes=embed_bytes)
            _allocate_host_ram_embedding(
                embed, copy=False, pin=(table.weight.device.type == "cuda" and torch.cuda.is_available()),
            )
        # Load body shards first so post-body device headroom is measured before selecting PLE placement.
        loaded = super().load_weights(active())
        record_raw_weights(cfg, raw_keys, loaded, model=self)
        topology = injected_topo or detect_host_topology(device=table.weight.device)
        kv_bytes = getattr(self, "_pqx_ple_kv_bytes", None)
        if kv_bytes is None:
            effective_pre_free = (getattr(self, "_pqx_pre_load_free", None)
                                  if injected_topo is not None else pre_load_free)
            kv_bytes = _estimate_kv_bytes(vllm_config, topology, pre_load_free=effective_pre_free)
        ple_bytes = table.spec.rows * table.layout.row_bytes
        if embed_decision is None:
            decision = select_ple_placement(topology, ple_bytes=ple_bytes, body_bytes=mtp_bytes, kv_bytes=kv_bytes,
                                            row_bytes=table.layout.row_bytes, mode=ple_mode,
                                            ple_source=ple_source)
            # When PLE already streams on discrete VRAM, reserve extra activation/workspace margin so 16 GB cards
            # offload embed_tokens cleanly before KV cache profiling.
            embed_margin = 2 << 30 if (topology.is_uma is False and decision.mode == "streaming") else 1 << 30
            embed_decision = select_embed_placement(topology, embed_bytes=embed_bytes, kv_bytes=kv_bytes,
                                                    body_bytes=mtp_bytes + (ple_bytes if decision.mode == "resident"
                                                                            else 0),
                                                    safety_margin_bytes=embed_margin, mode=embed_mode,
                                                    is_ring_embedding=ring_embed, already_resident=True)
            if embed_decision.mode == "host_ram":
                ple_topology = replace(topology,
                                       device_free_bytes=topology.device_free_bytes + embed_bytes,
                                       host_free_bytes=max(0, topology.host_free_bytes - embed_bytes))
                decision = select_ple_placement(ple_topology, ple_bytes=ple_bytes, body_bytes=mtp_bytes,
                                                kv_bytes=kv_bytes, row_bytes=table.layout.row_bytes, mode=ple_mode,
                                                ple_source=ple_source)
        else:
            ple_topology = (replace(topology, host_free_bytes=max(0, topology.host_free_bytes - embed_bytes))
                            if injected_topo is not None else topology)
            decision = select_ple_placement(ple_topology, ple_bytes=ple_bytes, body_bytes=mtp_bytes, kv_bytes=kv_bytes,
                                            row_bytes=table.layout.row_bytes, mode=ple_mode,
                                            ple_source=ple_source)
        ple_uva_graph_ok = (
            decision.mode == "streaming"
            and decision.active_transport == "pinned_host"
            and topology.is_uma is False
            and table.head_bias.device.type == "cuda"
        )
        require(eager or (allow and (decision.mode == "resident" or ple_uva_graph_ok)
                          and embed_decision.mode in ("resident", "host_ram")),
                f"CUDA graph capture needs resident PLE or discrete pinned_host UVA PLE "
                f"(embed_tokens may be resident or host_ram UVA), not "
                f"{decision.mode}/{decision.active_transport} PLE and {embed_decision.mode} embed_tokens "
                f"({decision.reason}; {embed_decision.reason}); set enforce_eager")
        if embed_decision.mode == "host_ram":
            moved_from_gpu = embed.weight.device.type == "cuda"
            _host_ram_embedding(embed, copy=True, target_device=table.head_bias.device,
                                device_provider=lambda: table.head_bias.device, topology=topology)
            self._pqx_host_embed_owner = token.name
            require(embed.weight.device.type == "cpu", "host_ram embed_tokens weight moved off CPU")
            if moved_from_gpu and torch.cuda.is_available():
                torch.cuda.empty_cache()
        bind = table.bind_streaming_sidecar if decision.mode == "streaming" else table.load_from_sidecar
        extra = dict(placement=decision, release_sha256=cfg.release and cfg.release.digest(SIDECAR_NGRAM)) if decision.mode == "streaming" else {}
        bind(path, config=cfg, mapped_owner=owner, ple_embedding=parent, **extra)
        if decision.active_transport != table.active_transport:
            decision = replace(decision, active_transport=table.active_transport)
        require(eager or (allow and table.supports_cuda_graph),
                f"CUDA graph capture needs resident PLE or discrete pinned_host UVA PLE; "
                f"resolved transport {table.active_transport!r} requires enforce_eager")
        self._pqx_ple_owner, self._pqx_ple_decision = owner.rsplit(".", 1)[0], decision
        self._pqx_embed_decision = embed_decision
        cfg.verify_complete_consumption(self, require_writes=True)
        return loaded

    @property
    def _pqx_ple_parent(self):
        return self.get_submodule(self._pqx_ple_owner)  # Not an attribute: no second state_dict path.

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, *, input_ids_cpu=None,
                query_start_loc_cpu=None, ngram_context_cpu=None, **kwargs):
        parent = self._pqx_ple_parent if hasattr(self, "_pqx_ple_owner") else None
        qsl, context = kwargs.get("query_start_loc"), kwargs.get("ngram_context")
        cpu_args = (input_ids_cpu, query_start_loc_cpu, ngram_context_cpu)
        cpu = None if all(x is None for x in cpu_args) else cpu_args
        streaming = parent is not None and parent.ngram_embedding.supports_prefetch
        if not streaming or any(x is None for x in (input_ids, qsl, context)):
            if cpu is not None:
                _validate_step_tuple((input_ids, qsl, context), cpu)
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        (step_ids, step_qsl, step_ctx), use_cpu = _validate_step_tuple((input_ids, qsl, context), cpu)
        exec_dev = parent.ngram_embedding.head_bias.device
        # Start the step's gather before staging, embed_tokens and layers.0. The upstream layers[1] hook is then a no-op.
        try:
            parent.start_prefetch(input_ids, qsl, context, cpu=cpu)
            parent._step_prefetched = True
            if use_cpu and exec_dev.type != "cpu":
                forward_ids = step_ids.to(exec_dev, non_blocking=step_ids.is_pinned())
                forward_kwargs = dict(kwargs,
                                      query_start_loc=step_qsl.to(exec_dev, non_blocking=step_qsl.is_pinned()),
                                      ngram_context=step_ctx.to(exec_dev, non_blocking=step_ctx.is_pinned()))
            elif use_cpu:
                forward_ids = step_ids
                forward_kwargs = dict(kwargs, query_start_loc=step_qsl, ngram_context=step_ctx)
            else:
                forward_ids, forward_kwargs = input_ids, kwargs
            return super().forward(forward_ids, positions, intermediate_tensors, inputs_embeds, **forward_kwargs)
        finally:
            parent._step_prefetched = False
            parent.ngram_embedding.abort_prefetch()

    def close(self):
        if hasattr(self, "_pqx_host_embed_owner"):
            ops.invalidate_host_ram_uva_view(self.get_submodule(self._pqx_host_embed_owner), allow_frozen=True)
        if hasattr(self, "_pqx_ple_owner"):
            self._pqx_ple_parent.ngram_embedding.close()


class _PqxQwen4MTP:
    _pqx_backend = None  # "amd" or "nvidia", set by _build_qwen4_mtp_class_for_backend.

    def __init__(self, *, vllm_config, prefix=""):
        mtp_prefix = f"{prefix}.mtp" if prefix else "mtp"
        capture = {}
        with _install_pqx_draft_config(self._pqx_backend, mtp_prefix=mtp_prefix, capture=capture):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        draft_cfg = capture.get("cfg")
        if draft_cfg is None:
            return
        from vllm.model_executor.models.utils import WeightsMapper

        self.quant_config = draft_cfg
        start, num_layers = capture["start"], capture["num_layers"]
        post_map = {
            **{
                f"{mtp_prefix}.layers.{start + i}.": f"model.layers.{i}."
                for i in range(num_layers)
            },
            f"{mtp_prefix}.": "model.",
        }
        draft_cfg.apply_vllm_mapper(WeightsMapper(orig_to_new_prefix=post_map))
        register_hc_stacked_raw(draft_cfg)
        self._pqx_draft_cfg = draft_cfg

    def load_weights(self, weights):
        cfg = getattr(self, "_pqx_draft_cfg", None)
        if cfg is None:
            return super().load_weights(weights)
        register_hc_stacked_raw(cfg)
        cfg.verify_complete_consumption()
        raw_keys = []

        def active():
            for key, tensor in weights:
                if key in cfg.checkpoint.pad_tensors:
                    continue
                name, _ = split_tensor_key(key)
                leaf = cfg._raw_leaves.get(name)
                require(leaf is not None and key in leaf.stored_tensors and not leaf.is_ple_sidecar,
                        f"unexpected indexed key {key}")
                if leaf.name in cfg._excluded_leaves:
                    continue
                if leaf.quant_format in (None, "fp16", "bf16") and not leaf.is_ring_embedding:
                    raw_keys.append(key)
                yield key, tensor

        # Map validated extension keys (e.g. .ext.trellis -> .urtq1_trellis) while keys are still in raw
        # checkpoint namespace (mtp.*), before super().load_weights rewrites mtp.* -> model.*.
        mapped_weights = cfg.get_checkpoint_weight_mapper().apply(active())
        loaded = super().load_weights(mapped_weights)
        record_raw_weights(cfg, raw_keys, loaded, model=self)
        cfg.verify_complete_consumption(self, require_writes=True)
        return loaded


def build_qwen4_model_classes():
    return _build_qwen4_model_classes_for_backend(_qwen4_backend())


def build_qwen4_mtp_class():
    return _build_qwen4_mtp_class_for_backend(_qwen4_backend())


@cache
def _build_qwen4_model_classes_for_backend(backend):
    model, _ = _qwen4_modules(backend)

    class PqxQwen4ExpForCausalLM(_PqxQwen4Model, model.Qwen4ExpForCausalLM):
        _pqx_backend = backend

    @model.MULTIMODAL_REGISTRY.register_processor(
        model.Qwen3VLMultiModalProcessor,
        info=model.Qwen4ExpProcessingInfo,
        dummy_inputs=model.Qwen3VLDummyInputsBuilder,
    )
    class PqxQwen4ExpForConditionalGeneration(_PqxQwen4Model, model.Qwen4ExpForConditionalGeneration):
        _pqx_backend = backend

    return PqxQwen4ExpForConditionalGeneration, PqxQwen4ExpForCausalLM


@cache
def _build_qwen4_mtp_class_for_backend(backend):
    mtp = _qwen4_mtp_module(backend)

    class PqxQwen4ExpMTP(_PqxQwen4MTP, mtp.Qwen4ExpMTP):
        _pqx_backend = backend

    return PqxQwen4ExpMTP


def _clear_qwen4_caches():
    _build_qwen4_model_classes_for_backend.cache_clear()
    _build_qwen4_mtp_class_for_backend.cache_clear()


build_qwen4_model_classes.cache_clear = _clear_qwen4_caches
build_qwen4_mtp_class.cache_clear = _build_qwen4_mtp_class_for_backend.cache_clear


def __getattr__(name):
    if name in ("PqxQwen4ExpForConditionalGeneration", "PqxQwen4ExpForCausalLM"):
        return next(cls for cls in build_qwen4_model_classes() if cls.__name__ == name)
    if name == "PqxQwen4ExpMTP":
        return build_qwen4_mtp_class()
    raise AttributeError(name)
