"""Resolve individual checkpoint leaves before vLLM stacks their weights."""

import bisect
import dataclasses
import inspect
import logging
import math
import os
import re
import weakref
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import torch
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from . import mxl1, ops, ring
from ._runtime import require_abi2
from .delegate import NativeDelegationRegistry, _stock_config, declared_activation_bits
from .grouped_linear import PqxGroupedLinearMethod, group_leaves, is_grouped_linear
from .linear import PqxLinearMethod
from .native_dispatch import detect_hardware_profile, plan_native_dispatch
from .release import LOAD_FORMAT, RELEASE_ENV, Release
from .tiering import (EMBED_MODE_ENV, NVME_ROOT_ENV, EmbedPlacementDecision, detect_host_topology,
                      parse_embed_mode, select_embed_placement, storage_of)
from .spec import (component_names, in_component, load_and_validate_checkpoint, mapped_tensor_key,
                   register_auxiliary_group, validate_raw_quant_config)
from .spec_ext import (URTQ1_WEIGHT, DEFAULT_ACTIVATION_BITS, LEAF_TRELLIS_FORMATS, MOE_BOUNDARY_TOKENS, MX_FORMATS, MXFP4, MXFP8, MXL1, NATIVE_FORMATS,
                       PAD_TENSOR_PREFIXES, PLE_SIDECAR_OWNER, QUANT_FORMAT_URTQ1, QUANT_METHOD, TORCH_TO_WIRE_DTYPE,
                       extract_leaf_suffix, is_pad_key, require, split_tensor_key)
from .stacked_linear import urtq1_stack_leaves, lookup_stacked_linear


logger = logging.getLogger(__name__)


def _nonempty(value):
    return isinstance(value, str) and value.strip()


def _names(values):
    require(not isinstance(values, str), "expected a collection of names")
    names = tuple(values)
    require(names and all(_nonempty(n) and not set("*?[]").intersection(n) for n in names),
            "expected exact names")
    return names


def _rename_mapper(mapper):
    return mapper.get_rename_mapper() if hasattr(mapper, "get_rename_mapper") else mapper


def _apply_pre_mapper(key, mappers, *, include_substr=False):
    """Apply the WeightsMapper stages of mappers that execute before PQX's own rules."""
    for mapper in mappers:
        for renaming in getattr(mapper, "orig_to_new_renaming", ()):
            key, _ = renaming.rename_source_key(key)
    for mapper in mappers:
        for pattern, new_key in getattr(mapper, "orig_to_new_regex", {}).items():
            if pattern.search(key):
                if new_key is None:
                    return None
                key = pattern.sub(new_key, key)
    if include_substr:
        for mapper in mappers:
            for substr, new_key in getattr(mapper, "orig_to_new_substr", {}).items():
                if substr in key:
                    if new_key is None:
                        return None
                    key = key.replace(substr, new_key, 1)
    return key


class SidecarBinding:
    owner: str
    tensor_keys: frozenset[str]
    name: str = ""

    def __post_init__(self):
        require(_nonempty(self.owner) and isinstance(self.tensor_keys, (set, frozenset)) and self.tensor_keys
                and all(map(_nonempty, self.tensor_keys)), "invalid sidecar owner or keys")
        object.__setattr__(self, "tensor_keys", frozenset(self.tensor_keys))


dataclass(SidecarBinding, frozen=True)
_SIDECAR_BINDINGS = {}


def register_sidecar_binding(name, resolver):
    require(_nonempty(name) and name not in _SIDECAR_BINDINGS and callable(resolver),
            f"invalid or duplicate sidecar binding {name}")
    _SIDECAR_BINDINGS[name] = resolver


def _sidecar_specs_of(ck):
    specs = getattr(ck, "sidecar_specs", None)
    if specs:
        return tuple(specs)
    table = getattr(ck, "sidecar_spec", None)
    return (table,) if table is not None else ()


def _resolve_sidecars(model_dir, ck, explicit):
    """Return the one binding of each n-gram table by owner. A resolver is called once per table and returns None
    for a table it does not bind. explicit is a binding, a resolver or a collection of them."""
    from importlib.metadata import entry_points

    specs = _sidecar_specs_of(ck)
    if not specs:
        return {}
    if explicit is None:
        entries = entry_points(group="vllm_pqx.sidecar_bindings")
        candidates = [*_SIDECAR_BINDINGS.values(), *(entry.load() for entry in entries)]
    else:
        candidates = list(explicit) if isinstance(explicit, (list, tuple, set, frozenset)) else [explicit]
    owners = {table.prefix for table in specs}
    for candidate in candidates:
        require(callable(candidate) or getattr(candidate, "owner", None) in owners,
                f"sidecar binding owner {getattr(candidate, 'owner', None)!r} names no table")
    bindings = {}
    for table in specs:
        owner = table.prefix
        found = [c(model_dir, table) if callable(c) else c if c.owner == owner else None for c in candidates]
        matches = [binding for binding in found if binding is not None]
        require(len(matches) <= 1, f"ambiguous sidecar bindings for {owner}")
        if not matches:
            raise NotImplementedError("PLE sidecar requires an explicit embedding binding")
        binding, = matches
        require(isinstance(binding, SidecarBinding) and binding.owner == owner
                and binding.tensor_keys == ck.leaves[owner].stored_tensors.keys(), f"{owner} sidecar binding mismatch")
        bindings[owner] = binding
    return bindings


def _resolve_sidecar(model_dir, ck, explicit):
    """Single-table compatibility wrapper over _resolve_sidecars. Returns the binding or None."""
    specs = _sidecar_specs_of(ck)
    require(len(specs) <= 1, "expected at most one sidecar table")
    if not specs:
        return None
    try:
        return _resolve_sidecars(model_dir, ck, explicit)[specs[0].prefix]
    except NotImplementedError:
        return None


def _components(layer, prefix, mapping, leaves):
    parent, dot, name = prefix.rpartition(".")
    spec = lookup_stacked_linear(layer)
    if spec is not None:
        names = [parent + dot + part for part in spec.components]
        if prefix in leaves and names != [prefix] and any(n in leaves for n in names):
            require(not any(leaves[n].quant_format == QUANT_FORMAT_URTQ1 for n in (prefix, *names) if n in leaves),
                    f"{prefix} ambiguous fused and split {spec.kind} leaves")
        return names, dict(partition_modes=spec.partition_modes, shard_id_map=spec.shard_id_map,
                           shard_groups=spec.shard_groups)
    if isinstance(layer, linear.QKVParallelLinear):
        kind, parts = "QKV", ("q_proj", "k_proj", "v_proj")
    elif isinstance(layer, linear.MergedColumnParallelLinear):
        defaults = {"gate_up_proj": ("gate_proj", "up_proj"), "w13": ("w1", "w3")}
        kind, parts = "merged", mapping.get(name) or defaults.get(name, (name,))
    else:
        return [prefix], None
    names = [parent + dot + part for part in parts]
    if prefix in leaves and names != [prefix]:
        if any(n in leaves for n in names):
            raise ValueError(f"{prefix} ambiguous fused and split {kind} leaves")
        names = [prefix]
    return names, {}


def _ring_method(layer, leaf, config):
    def descriptor(suffix):
        t = leaf.stored_tensors[leaf.raw_name + "." + suffix]
        return t["shape"], TORCH_TO_WIRE_DTYPE.get(t["dtype"], t["dtype"])

    spec = ring.validate_embed_ring_spec(leaf.name, *descriptor("trellis"), *descriptor("signs"),
                                         layer.embedding_dim, tied=config._tied)
    ops.register_custom_ops()
    return ring.make_ring_embedding_method(
        spec, on_load=lambda k, held: config._record_shard(leaf, k, f"{leaf.name}.{k}", held=held))


def _normalize_cuda_device(dev: torch.device) -> torch.device:
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _resolve_host_ram_exec_device(layer) -> torch.device:
    explicit = getattr(layer, "_pqx_host_ram_exec_device", None)
    if explicit is not None:
        dev = torch.device(explicit)
        if dev.type == "cuda":
            return _normalize_cuda_device(dev)
    cuda_devs = set()
    for name, param in layer.named_parameters(recurse=False):
        if name != "weight" and param.device.type == "cuda":
            cuda_devs.add(param.device)
    for _, buf in layer.named_buffers(recurse=False):
        if buf.device.type == "cuda":
            cuda_devs.add(buf.device)
    if cuda_devs:
        require(len(cuda_devs) == 1, f"host_ram embed_tokens ambiguous layer CUDA devices {sorted(map(str, cuda_devs))}")
        return _normalize_cuda_device(next(iter(cuda_devs)))
    default_dev = torch.get_default_device()
    if default_dev.type == "cuda":
        return _normalize_cuda_device(default_dev)
    if explicit is not None:
        dev = torch.device(explicit)
        require(dev.type == "cpu", f"host_ram embed_tokens unsupported execution device {dev}")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


class _HostRamEmbeddingMethod:
    """Keep an unquantized VocabParallelEmbedding table in pinned Host RAM on discrete GPUs (0 B VRAM),
    gathered directly on CUDA/ROCm via zero-copy UVA (CUDA/HIP-Graph capturable, no CPU-sync fallback)."""

    requires_device_loading = False

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        from vllm.model_executor.utils import set_weight_attrs

        exec_dev = torch.get_default_device()
        require(exec_dev.type in ("cpu", "cuda"),
                "host_ram embed_tokens requires cpu or cuda execution device; meta unsupported")
        want_pin = exec_dev.type == "cuda" and torch.cuda.is_available()
        weight = torch.nn.Parameter(
            torch.empty((sum(output_partition_sizes), input_size_per_partition),
                        dtype=params_dtype, device="cpu", pin_memory=want_pin),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight, extra_weight_attrs)
        layer.register_parameter("weight", weight)
        layer._pqx_host_ram_exec_device = _normalize_cuda_device(exec_dev)
        # Ensure TP>1 always routes through get_masked_input_and_mask + quant_method.embedding
        # rather than passing CPU self.weight to vLLM's fused CUDA vocab_parallel_embedding op.
        if hasattr(layer, "use_fused_embedding"):
            layer.use_fused_embedding = False
        ops.register_custom_ops()

    def process_weights_after_loading(self, layer):
        w = layer.weight
        require(not w.is_meta and w.device.type == "cpu" and w.is_contiguous(),
                "host_ram embed_tokens weight must remain contiguous on CPU")
        if hasattr(layer, "use_fused_embedding"):
            layer.use_fused_embedding = False
        dev = _resolve_host_ram_exec_device(layer)
        if dev.type == "cuda":
            require(torch.cuda.is_available(),
                    f"host_ram embed_tokens execution device {dev} requires CUDA/ROCm")
            if not w.is_pinned():
                pinned = torch.empty(w.shape, dtype=w.dtype, device="cpu", pin_memory=True)
                pinned.copy_(w.data)
                w.data = pinned
            ops.invalidate_host_ram_uva_view(layer)
            ops.ensure_host_ram_uva_view(layer, layer.weight, dev, freeze=True)

    def close(self, layer):
        ops.invalidate_host_ram_uva_view(layer, allow_frozen=True)

    def embedding(self, layer, input_):
        return ops.host_ram_embedding_forward(input_, layer.weight, owner=layer)

    apply = embedding


class _StreamedEmbeddingMethod:
    """Read the embed_tokens rows of each step from the file. No row stays between two steps, so a step can never use old
    ones. In a breakable graph the read runs between the segments: a capture only records it, and each replay reads. A
    full graph is refused. With TP, vLLM passes ids of this rank's vocabulary shard, then masks the other ranks' tokens
    and reduces."""

    requires_device_loading = False

    def __init__(self, table, between_segments=lambda read: read, is_capturing=lambda: False):
        self.table, self.first, self._is_capturing, self._read = table, 0, is_capturing, between_segments(self._read)

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        s = self.table.spec
        require((layer.org_vocab_size, input_size) == (s.rows, s.dim) and params_dtype == torch.bfloat16,
                f"streamed embed_tokens needs a bf16 table of [{layer.org_vocab_size}, {input_size}]")
        weight = torch.nn.Parameter(torch.empty((0, input_size), dtype=params_dtype), requires_grad=False)

        def loader(param, loaded, *args, **kwargs):
            require(tuple(loaded.shape) == (s.rows, s.dim), "streamed embed_tokens shape")

        weight.weight_loader = loader
        layer.register_parameter("weight", weight)
        layer.use_fused_embedding = False  # The fused lookup would read the empty weight.
        self.first = layer.shard_indices.org_vocab_start_index if layer.tp_size > 1 else 0

    def _read(self, ids, out):
        self.table.refuse_capture()  # Before the copy to the host, which a capture cannot contain.
        if self._is_capturing():  # The capture recorded the kernels that write the ids and did not run them: no id exists yet.
            out.zero_()
            return
        allowed = nullcontext
        if ids.is_cuda:
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed as allowed
        with allowed():
            rows = ids.reshape(-1).cpu() + self.first
        # A BF16 row is its own decoded form, so the file bytes go straight to the output.
        self.table.finish(self.table.start(rows), out=out.view(len(rows), -1).view(torch.uint8))

    def embedding(self, layer, input_):
        out = input_.new_empty((*input_.shape, self.table.spec.dim), dtype=torch.bfloat16)
        self._read(input_, out)  # A breakable graph replays this call with the same two addresses.
        return out

    apply = embedding


# Up to this many rows, a read on the calling thread takes no longer than waking the reader pool (measured on GB10, 20 ms
# after the last step, with a busy and with a sleeping caller). No layer runs before embed_tokens to hide the wait.
EMBED_INLINE_ROWS = {"nvme": 4, "rdma": 1}


def _embed_shard(cfg, leaf):
    key, = leaf.stored_tensors
    return cfg.checkpoint.key_files[key]


def _streamed_embedding(cfg, leaf, prefix, mode):
    """embed_tokens from a verified copy of its shard on the storage kind that mode names. Nothing else is accepted."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, eager_break_during_capture

    from .row_tables import OpenTable, RowTable, TableSpec, table_source

    require(cfg.release is not None, f"{EMBED_MODE_ENV}={mode} needs {RELEASE_ENV}")
    (_, desc), = leaf.stored_tensors.items()
    require(desc["dtype"] in ("BF16", "bfloat16") and len(desc["shape"]) == 2, f"{prefix}: {mode} needs one BF16 table")
    name = _embed_shard(cfg, leaf)
    rows, dim = desc["shape"]
    device = torch.get_default_device()
    try:
        import pqx_ext as ext
    except ImportError:
        ext = None  # The reads then use Python threads, which RowTable refuses on a GPU.
    spec, digest = TableSpec(leaf.raw_name, rows, dim, "bf16"), cfg.release.digest(name)
    table = OpenTable(table_source(cfg.release, name, mode), spec, digest, mode)
    try:
        table = RowTable(table, device=device, ext=ext, inline_rows=EMBED_INLINE_ROWS[mode])
        return _StreamedEmbeddingMethod(table, eager_break_during_capture, BreakableCUDAGraphCapture.is_active)
    except BaseException:
        table.close()
        raise


def host_steps_can_run(vllm_config):
    """True when host code can run inside each step: in eager mode, and between the segments of breakable CUDA graphs. A
    full graph has no such place."""
    graphs, mode = vllm_config.compilation_config, vllm_config.compilation_config.cudagraph_mode
    return bool(vllm_config.model_config.enforce_eager or mode is None or mode.name == "NONE"
                or graphs.use_breakable_cudagraph and not mode.has_full_cudagraphs())


def _embed_can_stream(cfg, leaf):
    """What auto needs before it may stream: a pinned release, one BF16 table, and an engine without full CUDA graphs."""
    from vllm.config import get_current_vllm_config

    desc = next(iter(leaf.stored_tensors.values()))
    if cfg.release is None or len(leaf.stored_tensors) != 1 or desc["dtype"] not in ("BF16", "bfloat16"):
        return False
    return host_steps_can_run(get_current_vllm_config())


def _current_tp_size() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
        if type(tp) is int and tp > 1:
            return tp
    except Exception:
        pass
    return 1


def _estimate_auto_embed_kv_bytes(topology) -> int:
    """Estimate KV + unreserved-utilization headroom for non-Qwen4 PQX_EMBED_MODE=auto placement."""
    min_kv = 1 << 30
    cache_cfg = None
    try:
        from vllm.config import get_current_vllm_config

        vllm_cfg = get_current_vllm_config()
        cache_cfg = getattr(vllm_cfg, "cache_config", None)
    except Exception:
        cache_cfg = None
    if cache_cfg is not None:
        raw_kv = getattr(cache_cfg, "kv_cache_memory_bytes", None)
        if type(raw_kv) is int and raw_kv > 0:
            return raw_kv
        util = getattr(cache_cfg, "gpu_memory_utilization", None)
        total = getattr(topology, "device_total_bytes", None)
        if (isinstance(util, (int, float)) and not isinstance(util, bool)
                and 0.0 < util <= 1.0 and type(total) is int and total > 0):
            requested = int(util * total)
            unreserved = max(0, min(topology.device_free_bytes, total) - requested)
            return min_kv + unreserved
    return min_kv


def _make_host_ram_embedding_method():
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

    class PqxHostRamEmbedding(_HostRamEmbeddingMethod, QuantizeMethodBase):
        pass

    return PqxHostRamEmbedding()


class PqxConfig(QuantizationConfig):
    def __init__(self, raw_qcfg):
        super().__init__()
        self.raw_qcfg = raw_qcfg
        self._auxiliary_groups = {}
        self._sidecar_override = None
        self._reset_checkpoint()

    def _reset_checkpoint(self):
        # What this rank does with each stored tensor. No set counts for another one: verify_complete_consumption needs a
        # write for every key that is not remote, discarded or excluded.
        self.written_keys = {}  # key -> (destination, shard): bytes that stay on this rank, whole or as its slice
        self.held_elements = {}  # key -> how many elements of it stay here, 0 for a marker
        self._mxl1_splits = {}
        self.discarded_keys = {}  # key -> destination: checked here and dropped, because another tensor rank keeps it
        self._expected_discards = set()
        self._remote_keys = {}  # key -> who keeps it: another pipeline stage or expert rank. This rank never writes it.
        self._stage_leaves = set()  # leaves of other pipeline stages. No layer here may claim one.
        self.joins_moe_fp32 = False  # The model adds the routed and shared experts in FP32 and casts the sum once.
        self._raw_leaves = {}
        self._excluded_leaves = {}
        self._excluded_components = ()
        self._excluded_keys = set()
        self._excluded_written = set()
        self._stacked_raw = {}
        self._buffer_keys = set()
        self._sidecar_bindings = {}
        self._bound_sidecars = set()
        self.checkpoint = self.release = None
        self._ext_key_map = {}
        self._remapped_urtq1 = {}
        self._remapped_urtq1_values = {}
        self._vllm_mappers = []
        self._claimed_leaves = set()
        self._claimed_modules = set()
        self._urtq_pool = ops.Urtq1WorkspacePool()
        self._warm_moe_keys = set()
        self._expert_index = None
        self._hardware_profile = None
        self._embed_placement_decision = None
        self._streamed_keys = set()
        self._checked = self._tied = False

    @staticmethod
    def get_name():
        return QUANT_METHOD

    @staticmethod
    def get_supported_act_dtypes():
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 80

    @staticmethod
    def get_config_filenames():
        return ["quantization_config.json"]

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        method = hf_quant_cfg.get("quant_method") if isinstance(hf_quant_cfg, dict) else None
        if method == QUANT_METHOD and user_quant in (None, QUANT_METHOD):
            return QUANT_METHOD
        return None

    @classmethod
    def from_config(cls, config):
        return cls(validate_raw_quant_config(config))

    def add_auxiliary_group(self, spec):
        register_auxiliary_group(spec, registry=self._auxiliary_groups)

    @property
    def excluded_leaves(self):
        """Read-only mapping of currently excluded leaf names to their exclusion reasons."""
        return MappingProxyType(self._excluded_leaves)

    @property
    def sidecar_bindings(self):
        """The binding of each n-gram table, by current owner name."""
        return MappingProxyType(self._sidecar_bindings)

    @property
    def _sidecar_binding(self):
        """The binding of the only n-gram table, or None with none or several."""
        return next(iter(self._sidecar_bindings.values())) if len(self._sidecar_bindings) == 1 else None

    @_sidecar_binding.setter
    def _sidecar_binding(self, binding):
        require(binding is None or isinstance(binding, SidecarBinding), "invalid sidecar binding")
        self._sidecar_bindings = {} if binding is None else {binding.owner: binding}
        self._bound_sidecars &= self._sidecar_bindings.keys()

    @property
    def _sidecar_bound(self):
        return bool(self._sidecar_bindings) and self._bound_sidecars == self._sidecar_bindings.keys()

    def set_sidecar_binding(self, binding):
        """Bind n-gram tables with a SidecarBinding, a resolver, or a collection of them. None uses the registry."""
        self._sidecar_override = binding

    def mark_sidecar_bound(self, owner, tensor_keys):
        binding = self._sidecar_bindings.get(owner)
        require(binding is not None and owner not in self._bound_sidecars
                and binding.tensor_keys == frozenset(tensor_keys), f"{owner} missing, invalid or duplicate sidecar binding")
        require(not binding.tensor_keys.intersection(self.written_keys), "duplicate sidecar write")
        for key in binding.tensor_keys:
            self.record_write(key, owner, held=0)
        self._bound_sidecars.add(owner)

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        self._reset_checkpoint()
        if not os.path.isdir(model_name):
            raise ValueError("PQX requires a local checkpoint directory for physical shard validation")
        self.release = Release.from_environ(model_name)
        ck = load_and_validate_checkpoint(model_name, hf_config=hf_config, release=self.release,
                                          auxiliary_groups=self._auxiliary_groups.values(), check_abi2=require_abi2)
        self._sidecar_bindings = _resolve_sidecars(model_name, ck, self._sidecar_override)
        self.native = NativeDelegationRegistry(ck.must_understand)
        self._raw_leaves = ck.leaves
        for leaf in ck.leaves.values():
            if leaf.quant_format == QUANT_FORMAT_URTQ1:
                suffix = leaf.trellis_suffix
            elif leaf.quant_format in NATIVE_FORMATS and leaf.plan.is_rotated:
                suffix = leaf.plan.weight_name
            else:
                continue
            prefix = leaf.raw_name + "."
            destination = URTQ1_WEIGHT if leaf.quant_format == QUANT_FORMAT_URTQ1 else suffix.removeprefix("ext.")
            self._ext_key_map[prefix + suffix] = prefix + destination
        self.checkpoint, self.raw_qcfg = ck, ck.raw_qcfg
        self._tied = ck.tie_word_embeddings
        # A stripped checkpoint has no leaf below an excluded component; a full one keeps them out of consumption.
        self._excluded_components = tuple(ck.excluded_components)
        for component in ck.excluded_components:
            self.exclude_components((component,), reason=f"excluded_component:{component}", allow_missing=True)

    def apply_vllm_mapper(self, hf_to_vllm_mapper):
        if self.checkpoint:
            self._vllm_mappers.append(hf_to_vllm_mapper)
            mapper = _rename_mapper(hf_to_vllm_mapper)
            leaves = self.checkpoint.leaves
            self.checkpoint.apply_rename_mapper(mapper)
            self._excluded_leaves = {leaves[n].name: reason for n, reason in self._excluded_leaves.items()}
            if self._excluded_components:
                mapped_comp = mapper.apply_dict({f"{c}.__component__": c for c in self._excluded_components})
                self._excluded_components = tuple(dict.fromkeys(
                    k.removesuffix(".__component__") for k in mapped_comp if k.endswith(".__component__")
                ))
            self._claimed_leaves = {leaves[n].name for n in self._claimed_leaves}
            self._stage_leaves = {leaves[n].name for n in self._stage_leaves}
            if self._claimed_modules:
                mapped_mods = mapper.apply_dict({f"{m}.weight": m for m in self._claimed_modules})
                require(len(mapped_mods) == len(self._claimed_modules)
                        and all(k.endswith(".weight") and len(k) > len(".weight") for k in mapped_mods),
                        "mapper dropped, merged or corrupted claimed module")
                self._claimed_modules = {k.removesuffix(".weight") for k in mapped_mods}
            for owner in self._bound_sidecars:
                mapped = leaves[owner].name
                for key in self._sidecar_bindings[owner].tensor_keys:
                    if key in self.written_keys:
                        self.written_keys[key] = mapped, self.written_keys[key][1]
            self._sidecar_bindings = {leaves[o].name: replace(b, owner=leaves[o].name)
                                      for o, b in self._sidecar_bindings.items()}
            self._bound_sidecars = {leaves[o].name for o in self._bound_sidecars}
            self.native.apply_vllm_mapper(mapper)

    def get_checkpoint_weight_mapper(self):
        if self.checkpoint is None:
            raise RuntimeError("Validate the local checkpoint before mapping weights")
        from vllm.model_executor.models.utils import WeightsMapper

        exact = dict(self._ext_key_map)
        drop_pads = {prefix: None for prefix in PAD_TENSOR_PREFIXES}
        fields = ({f.name for f in dataclasses.fields(WeightsMapper)} if dataclasses.is_dataclass(WeightsMapper)
                  else inspect.signature(WeightsMapper).parameters)
        if "weights_transforms" not in fields:
            if "orig_to_new_regex" in fields:
                return WeightsMapper(orig_to_new_regex=self._regex_map(exact), orig_to_new_prefix=drop_pads)
            return WeightsMapper(orig_to_new_substr=self._substring_map(exact), orig_to_new_prefix=drop_pads)

        # Return a base WeightsMapper: vLLM AutoWeightsLoader combines mappers with `|=`,
        # whose __or__ copies only dataclass fields and drops subclass overrides.
        def _remap_ext_weights(weights):
            if any(key.endswith("." + URTQ1_WEIGHT) for key in exact.values()):
                self._exact_rules(exact, include_substr=True)
            else:
                self.verify_complete_consumption()
            invocation = object()
            for key, tensor in weights:
                if is_pad_key(key) or key in self._excluded_keys:
                    continue
                if key in exact:
                    dest = exact[key]
                    if dest.endswith("." + URTQ1_WEIGHT):
                        self._record_remapped_urtq1(key, dest, tensor, invocation)
                    yield dest, tensor
                elif key.endswith("." + URTQ1_WEIGHT) and self._accept_remapped_urtq1(key, tensor, invocation):
                    yield key, tensor
                elif ".ext." in key or key.endswith("." + URTQ1_WEIGHT):
                    raise ValueError(f"unvalidated extension key {key}")
                else:
                    yield key, tensor

        return WeightsMapper(weights_transforms=[_remap_ext_weights], orig_to_new_prefix=drop_pads)

    def _record_remapped_urtq1(self, raw_key, dest, tensor, invocation):
        """Record a validated ext.trellis -> urtq1_trellis tensor so nested AutoWeightsLoader passes
        (e.g. Qwen3ForCausalLM -> Qwen3Model) remain idempotent without admitting forged keys or leaking tensors."""
        leaf = self._raw_leaves.get(split_tensor_key(raw_key)[0])
        allowed = (dest,) if leaf is None or leaf.name == leaf.raw_name else (dest, f"{leaf.name}.{URTQ1_WEIGHT}")
        tid = id(tensor)
        entry = self._remapped_urtq1.get(tid)
        if entry is not None and entry[0]() is tensor:
            entry[1][dest] = [invocation, allowed]
            return
        store = self._remapped_urtq1

        def _drop(ref, *, _tid=tid, _store=store):
            cur = _store.get(_tid)
            if cur is not None and cur[0] is ref:
                _store.pop(_tid, None)

        try:
            ref = weakref.ref(tensor, _drop)
        except TypeError:
            self._remapped_urtq1_values[dest] = [invocation, allowed, tensor]
            return
        store[tid] = (ref, {dest: [invocation, allowed]})

    def _accept_remapped_urtq1(self, key, tensor, invocation):
        suffix = "." + URTQ1_WEIGHT

        def matches(allowed):
            if any(full == key or full.endswith("." + key) for full in allowed):
                return True
            if getattr(tensor, "shard_id", None) is not None:
                prefix = key.removesuffix(suffix)
                return any(
                    (mod == prefix or mod.endswith("." + prefix))
                    and any(full.removesuffix(suffix).rpartition(".")[0] == mod.rpartition(".")[0] for full in allowed)
                    for mod in self._claimed_modules
                )
            return False

        entry = self._remapped_urtq1.get(id(tensor))
        if entry is not None and entry[0]() is tensor:
            for state in entry[1].values():
                if state[0] is not invocation and matches(state[1]):
                    state[0] = invocation
                    return True
            return False
        for state in self._remapped_urtq1_values.values():
            if state[2] is tensor and state[0] is not invocation and matches(state[1]):
                state[0] = invocation
                return True
        return False

    def _exact_rules(self, exact, *, include_substr=False):
        """Check consumption and return the post-pre-stage exact renames/drops and all checkpoint names."""
        self.verify_complete_consumption()
        ck = self.checkpoint
        for key in sorted(ck.physical_non_pad_keys - self._excluded_keys):
            if ".ext." in key and key not in exact:
                raise ValueError(f"unvalidated extension key {key}")
        pre = lambda k: _apply_pre_mapper(k, self._vllm_mappers, include_substr=include_substr)
        active_exact = {old: new for old, new in exact.items() if old not in self._excluded_keys}
        rules = {}
        for old, new in sorted(active_exact.items()):
            mid_old, mid_new = pre(old), pre(new)
            if mid_old is None or mid_new is None:
                raise ValueError(f"model mapper dropped extension key {old}")
            if mid_old == mid_new:
                continue
            if mid_old in rules and rules[mid_old] != mid_new:
                raise ValueError(f"ambiguous weight mapping for {mid_old}")
            rules[mid_old] = mid_new
        for old in sorted(self._excluded_keys):
            mid_old = pre(old)
            if mid_old is None:
                continue
            if mid_old in rules and rules[mid_old] is not None:
                raise ValueError(f"ambiguous weight mapping for {mid_old}")
            rules[mid_old] = None
        pad_names = set()
        for pad_key in sorted(ck.pad_tensors):
            mid_pad = pre(pad_key)
            if mid_pad is not None:
                pad_names.add(mid_pad)
                if not is_pad_key(mid_pad):
                    if mid_pad in rules and rules[mid_pad] is not None:
                        raise ValueError(f"ambiguous weight mapping for {mid_pad}")
                    rules[mid_pad] = None
        live_names = set()
        for key in sorted(ck.physical_non_pad_keys - self._excluded_keys - active_exact.keys()):
            mid_key = pre(key)
            if mid_key is not None:
                if mid_key in rules or mid_key.endswith("." + URTQ1_WEIGHT):
                    raise ValueError(f"ambiguous weight mapping for {mid_key}")
                live_names.add(mid_key)
        for new in rules.values():
            if new is not None and new in rules:
                raise ValueError(f"ambiguous weight mapping for {new}")
        names = live_names | pad_names | set(rules) | {v for v in rules.values() if v is not None}
        return rules, names

    def _regex_map(self, exact):
        """Return anchored, escaped regex rules for a WeightsMapper without weights_transforms. Regex rules run
        before substring rules, and account for any model renaming or regex stages recorded via apply_vllm_mapper."""
        rules, _ = self._exact_rules(exact, include_substr=False)
        return {
            re.compile(rf"\A{re.escape(old)}\Z"): None if new is None else new.replace("\\", "\\\\")
            for old, new in rules.items()
        }

    def _substring_map(self, exact):
        """Return the renames and drops of a WeightsMapper with neither weights_transforms nor orig_to_new_regex,
        which maps names by substring: each checked extension key to its name, and each excluded key to None. No
        key of the map may be in another checkpoint key or new name, so that each maps only itself."""
        rules, names = self._exact_rules(exact, include_substr=True)
        for old in rules:
            if any(old in name and old != name for name in names):
                raise ValueError(f"ambiguous substring weight mapping for {old}")
        return rules

    def assign_remote(self, keys, owner):
        """Raw keys that another rank keeps, because of its expert map."""
        keys = set(keys)
        require(keys <= self._require_checkpoint().physical_non_pad_keys and not keys & (self.written_keys.keys() | self.discarded_keys.keys()),
                f"unknown or written keys assigned to {owner}")
        self._remote_keys.update(dict.fromkeys(keys, owner))

    def assign_stage(self, names, owner):
        """Leaves of other pipeline stages. The layers of this stage must not claim them, and no tensor of them is written."""
        leaves, names = self._require_checkpoint().leaves, set(names)
        require(names <= leaves.keys() and not names & self._claimed_leaves, f"unknown or claimed leaves assigned to {owner}")
        self._stage_leaves |= names
        self.assign_remote((k for n in names for k in leaves[n].stored_tensors), owner)
        self._checked = False

    def expect_discards(self, keys):
        """Raw keys that this rank checks and drops: whole groups of another tensor rank."""
        self._expected_discards.update(keys)

    def _claim(self, names):
        names = tuple(names)
        other = self._stage_leaves.intersection(names)
        require(not other, f"{sorted(other)[:3]} belong to another pipeline stage")
        self._claimed_leaves.update(names)

    def record_write(self, raw_key, destination, shard_id=None, *, held=None, discard=False):
        """held is the number of elements that stay on this rank. None means the whole tensor."""
        require(_nonempty(raw_key) and _nonempty(destination), "invalid write key or destination")
        require(raw_key not in self._remote_keys, f"write of {raw_key}, which {self._remote_keys.get(raw_key)} keeps")
        require(raw_key not in self.written_keys and raw_key not in self.discarded_keys, f"duplicate write {raw_key}")
        if discard:
            require(raw_key in self._expected_discards, f"{raw_key} was dropped, but this rank must keep it")
            self.discarded_keys[raw_key] = destination
            return
        self.written_keys[raw_key] = destination, shard_id
        self.held_elements[raw_key] = self._elements(raw_key) if held is None else held
        if raw_key in self._excluded_keys:
            self._excluded_written.add(raw_key)

    def _elements(self, raw_key):
        if self.checkpoint is None or raw_key not in self.checkpoint.physical_non_pad_keys:
            return 0
        return math.prod(self._raw_leaves[split_tensor_key(raw_key)[0]].stored_tensors[raw_key]["shape"])

    def rank_ledger(self):
        """Each entry gives the action, kept and stored counts. A split MXL1 plane appends the K, N, span and exceptions of its
        slice, then q, then the K, N, span and exceptions of the validated source."""
        out = {}
        for key in self._require_checkpoint().physical_non_pad_keys:
            held = self.held_elements.get(key, 0)
            external = any(key in b.tensor_keys for o, b in self._sidecar_bindings.items() if o in self._bound_sidecars)
            how = ("excluded" if key in self._excluded_keys else "remote" if key in self._remote_keys else
                   "discarded" if key in self.discarded_keys else "missing" if key not in self.written_keys else
                   "external" if external or key in self._streamed_keys else "held")
            out[key] = (how, held, self._elements(key), *self._mxl1_splits.get(key, ()))
        return out

    def _record_shard(self, leaf, kind, destination, shard_id=None, *, held=None, discard=False):
        """held is the tensor that stays on this rank, or None for a marker."""
        if kind in ("trellis", URTQ1_WEIGHT):
            suffix = leaf.trellis_suffix
        elif leaf.quant_format in NATIVE_FORMATS and leaf.plan is not None and leaf.plan.is_rotated and kind == "weight":
            suffix = leaf.plan.weight_name
        else:
            suffix = kind
        raw = f"{leaf.raw_name}.{suffix}"
        if raw in leaf.stored_tensors:
            self.record_write(raw, destination, shard_id, held=0 if held is None else held.numel(), discard=discard)
            if kind == "mxl1_plane" and held is not None:
                self._mxl1_splits[raw] = mxl1.split_inventory(held.numpy(), leaf.plan, leaf.bits_per_weight)

    def _require_checkpoint(self):
        require(self.checkpoint is not None,
                "Validate the local checkpoint before registering or checking destinations")
        return self.checkpoint

    def exclude_leaves(self, names, *, reason, drop_sidecars=False):
        ck = self._require_checkpoint()
        require(_nonempty(reason), "empty exclusion reason")
        names = _names(names)
        for name in names:
            require(name in ck.leaves and name not in self._claimed_leaves and
                    self._excluded_leaves.get(name, reason) == reason and
                    (drop_sidecars or name not in self._sidecar_bindings) and
                    name not in self._bound_sidecars,
                    f"unknown, claimed or conflicting exclusion {name}")
            keys = ck.leaves[name].stored_tensors.keys()
            require(not (keys & self._stacked_raw.keys() or keys & self._buffer_keys or keys & self.written_keys.keys()),
                    f"{name} already has a destination")
        if drop_sidecars:
            for name in names:
                self._sidecar_bindings.pop(name, None)
        self._excluded_leaves.update(dict.fromkeys(names, reason))
        self._excluded_keys.update(k for n in names for k in ck.leaves[n].stored_tensors)
        self._checked = False

    def exclude_components(self, components, *, reason, allow_missing=False):
        """Exclude every leaf at or below each dotted component name and return the excluded names, sorted.

        A component that matches no leaf is refused, as a likely typo, unless allow_missing is True."""
        ck = self._require_checkpoint()
        components = component_names(components)
        require(_nonempty(reason), "empty exclusion reason")
        names = set()
        for component in components:
            matched = {name for name in ck.leaves if in_component(name, component)}
            require(matched or allow_missing, f"excluded component {component} matches no leaf")
            names |= matched
        if names:
            self.exclude_leaves(sorted(names), reason=reason)
        self._excluded_components = tuple(dict.fromkeys((*self._excluded_components, *components)))
        return tuple(sorted(names))

    def _destinations(self, raw_keys, *, buffers):
        ck = self._require_checkpoint()
        keys = set()
        for name in _names(raw_keys):
            if buffers and name in ck.leaves:
                keys.update(ck.leaves[name].stored_tensors)
            else:
                keys.add(name)
        for key in keys:
            require(key in ck.physical_non_pad_keys, f"unknown key {key}")
            leaf = self._raw_leaves[split_tensor_key(key)[0]]
            # A binding holds exactly the keys of its owner leaf.
            require(leaf.name not in self._excluded_leaves and leaf.name not in self._claimed_leaves and
                    key not in self._stacked_raw and key not in self._buffer_keys and
                    key not in self.written_keys and leaf.name not in self._sidecar_bindings,
                    f"unknown or conflicting key {key}")
            require(buffers or (leaf.quant_format in (None, "fp16", "bf16") and not leaf.is_ring_embedding),
                    f"{key} requires an unquantized tensor")
        return keys

    def register_stacked_raw(self, destination, raw_keys):
        _names((destination,))
        keys = self._destinations(raw_keys, buffers=False)
        self._stacked_raw.update(dict.fromkeys(keys, destination))

    def register_buffer_destinations(self, raw_keys):
        self._buffer_keys.update(self._destinations(raw_keys, buffers=True))

    def verify_complete_consumption(self, model=None, *, require_writes=False):
        """Check declared destinations. require_writes=True checks this rank: a write for every key that it must keep, a check
        for every key that it drops, and nothing for the keys of other pipeline stages and expert ranks."""
        ck = self._require_checkpoint()
        if self._checked and model is None and not require_writes and not self._excluded_leaves:
            return
        leaves, bindings = ck.leaves, self._sidecar_bindings
        excluded = self._excluded_keys
        conflicts = (self._excluded_leaves.keys() & self._claimed_leaves) | self._excluded_written
        require(not conflicts, f"excluded leaves claimed or written {sorted(conflicts)}")
        if require_writes:
            if self.release is not None:
                self.release.recheck()
            local = self.checkpoint.physical_non_pad_keys - excluded - self._remote_keys.keys()
            mismatch = (local - self._expected_discards) ^ self.written_keys.keys() | self._expected_discards ^ self.discarded_keys.keys()
            require(not mismatch, f"missing or unexpected writes {sorted(mismatch)}")
        if not self._checked or model is not None or require_writes:
            declared = self._stacked_raw.keys() | self._buffer_keys
            missing = [n for n, leaf in leaves.items()
                       if n not in self._claimed_leaves and n not in self._excluded_leaves
                       and n not in bindings and n not in self._stage_leaves
                       and (leaf.quant_format in LEAF_TRELLIS_FORMATS or leaf.quant_format in NATIVE_FORMATS + MX_FORMATS + (MXL1,)
                            or leaf.is_ring_embedding)
                       and not (leaf.stored_tensors and leaf.stored_tensors.keys() <= declared)]
            require(not missing, f"unclaimed checkpoint leaves {missing}")
            self._checked = True
        if model is not None:
            unbound = sorted(bindings.keys() - self._bound_sidecars - self._stage_leaves)
            require(not unbound, f"registered sidecar binding was not bound: {unbound}")
            self._verify_model(model)

    def _verify_model(self, model):
        by_id, params, child_mappers = {}, {}, []
        buffers = dict(model.named_buffers(remove_duplicate=False))
        for name, param in model.named_parameters(remove_duplicate=False):
            params[name] = param
            if param.numel() > 0:
                by_id.setdefault(id(param), []).append(name)
        for prefix, module in model.named_modules():
            mapper = getattr(module, "hf_to_vllm_mapper", None)
            if prefix and mapper is not None:
                child_mappers.append((prefix + ".", _rename_mapper(mapper)))
        child_mappers.sort(key=lambda pair: -len(pair[0]))

        def mapped_key(leaf, key, targets):
            if key in self._stacked_raw:
                return self._stacked_raw[key]
            direct = mapped_tensor_key(leaf, key, ext_key_map=self._ext_key_map)
            if direct not in targets:
                for prefix, mapper in child_mappers:
                    if direct.startswith(prefix):
                        mapped = mapper.apply_dict({direct[len(prefix):]: True})
                        if mapped and (target := prefix + next(iter(mapped))) in targets:
                            return target
            return direct

        expected, missing, seen_targets, seen_obj_ids = set(), [], {}, {}
        for name, leaf in self.checkpoint.leaves.items():
            if name in self._excluded_leaves or name in self._stage_leaves:
                continue
            claimed = name in self._claimed_leaves or name in self._sidecar_bindings
            for key in leaf.stored_tensors:
                buffer = key in self._buffer_keys
                targets = buffers if buffer else params
                target = mapped_key(leaf, key, targets)
                dest_id = (buffer, target)
                prev = seen_targets.get(dest_id)
                if prev is not None and not (key in self._stacked_raw and prev in self._stacked_raw):
                    raise ValueError(f"duplicate model destination {target} for {prev} and {key}")
                seen_targets[dest_id] = key
                obj = targets.get(target)
                if obj is not None:
                    obj_key = id(obj)
                    prev_obj = seen_obj_ids.get(obj_key)
                    if prev_obj is not None and not (
                        key in self._stacked_raw
                        and prev_obj[0] in self._stacked_raw
                        and target == prev_obj[1]
                        and buffer == prev_obj[2]
                    ):
                        raise ValueError(
                            f"duplicate model destination {target} (aliases {prev_obj[1]}) for {prev_obj[0]} and {key}"
                        )
                    seen_obj_ids[obj_key] = (key, target, buffer)
                if not buffer:
                    expected.add(target)
                if target not in targets and (buffer or key in self._stacked_raw or not claimed):
                    missing.append(target)
        require(not missing, f"unclaimed checkpoint leaves or missing destinations {missing}")
        extra = [names[0] for names in by_id.values()
                 if not any(p in expected or p.rpartition(".")[0] in self._claimed_modules for p in names)]
        require(not extra, f"uninitialized model parameters missing from checkpoint {sorted(extra)}")

    def _is_stripped_excluded(self, prefix):
        return (bool(self._excluded_components)
                and prefix not in self._excluded_leaves
                and not any(in_component(n, prefix) for n in self._excluded_leaves)
                and any(in_component(prefix, c) for c in self._excluded_components))

    def get_quant_method(self, layer, prefix):
        if self.checkpoint is None:
            raise ValueError("PQX needs a local snapshot to verify physical shard headers")
        if self.release is not None:
            from vllm.config import get_current_vllm_config

            found = get_current_vllm_config().load_config.load_format
            require(found == LOAD_FORMAT, f"a release pinned by {RELEASE_ENV} loads only with --load-format {LOAD_FORMAT}, not "
                                          f"{found}: another loader opens the files again by path")
        leaves = self.checkpoint.leaves
        head = isinstance(layer, ParallelLMHead)
        stacked = None
        if head:
            names = [prefix]
        elif isinstance(layer, VocabParallelEmbedding):
            leaf = leaves.get(prefix)
            if leaf is None:
                if self._is_stripped_excluded(prefix):
                    return None
                raise ValueError(f"{prefix} missing checkpoint embedding leaf")
            if leaf.quant_format in LEAF_TRELLIS_FORMATS or leaf.quant_format in NATIVE_FORMATS + MX_FORMATS + (MXL1,):
                raise NotImplementedError(f"{prefix} unsupported quantized input embedding")
            embed_mode = parse_embed_mode(os.environ.get(EMBED_MODE_ENV))
            if leaf.is_ring_embedding:
                require(embed_mode in ("auto", "resident"), f"ring token embeddings stay resident; {embed_mode} refused")
                method = _ring_method(layer, leaf, self)
            elif embed_mode in ("nvme", "rdma"):
                require(not self._tied, f"{embed_mode} embed_tokens requires tie_word_embeddings=false")
                method = _streamed_embedding(self, leaf, prefix, embed_mode)
                self._embed_placement_decision = EmbedPlacementDecision(
                    embed_mode, embed_mode, False, sum(int(td["n_bytes"]) for td in leaf.stored_tensors.values()),
                    f"{EMBED_MODE_ENV}={embed_mode}")
            elif embed_mode == "host_ram":
                require(not self._tied, "host_ram embed_tokens requires tie_word_embeddings=false")
                embed_bytes = sum(int(td["n_bytes"]) for td in leaf.stored_tensors.values())
                exec_dev = torch.get_default_device()
                topo = detect_host_topology(device=exec_dev) if exec_dev.type == "cuda" else detect_host_topology()
                self._embed_placement_decision = select_embed_placement(
                    topo, embed_bytes=embed_bytes, mode="host_ram", is_ring_embedding=False,
                )
                method = _make_host_ram_embedding_method()
            elif embed_mode == "auto" and not self._tied and PLE_SIDECAR_OWNER not in self.checkpoint.sidecar_files:
                exec_dev = torch.get_default_device()
                if exec_dev.type in ("cpu", "cuda"):
                    topo = detect_host_topology(device=exec_dev) if exec_dev.type == "cuda" else detect_host_topology()
                    tp_size = _current_tp_size() if topo.is_uma is False else 1
                    raw_embed_bytes = sum(int(td["n_bytes"]) for td in leaf.stored_tensors.values())
                    embed_bytes = (raw_embed_bytes + tp_size - 1) // tp_size
                    raw_body_bytes = (
                        sum(
                            int(td["n_bytes"])
                            for name, lv in leaves.items()
                            if lv is not leaf and not lv.is_ple_sidecar and name not in self._excluded_leaves
                            for td in lv.stored_tensors.values()
                        )
                        if topo.is_uma is False else 0
                    )
                    body_bytes = (raw_body_bytes + tp_size - 1) // tp_size if raw_body_bytes else 0
                    kv_bytes = _estimate_auto_embed_kv_bytes(topo) if topo.is_uma is False else None
                    streams = topo.is_uma is True and _embed_can_stream(self, leaf)
                    if streams:
                        name, mirror = _embed_shard(self, leaf), os.environ.get(NVME_ROOT_ENV)
                        path = Path(mirror or self.release.root) / name
                        if storage_of(path if mirror or name not in self.release.verified else self.release.fd(name)).kind == "nvme":
                            topo = replace(topo, nvme_roots=(path.parent,))
                    decision = select_embed_placement(
                        topo,
                        embed_bytes=embed_bytes,
                        body_bytes=body_bytes,
                        kv_bytes=kv_bytes,
                        mode="auto",
                        is_ring_embedding=False,
                        file_tiers=streams,
                    )
                    self._embed_placement_decision = decision
                    method = (_make_host_ram_embedding_method() if decision.mode == "host_ram" else
                              _streamed_embedding(self, leaf, prefix, decision.mode) if decision.mode in ("nvme", "rdma") else None)
                else:
                    method = None
            else:
                method = None
            self._claim((prefix,))
            if self._embed_placement_decision is not None:
                logger.info("%s: %s (%s)", prefix, self._embed_placement_decision.mode, self._embed_placement_decision.reason)
            if isinstance(method, _StreamedEmbeddingMethod):
                self._streamed_keys.update(leaf.stored_tensors)
            if method is not None and leaf.is_ring_embedding:
                self._claimed_modules.add(prefix)
            return method
        elif is_grouped_linear(layer):
            group = group_leaves(leaves, prefix)
            self._claim(leaf.name for leaf in group)
            return PqxGroupedLinearMethod(group, prefix=prefix, config=self)
        elif isinstance(layer, linear.LinearBase):
            names, stacked = _components(layer, prefix, self.packed_modules_mapping, leaves)
        else:
            return self._experts(layer, prefix)
        if head and self._tied and prefix not in leaves:
            return None
        missing = [n for n in names if n not in leaves]
        if missing:
            if (len(missing) == len(names)
                    and self._is_stripped_excluded(prefix)
                    and all(self._is_stripped_excluded(n) for n in names)):
                return None if head else linear.UnquantizedLinearMethod()
            raise ValueError(f"{prefix} missing checkpoint leaves {missing}")
        components = [leaves[n] for n in names]
        if any(s.is_ring_embedding for s in components):
            raise NotImplementedError(f"{prefix} ring embedding cannot serve a linear layer")
        if any(s.has_bias != getattr(layer, "has_bias", s.has_bias) for s in components):
            raise ValueError(f"{prefix} bias does not match the model")
        native = [s for s in components if s.quant_format in NATIVE_FORMATS]
        trellis = [s for s in components if s.quant_format in LEAF_TRELLIS_FORMATS]
        if head and self._tied and (trellis or native):
            raise ValueError("quantized lm_head requires tie_word_embeddings=false")
        # A compact URTQ1 release must name bf16 on each plain leaf. Own only the ones whose output the model reads in FP32.
        if any(s.quant_format in (MXL1, MXFP8) for s in components) or (
                self.joins_moe_fp32 and (head or ".shared_experts." in prefix)
                and all(self.checkpoint.declares_bf16(s) for s in components)):
            require(not self._tied or not head, "a native output head must be untied")
            require(not native and all(s.activation_bits == 16 and s.activation_format in (None, "bf16") for s in components
                                       if s.quant_format != QUANT_FORMAT_URTQ1), f"{prefix} needs BF16 activations")
            method = PqxLinearMethod(urtq1_stack_leaves(components), is_lm_head=head, prefix=prefix, config=self, **(stacked or {}))
        elif native:
            if len(components) == 1 and stacked is None:
                s = native[0]
                d, n = s.plan.in_features, s.plan.out_features
                out_dim = (getattr(layer, "org_vocab_size", getattr(layer, "output_size", n))
                           if head else getattr(layer, "output_size", getattr(layer, "org_vocab_size", n)))
                actual = (getattr(layer, "input_size", getattr(layer, "embedding_dim", d)), out_dim)
                if actual != (d, n):
                    raise ValueError(f"{prefix} native shape {(d, n)} does not match {actual}")
                if self.native._factory is not _stock_config:
                    method = self.native.get_quant_method(
                        s.delegate_key, layer, prefix, rotation=s.rotation,
                        leaf_activation_bits=DEFAULT_ACTIVATION_BITS if head else declared_activation_bits(s, self.native.tokens),
                    )
                else:
                    profile = self._hardware_profile or detect_hardware_profile()
                    plan_native_dispatch(s.delegate_key, profile, stock_supported=True)
                    method = PqxLinearMethod(urtq1_stack_leaves(components), is_lm_head=head, prefix=prefix,
                                             config=self)
            else:
                method = PqxLinearMethod(urtq1_stack_leaves(components), is_lm_head=head, prefix=prefix,
                                         config=self, **(stacked or {}))
        elif trellis:
            method = PqxLinearMethod(urtq1_stack_leaves(components), is_lm_head=head, prefix=prefix,
                                     config=self, **(stacked or {}))
        else:
            method = None if head else linear.UnquantizedLinearMethod()
        self._claim(names)
        if stacked is not None or native:
            self._claimed_modules.add(prefix)
        return method

    def _experts(self, layer, prefix):
        try:
            from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        except ImportError:
            from vllm.model_executor.layers.fused_moe import FusedMoE as RoutedExperts
        if not isinstance(layer, RoutedExperts):
            return None
        group = self._expert_group(prefix)
        partial_excluded = [c for c in self._excluded_components if c != prefix and in_component(c, prefix)]
        if not group:
            if not partial_excluded and self._is_stripped_excluded(prefix):
                from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
                return UnquantizedFusedMoEMethod(layer.moe_config)
            raise ValueError(f"{prefix} missing checkpoint expert leaves")
        if partial_excluded:
            raise ValueError(f"{prefix} partial exclusion on expert group {partial_excluded}")
        excluded_in_group = [n for n in group if n in self._excluded_leaves]
        if excluded_in_group and len(excluded_in_group) < len(group):
            raise ValueError(f"{prefix} partial exclusion on expert group {excluded_in_group}")
        if any(s.is_ring_embedding for s in group.values()):
            raise NotImplementedError(f"{prefix} ring embedding cannot serve an expert")
        has_native = any(s.quant_format in NATIVE_FORMATS for s in group.values())
        quantized = {s.quant_format in (QUANT_FORMAT_URTQ1, MXFP4, MXL1) for s in group.values()}
        boundary = self.checkpoint.must_understand & MOE_BOUNDARY_TOKENS
        require(not boundary or not has_native and quantized == {True},
                f"{prefix} {sorted(boundary)}: apart from MXFP4 and MXL1, only URTQ1 experts have these BF16 boundaries")
        if has_native or len(quantized) > 1:
            from .moe_mixed import PqxMixedMoEMethod
            method = PqxMixedMoEMethod(layer.moe_config, group, prefix=prefix, config=self)
            method.bind(layer)
        elif True in quantized:
            from .moe import PqxMoEMethod
            method = PqxMoEMethod(layer.moe_config, group, prefix=prefix, config=self)
            method.bind(layer)
        else:
            from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
            method = UnquantizedFusedMoEMethod(layer.moe_config)
        self._claim(group)
        self._claimed_modules.add(prefix)
        self._claimed_modules.add(f"{prefix}.routed_experts")
        return method

    def _expert_group(self, prefix):
        """Return the expert leaves of prefix in checkpoint order: each leaf below prefix if its last
        component is experts (or a single packed unquantized experts leaf at prefix), else each leaf whose
        next component after prefix is a number.

        A sorted list of the existing leaf names keeps index memory O(len(leaves)) with no copied
        prefix strings, and bisect narrows each lookup to names starting with prefix + '.'. A renamed
        checkpoint has a new leaves dict, which rebuilds the index."""
        leaves = self.checkpoint.leaves
        if self._expert_index is None or self._expert_index[0] is not leaves:
            self._expert_index = leaves, sorted(leaves), {n: i for i, n in enumerate(leaves)}
        _, names, order = self._expert_index
        base = prefix + "."
        lo = bisect.bisect_left(names, base)
        hi = bisect.bisect_left(names, prefix + "/")  # ord("/") == ord(".") + 1: exact startswith(base) range.
        is_experts = prefix.rsplit(".", 1)[-1] == "experts"
        packed = leaves.get(prefix) if is_experts else None
        if lo == hi:
            if packed is not None:
                suffixes = {extract_leaf_suffix(packed.raw_name, k) for k in packed.stored_tensors}
                if (packed.quant_format in (None, "fp16", "bf16")
                        and not packed.is_ring_embedding and not packed.is_ple_sidecar
                        and suffixes == {"gate_up_proj", "down_proj"}):
                    return {prefix: packed}
            return {}
        if packed is not None:
            raise ValueError(f"{prefix} ambiguous packed and per-expert leaves")
        if is_experts:
            matched = names[lo:hi]
        else:
            start = len(base)
            matched = [n for n in names[lo:hi]
                       if n[start:None if (dot := n.find(".", start)) < 0 else dot].isdigit()]
            if not matched:
                return {}
        matched.sort(key=order.__getitem__)
        return {n: leaves[n] for n in matched}
