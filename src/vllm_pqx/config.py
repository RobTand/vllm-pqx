"""Resolve individual checkpoint leaves before vLLM stacks their weights."""

import os
from dataclasses import dataclass, replace

import torch
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding

from . import ops, ring
from .delegate import NativeDelegationRegistry
from .linear import PqxLinearMethod
from .spec import load_and_validate_checkpoint, register_auxiliary_group, validate_raw_quant_config
from .spec_ext import (COMPAT_QUANT_METHOD, LEAF_TRELLIS_FORMATS, NATIVE_FORMATS,
                       PAD_TENSOR_PREFIXES, QUANT_METHOD, TORCH_TO_WIRE_DTYPE,
                       extract_leaf_suffix, is_pad_key, require)
from .stacked_linear import lookup_stacked_linear


def _nonempty(value):
    return isinstance(value, str) and value.strip()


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


def _resolve_sidecar(model_dir, ck, explicit):
    from importlib.metadata import entry_points

    if explicit is None:
        entries = entry_points(group="vllm_pqx.sidecar_bindings")
        candidates = [*_SIDECAR_BINDINGS.values(), *(entry.load() for entry in entries)]
    else:
        candidates = [explicit]
    matches = []
    for candidate in candidates:
        binding = candidate(model_dir, ck.sidecar_spec) if callable(candidate) else candidate
        if binding is not None:
            matches.append(binding)
    require(len(matches) <= 1, "ambiguous sidecar bindings")
    if matches:
        binding, = matches
        owner = ck.sidecar_spec.prefix
        require(isinstance(binding, SidecarBinding) and binding.owner == owner
                and binding.tensor_keys == ck.leaves[owner].stored_tensors.keys(), f"{owner} sidecar binding mismatch")
        return binding


def _components(layer, prefix, mapping, leaves):
    parent, dot, name = prefix.rpartition(".")
    spec = lookup_stacked_linear(layer)
    if spec is not None:
        return [parent + dot + part for part in spec.components], dict(
            partition_modes=spec.partition_modes, shard_id_map=spec.shard_id_map, shard_groups=spec.shard_groups)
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
        if leaves[prefix].quant_format in NATIVE_FORMATS:
            raise NotImplementedError(f"{prefix} unsupported fused native projection")
        names = [prefix]
    return names, {}


def _ring_method(layer, leaf, tied):
    def descriptor(suffix):
        t = leaf.stored_tensors[leaf.raw_name + "." + suffix]
        return t["shape"], TORCH_TO_WIRE_DTYPE.get(t["dtype"], t["dtype"])

    spec = ring.validate_embed_ring_spec(leaf.name, *descriptor("trellis"), *descriptor("signs"),
                                         layer.embedding_dim, tied=tied)
    ops.register_custom_ops()
    return ring.make_ring_embedding_method(spec)


class PqxConfig(QuantizationConfig):
    def __init__(self, raw_qcfg):
        super().__init__()
        self.raw_qcfg = raw_qcfg
        self._auxiliary_groups = {}
        self._sidecar_override = None
        self._sidecar_binding = None
        self._sidecar_bound = False
        self.checkpoint = None
        self._ext_key_map = {}
        self._claimed_leaves = set()
        self._claimed_modules = set()
        self._warm_keys = set()
        self._warm_moe_keys = set()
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
        if method == COMPAT_QUANT_METHOD and (
                user_quant == QUANT_METHOD or
                (user_quant in (None, COMPAT_QUANT_METHOD) and os.getenv("PQX_REGISTER_EXL3_ALIAS") == "1")):
            return QUANT_METHOD
        return None

    @classmethod
    def from_config(cls, config):
        return cls(validate_raw_quant_config(config))

    def add_auxiliary_group(self, spec):
        register_auxiliary_group(spec, registry=self._auxiliary_groups)

    def set_sidecar_binding(self, binding):
        self._sidecar_override = binding

    def mark_sidecar_bound(self, owner, tensor_keys):
        binding = self._sidecar_binding
        require(binding is not None and not self._sidecar_bound and binding.owner == owner
                and binding.tensor_keys == frozenset(tensor_keys), f"{owner} missing, invalid or duplicate sidecar binding")
        self._sidecar_bound = True

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        self.checkpoint = None
        if not os.path.isdir(model_name):
            raise ValueError("PQX requires a local checkpoint directory for physical shard validation")
        ck = load_and_validate_checkpoint(model_name, hf_config=hf_config,
                                          auxiliary_groups=self._auxiliary_groups.values())
        self._sidecar_bound = False
        self._sidecar_binding = (_resolve_sidecar(model_name, ck, self._sidecar_override)
                                 if ck.has_ngram_sidecar else None)
        if ck.has_ngram_sidecar and self._sidecar_binding is None:
            raise NotImplementedError("PLE sidecar requires an explicit embedding binding")
        self.native = NativeDelegationRegistry(ck.must_understand)
        self._ext_key_map = {}
        for leaf in ck.leaves.values():
            if leaf.quant_format in LEAF_TRELLIS_FORMATS and leaf.trellis_suffix == "ext.trellis":
                suffix = leaf.trellis_suffix
            elif leaf.quant_format in NATIVE_FORMATS and leaf.plan.is_rotated:
                suffix = leaf.plan.weight_name
            else:
                continue
            prefix = leaf.raw_name + "."
            self._ext_key_map[prefix + suffix] = prefix + suffix.removeprefix("ext.")
        self.checkpoint, self.raw_qcfg = ck, ck.raw_qcfg
        self._tied = ck.tie_word_embeddings
        self._claimed_leaves.clear()
        self._claimed_modules.clear()
        self._warm_keys.clear()
        self._warm_moe_keys.clear()
        self._checked = False

    def apply_vllm_mapper(self, hf_to_vllm_mapper):
        if self.checkpoint:
            mapper = hf_to_vllm_mapper
            if hasattr(mapper, "get_rename_mapper"):
                mapper = mapper.get_rename_mapper()
            leaves = self.checkpoint.leaves
            self.checkpoint.apply_rename_mapper(mapper)
            if binding := self._sidecar_binding:
                self._sidecar_binding = replace(binding, owner=leaves[binding.owner].name)
            self.native.apply_vllm_mapper(mapper)

    def get_checkpoint_weight_mapper(self):
        if self.checkpoint is None:
            raise RuntimeError("Validate the local checkpoint before mapping weights")
        from vllm.model_executor.models.utils import WeightsMapper

        exact = dict(self._ext_key_map)

        # Return a base WeightsMapper: vLLM AutoWeightsLoader combines mappers with `|=`,
        # whose __or__ copies only dataclass fields and drops subclass overrides.
        def _remap_ext_weights(weights):
            self.verify_complete_consumption()
            for key, tensor in weights:
                if is_pad_key(key):
                    continue
                if key in exact:
                    yield exact[key], tensor
                elif ".ext." in key:
                    raise ValueError(f"unvalidated extension key {key}")
                else:
                    yield key, tensor

        return WeightsMapper(
            weights_transforms=[_remap_ext_weights],
            orig_to_new_prefix={prefix: None for prefix in PAD_TENSOR_PREFIXES},
        )

    def verify_complete_consumption(self, model=None):
        if not self._checked or model is not None:
            binding = self._sidecar_binding
            require(model is None or binding is None or self._sidecar_bound, "registered sidecar binding was not bound")
            by_id, params, child_mappers = {}, set(), []
            if model is not None:
                for pname, param in model.named_parameters(remove_duplicate=False):
                    params.add(pname)
                    if param.numel() > 0:
                        by_id.setdefault(id(param), []).append(pname)
                for sp, mod in model.named_modules():
                    mapper = getattr(mod, "hf_to_vllm_mapper", None)
                    if sp and mapper is not None:
                        if hasattr(mapper, "get_rename_mapper"):
                            mapper = mapper.get_rename_mapper()
                        child_mappers.append((sp + ".", mapper))
                child_mappers.sort(key=lambda pair: -len(pair[0]))

            def _mapped_key(name, raw):
                leaf = self.checkpoint.leaves[name]
                raw = self._ext_key_map.get(raw, raw)
                direct = name + "." + extract_leaf_suffix(leaf.raw_name, raw)
                if direct not in params:
                    for prefix, mapper in child_mappers:
                        if raw.startswith(prefix):
                            mapped = mapper.apply_dict({raw[len(prefix):]: True})
                            return prefix + next(iter(mapped)) if mapped else direct
                return direct

            def unbound(name, leaf):
                return any(_mapped_key(name, key) not in params for key in leaf.stored_tensors)

            missing = [n for n, s in self.checkpoint.leaves.items() if n not in self._claimed_leaves
                       and (binding is None or n != binding.owner)
                       and (s.quant_format in LEAF_TRELLIS_FORMATS or s.quant_format in NATIVE_FORMATS or
                            s.is_ring_embedding or
                            (model is not None and unbound(n, s)))]
            if missing:
                raise ValueError(f"unclaimed checkpoint leaves {missing}")
            if model is not None:
                expected = {_mapped_key(n, key)
                            for n, leaf in self.checkpoint.leaves.items()
                            for key in leaf.stored_tensors}
                extra = [names[0] for names in by_id.values()
                         if not any(p in expected or p.rpartition(".")[0] in self._claimed_modules for p in names)]
                if extra:
                    raise ValueError(f"uninitialized model parameters missing from checkpoint {sorted(extra)}")
            self._checked = True

    def get_quant_method(self, layer, prefix):
        if self.checkpoint is None:
            raise ValueError("PQX needs a local snapshot to verify physical shard headers")
        leaves = self.checkpoint.leaves
        head = isinstance(layer, ParallelLMHead)
        stacked = None
        if head:
            names = [prefix]
        elif isinstance(layer, VocabParallelEmbedding):
            leaf = leaves.get(prefix)
            if leaf is None:
                raise ValueError(f"{prefix} missing checkpoint embedding leaf")
            if leaf.quant_format in LEAF_TRELLIS_FORMATS or leaf.quant_format in NATIVE_FORMATS:
                raise NotImplementedError(f"{prefix} unsupported quantized input embedding")
            method = _ring_method(layer, leaf, self._tied) if leaf.is_ring_embedding else None
            self._claimed_leaves.add(prefix)
            if method is not None:
                self._claimed_modules.add(prefix)
            return method
        elif isinstance(layer, linear.LinearBase):
            names, stacked = _components(layer, prefix, self.packed_modules_mapping, leaves)
        else:
            return self._experts(layer, prefix)
        if head and self._tied and prefix not in leaves:
            return None
        missing = [n for n in names if n not in leaves]
        if missing:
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
        if native:
            if len(components) != 1:
                raise NotImplementedError(f"{prefix} mixed or packed native projections")
            s = native[0]
            d, n = s.plan.in_features, s.plan.out_features
            actual = (getattr(layer, "input_size", getattr(layer, "embedding_dim", d)),
                      getattr(layer, "output_size", getattr(layer, "org_vocab_size", n)))
            if actual != (d, n):
                raise ValueError(f"{prefix} native shape {(d, n)} does not match {actual}")
            method = self.native.get_quant_method(s.delegate_key, layer, prefix, rotation=s.rotation)
        elif trellis:
            if len(trellis) != len(names):
                raise ValueError(f"{prefix} mixed trellis and unquantized components")
            method = PqxLinearMethod(trellis, is_lm_head=head, prefix=prefix, config=self, **(stacked or {}))
        else:
            method = None if head else linear.UnquantizedLinearMethod()
        self._claimed_leaves.update(names)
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
        group = {n: s for n, s in self.checkpoint.leaves.items()
                 if n.startswith(prefix + ".") and (
                     prefix.rsplit(".", 1)[-1] == "experts" or n[len(prefix) + 1:].split(".")[0].isdigit())}
        if not group:
            raise ValueError(f"{prefix} missing checkpoint expert leaves")
        if any(s.is_ring_embedding for s in group.values()):
            raise NotImplementedError(f"{prefix} ring embedding cannot serve an expert")
        if any(s.quant_format in NATIVE_FORMATS for s in group.values()):
            raise NotImplementedError(f"{prefix} native experts are unsupported")
        quantized = {s.quant_format in LEAF_TRELLIS_FORMATS for s in group.values()}
        if len(quantized) > 1:
            raise ValueError(f"{prefix} mixed trellis and unquantized experts")
        if True in quantized:
            from .moe import PqxMoEMethod
            method = PqxMoEMethod(layer.moe_config, group, prefix=prefix, config=self)
            method.bind(layer)
        else:
            from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
            method = UnquantizedFusedMoEMethod(layer.moe_config)
            self._claimed_modules.add(f"{prefix}.routed_experts")
        self._claimed_leaves.update(group)
        self._claimed_modules.add(prefix)
        return method
