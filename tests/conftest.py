"""Only the vLLM interfaces used by the plugin."""

import os
import re
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest
import torch

import vllm_pqx
from vllm_pqx import ops


@pytest.fixture(autouse=True)
def isolate_runtime_settings(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith(("PQX_", "VLLM_PQX_")) and key != "PQX_TEST_TRACKED_FILES":
            monkeypatch.delenv(key)


@pytest.fixture
def forbid_plan_lookup(monkeypatch):
    """Call it after the bind. An eager call has the handle of its own layer. A lookup by content could return the plan of another
    copy of the checkpoint, and a graph would keep the pointers of that copy."""
    return lambda: monkeypatch.setattr(ops._Urtq1PlanRegistry, "get",
                                       lambda *args, **kwargs: pytest.fail("an eager call looked up its plan by content"))


@pytest.fixture
def one_pool_thread(monkeypatch):
    """The system gives each executor its first thread and refuses the next ones. CPython has queued the work by then."""
    real = threading.Thread.start

    def start(self):
        if re.fullmatch(r"(ThreadPoolExecutor-\d+|row-table|ple-pread)_[1-9]\d*", self.name):
            raise RuntimeError("can't start new thread")
        real(self)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", start)
        yield patch


@pytest.fixture
def runtime(monkeypatch):
    def module(name, **attrs):
        parent, _, part = name.rpartition(".")
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        if parent:
            if parent not in sys.modules:
                module(parent)
            setattr(sys.modules[parent], part, mod)
        return mod

    class LinearBase(torch.nn.Module):
        tp_size, tp_rank = 1, 0

    class Column(LinearBase):
        pass

    class Stacked(Column):
        def __init__(self):
            super().__init__()
            self.loaded_shard_ids = {}

    class QKV(Stacked):
        num_kv_head_replicas = 1

    class Merged(Stacked):
        pass

    class FakeQKVAuxLinear(Merged):
        num_kv_head_replicas = 2

    class Embedding(torch.nn.Module):
        embedding_dim = 128

    class Head(Embedding):
        pass

    class Experts(torch.nn.Module):
        ckpt_gate_proj_name, ckpt_up_proj_name, ckpt_down_proj_name = "gate_proj", "up_proj", "down_proj"
        apply_router_weight_on_input = False
        swiglu_limit = swiglu_alpha = swiglu_beta = None

        def __init__(self, num_experts=2, topk=2, expert_map=None):
            super().__init__()
            self.expert_map = expert_map
            self.e_score_correction_bias = None
            local = num_experts if expert_map is None else sum(i >= 0 for i in expert_map)
            self.moe_config = SimpleNamespace(
                num_experts=num_experts, num_local_experts=local, experts_per_token=topk,
                hidden_dim=128, intermediate_size_per_partition=128, tp_size=1, tp_rank=0,
                ep_size=1, has_bias=False, is_act_and_mul=True, activation="silu")

        def _map_global_expert_id_to_local_expert_id(self, e):
            return e if self.expert_map is None else self.expert_map[e]

    class FusedMoEMethodBase:
        def __init__(self, moe):
            self.moe = moe
            self.moe_quant_config = self.moe_kernel = None

    class Mapper:
        def __init__(self, orig_to_new_prefix=None, orig_to_new_substr=None, weights_transforms=None):
            self.orig_to_new_prefix = dict(orig_to_new_prefix or {})
            self.orig_to_new_substr = dict(orig_to_new_substr or {})
            self.weights_transforms = list(weights_transforms or [])

        def __or__(self, other):
            return Mapper(
                orig_to_new_prefix={**self.orig_to_new_prefix, **other.orig_to_new_prefix},
                orig_to_new_substr={**self.orig_to_new_substr, **other.orig_to_new_substr},
                weights_transforms=[*self.weights_transforms, *other.weights_transforms],
            )

        def get_rename_mapper(self):
            keep = lambda d: {k: v for k, v in d.items() if v is not None}
            return Mapper(keep(self.orig_to_new_prefix), keep(self.orig_to_new_substr), [])

        def _map_name(self, key):
            for old, new in self.orig_to_new_substr.items():
                if old in key:
                    if new is None:
                        return None
                    key = key.replace(old, new, 1)
            for old, new in self.orig_to_new_prefix.items():
                if key.startswith(old):
                    if new is None:
                        return None
                    key = key.replace(old, new, 1)
            return key

        map_name = _map_name

        def apply(self, weights):
            for transform in self.weights_transforms:
                weights = transform(weights)
            for key, value in weights:
                mapped = self._map_name(key)
                if mapped is not None:
                    yield mapped, value

        def apply_dict(self, data):
            return {mapped: value for key, value in data.items() if (mapped := self._map_name(key)) is not None}

        def apply_list(self, names):
            return [mapped for key in names if (mapped := self._map_name(key)) is not None]

    registered, custom = [], {}
    def register(name):
        return lambda cls: registered.append((name, cls))

    def op(name, fn, mutates_args, fake_impl):
        assert name not in custom and not mutates_args
        torch.library.infer_schema(fn, mutates_args=mutates_args)
        custom[name] = (fn, fake_impl)

    class QuantBase:
        def __init__(self):
            self.packed_modules_mapping = {}

    class DefaultModelLoader:
        """The call order of vLLM's loader. It would list and open the shards by path in _get_weights_iterator."""

        def __init__(self, load_config=None):
            self.local_expert_ids = None

        def load_model(self, vllm_config, model_config, prefix=""):
            model = vllm_config.model
            self.load_weights(model, model_config)
            return model

        def load_weights(self, model, model_config):
            model.load_weights(self._get_weights_iterator(SimpleNamespace(
                model_or_path=model_config.model, subfolder=None, prefix="", is_unused_weight=None)))

    loaders = {}
    module("vllm.model_executor.model_loader", register_model_loader=lambda name: lambda cls: loaders.setdefault(name, cls))
    module("vllm.model_executor.model_loader.default_loader", DefaultModelLoader=DefaultModelLoader)
    module("vllm.model_executor.model_loader.ep_weight_filter",
           should_skip_weight=lambda name, ids: ids is not None and any(f"experts.{e}." in name for e in range(64) if e not in ids))
    base = "vllm.model_executor.layers."
    module(base + "quantization", register_quantization_config=register)
    module(base + "quantization.base_config", QuantizationConfig=QuantBase, QuantizeMethodBase=object)
    module("vllm.model_executor.utils", set_weight_attrs=lambda p, attrs: vars(p).update(attrs))
    module("vllm.model_executor.models.utils", WeightsMapper=Mapper)
    module("vllm.utils.torch_utils", direct_register_custom_op=op)
    linear = module(base + "linear", LinearMethodBase=object, LinearBase=LinearBase,
                    register_weight_loader_v2_supported_method=lambda cls: cls,
                    ColumnParallelLinear=Column, StackedColumnParallelLinear=Stacked,
                    MergedColumnParallelLinear=Merged, QKVParallelLinear=QKV,
                    RowParallelLinear=type("Row", (LinearBase,), {}),
                    ReplicatedLinear=type("Replicated", (LinearBase,), {}),
                    UnquantizedLinearMethod=type("Plain", (), {}))
    module(base + "vocab_parallel_embedding", ParallelLMHead=Head, VocabParallelEmbedding=Embedding)
    module(base + "fused_moe.routed_experts", RoutedExperts=Experts)
    module(base + "fused_moe.fused_moe_method_base", FusedMoEMethodBase=FusedMoEMethodBase)
    module(base + "fused_moe.unquantized_fused_moe_method", UnquantizedFusedMoEMethod=lambda c: ("plain", c))
    monkeypatch.setattr(vllm_pqx, "_REGISTERED", False)
    monkeypatch.setattr(ops, "_REGISTERED", False)
    from vllm_pqx.config import PqxConfig
    from vllm_pqx.linear import PqxLinearMethod
    yield SimpleNamespace(config=PqxConfig, method=PqxLinearMethod, linear=linear, head=Head,
                          embedding=Embedding, experts=Experts, aux=FakeQKVAuxLinear,
                          registered=registered, custom=custom, mapper=Mapper, module=module, loaders=loaders)
    for name in ("config", "linear", "loader", "moe", "moe_mixed"):
        sys.modules.pop("vllm_pqx." + name, None)
        vars(vllm_pqx).pop(name, None)
