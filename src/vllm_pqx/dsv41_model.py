"""DeepSeek V4.1 from a pinned PQX release on vLLM's own model classes, with no vLLM patch.

vLLM names one architecture, DeepseekV41ForCausalLM, and serves it with a vision wrapper around the text model. The class here
replaces that wrapper in the model registry. Any other checkpoint gets vLLM's model unchanged. For a PQX release it adds what
the stock constructor cannot take: the names of the artifact, a quantized head with FP32 logits, Engram tables in their
files, expert sums in FP32, and the hook that opens each step."""

import json
import os
import re
import threading
from contextlib import ExitStack, contextmanager
from functools import cache

import torch

from .dsv41 import Steps, TieredTable, step_state, tiered_engram
from .dsv41_tables import FileRowSource, UvaEngramRowSource, open_tables, table_specs
from .release import LOAD_FORMAT, RELEASE_ENV, VerifiedFile
from .row_tables import OpenTable, table_source
from .runtime_contract import require_mx_ep
from .spec_ext import LEAF_TRELLIS_FORMATS, MOE_BOUNDARY_TOKENS, MOE_REFERENCE_TOKEN, MX_FORMATS, MXFP4, MXFP8, MXL1, require, split_tensor_key
from .tiering import (EMBED_MODE_ENV, ENGRAM_MODE_ENV, _pinned_alloc_bytes, detect_host_topology,
                      parse_embed_mode, parse_engram_mode, run_all)
from .uva_gather import EngramUvaPolicy, require_discrete_uva_capability

ARCHITECTURE = "DeepseekV41ForCausalLM"
# A checkpoint with the second name gets a clear refusal, because vLLM keys the settings of this model on the first one.
ARCHITECTURES = (ARCHITECTURE, "DeepseekV41ForConditionalGeneration")
TEXT = "language_model.model."
LAYER = re.compile(re.escape(TEXT) + r"layers\.(\d+)\.")
ENGRAM_OWNER = re.compile(r"layers\.(\d+)\.engram\.embed_tokens")
# vLLM stacks these plain tensors: part of a name -> (module, shard). DeepseekV4Model.load_weights has the same table.
STACKED = {".wq_a.": (".fused_wqa_wkv.", 0), ".compressor.wkv.": (".compressor.fused_wkv_wgate.", 0),
           ".compressor.wgate.": (".compressor.fused_wkv_wgate.", 1), ".attn.wkv.": (".attn.fused_wqa_wkv.", 1),
           ".shared_experts.w1.": (".shared_experts.gate_up_proj.", 0), ".shared_experts.w3.": (".shared_experts.gate_up_proj.", 1)}
_CONSTRUCTION = threading.RLock()


def register_dsv41():
    from . import config
    try:
        from vllm import ModelRegistry
    except ImportError:  # vLLM's layers without its model registry: nothing can be served.
        return
    config.register_sidecar_binding("dsv41_engram", _engram_binding)
    for name in ARCHITECTURES:
        ModelRegistry.register_model(name, f"{__name__}:PqxDeepseekV41ForCausalLM")


def _engram_binding(model_dir, table):
    from .config import SidecarBinding

    if ENGRAM_OWNER.fullmatch(table.prefix):
        companions = ("head_bias", "head_offsets", "head_vocab_sizes", "layer_multipliers")
        return SidecarBinding(table.prefix, frozenset((*table.shard_names, *(f"{table.prefix}.{c}" for c in companions))), "dsv41_engram")


def names_mapper():
    """Artifact names to modules of vLLM's wrapper. Its own mapper knows head.weight and no plane of a quantized lm_head."""
    from vllm.model_executor.models.utils import WeightsMapper

    return WeightsMapper(orig_to_new_prefix={"layers.": TEXT + "layers.", "embed.": TEXT + "embed_tokens.", "norm.": TEXT + "norm.",
                                             "lm_head.": "language_model.lm_head."},
                         orig_to_new_substr={".shared_experts.w2.": ".shared_experts.down_proj."})


def check_engine(vllm_config, topology):
    """Check the engine after checkpoint validation and before model construction and device binding."""
    from .config import host_steps_can_run

    model, parallel, cache_config = vllm_config.model_config, vllm_config.parallel_config, vllm_config.cache_config
    require(ARCHITECTURE in model.architectures,
            f"vLLM keys the Engram, KV and graph settings of DeepSeek V4.1 on its architecture name: config.json must have [{ARCHITECTURE!r}]")
    require(vllm_config.quant_config.release is not None and vllm_config.load_config.load_format == LOAD_FORMAT,
            f"DeepSeek V4.1 serves a pinned release: set {RELEASE_ENV} and --load-format {LOAD_FORMAT}")
    formats = {leaf.quant_format for leaf in vllm_config.quant_config.checkpoint.leaves.values()}
    if (MXFP4 in formats or MXL1 in formats) and parallel.enable_expert_parallel:
        require_mx_ep(parallel.tensor_parallel_size * parallel.data_parallel_size)
    if MXL1 in formats:
        from .ops import require_mxl1
        require_mxl1(torch.get_default_device())
        if any(s.quant_format == MXL1 and ".experts." in s.name for s in vllm_config.quant_config.checkpoint.leaves.values()):
            mode = vllm_config.compilation_config.cudagraph_mode
            require(model.enforce_eager or mode is None or mode.name == "NONE",
                    "MXL1 expert grouping requires --enforce-eager or cudagraph_mode NONE")
    if not formats.isdisjoint(MX_FORMATS):
        device = torch.get_default_device()
        require(device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 1), "DSV4.1 MX requires SM121")
    require(model.multimodal_config is None or model.multimodal_config.get_limit_per_prompt("image") == 0,
            "a PQX DeepSeek V4.1 artifact holds the text model only; pass --language-model-only")
    use_uva = EngramUvaPolicy.from_env().mode == "pinned_host_uva"
    require(not use_uva or topology.is_uma is False, "Engram UVA: uma_prohibited")
    device_reads = use_uva and parse_embed_mode(os.environ.get(EMBED_MODE_ENV)) not in ("nvme", "rdma")
    require(host_steps_can_run(vllm_config) or device_reads,
            "the model reads rows from files in each step, which a full CUDA graph cannot do: pass --enforce-eager, "
            "or --compilation-config '{\"cudagraph_mode\": \"PIECEWISE\", \"use_breakable_cudagraph\": true}'")
    share = cache_config.gpu_memory_utilization
    require(topology.is_uma is not True or share is not None and share < 1.0,
            "device memory is host memory here, and vLLM's KV cache may take all of it: pass --gpu-memory-utilization below 1.0")
    engram = getattr(vllm_config, "engram_config", None)
    require(not getattr(engram, "peer_group_size", 0) and getattr(engram, "peer_group_store", None) is None,
            "the Engram rows come from the files of the release; a vLLM peer group would hold another copy. Remove peer_group_size")
    for bad, what in ((parallel.data_parallel_size > 1 or parallel.prefill_context_parallel_size > 1, "data or prefill context parallelism"),
                      (parallel.use_ubatching, "microbatches"), (parallel.enable_eplb, "EPLB"), (vllm_config.lora_config, "LoRA"),
                      (vllm_config.speculative_config, "speculative decoding"),
                      ((getattr(vllm_config, "additional_config", None) or {}).get("decode_backend", "auto") != "auto", "a specialized decode backend")):
        require(not bad, f"PQX DeepSeek V4.1 does not support {what}")


def refuse_resident_tables(vllm_config, topology):
    """vLLM's own model allocates every Engram row. On unified memory that is the memory of the model."""
    text, engram = vllm_config.model_config.hf_config, getattr(vllm_config, "engram_config", None)
    if topology.is_uma is not True or getattr(engram, "peer_group_store", None) is not None:
        return
    dim = getattr(text, "engram_head_dim", 0)
    size = sum(getattr(text, "engram_num_embeddings", None) or ()) * (dim + dim // 32)
    require(size < topology.device_total_bytes, f"the Engram tables take {size} B, and this unified memory has {topology.device_total_bytes} B: "
                                                f"serve a PQX release, which reads the rows from its files")


def assign_stages(cfg, text):
    """Tell the config which leaves other pipeline stages own. vLLM's own split decides. Returns the layers of this stage."""
    from vllm.distributed import get_pp_group
    from vllm.distributed.utils import get_pp_indices

    group, layers = get_pp_group(), text["num_hidden_layers"]
    rank, size = group.rank_in_group, group.world_size
    spans = [range(*get_pp_indices(layers, r, size)) for r in range(size)]
    ends = {TEXT + "embed_tokens": 0, TEXT + "norm": size - 1, "language_model.lm_head": size - 1}
    others = {}
    for name in cfg.checkpoint.leaves:
        if name in cfg.excluded_leaves:
            continue
        found = LAYER.match(name + ".")
        stage = next((r for r, span in enumerate(spans) if int(found[1]) in span), None) if found else ends.get(name)
        require(stage is not None, f"{name} is on no pipeline stage of a model with {layers} layers")
        if stage != rank:
            others.setdefault(stage, []).append(name)
    for stage, names in others.items():
        cfg.assign_stage(names, f"pipeline stage {stage}")
    return spans[rank]


def align_router_bias(cfg, text, hf_config):
    """vLLM creates the router bias of image tokens when the config names a vision tower. A text artifact can omit both."""
    stored = {int(LAYER.match(leaf.name)[1]) for leaf in cfg.checkpoint.leaves.values()
              if leaf.name.endswith(".ffn.gate") and any(k.endswith(".bias_vl") for k in leaf.stored_tensors)}
    require(not stored or stored == set(range(text["num_hidden_layers"])) and hf_config.vision_n_layers > 0,
            f"bias_vl is stored for {len(stored)} of {text['num_hidden_layers']} layers, and the config names {hf_config.vision_n_layers} vision layers")
    if not stored:
        hf_config.vision_n_layers = 0


def open_engram(cfg, text, layers):
    """owner -> source of each table that a layer of this stage reads. The release names the file and its digest:
    a ring sidecar of the config, or engram/L<layer>.safetensors with the planes of the source checkpoint."""
    local, tier = [n for n in text["engram_layer_ids"] if n in layers], parse_engram_mode(os.environ.get(ENGRAM_MODE_ENV))
    if not local:
        return {}
    device, ext = torch.get_default_device(), None
    policy = EngramUvaPolicy.from_env()
    rings = {table.prefix: table.k for table in cfg.checkpoint.sidecar_specs}
    rates = {n: rings.get(f"layers.{n}.engram.embed_tokens") for n in local}
    use_uva = policy.mode == "pinned_host_uva"
    require(not use_uva or all(k is None for k in rates.values()), "Engram UVA requires e4m3_ue8m0, ring refused")
    inventory = {k: table_specs(text, engram_k=k) for k in set(rates.values())}
    specs = {n: inventory[k][f"L{n}"] for n, k in rates.items()}
    if use_uva:
        try:
            import vllm.distributed as dist
        except ModuleNotFoundError:
            dist = None
        ready = dist is not None and getattr(dist, "model_parallel_is_initialized", lambda: True)()
        tp_size = dist.get_tensor_model_parallel_world_size() if ready else 1
        require(tp_size == 1, "Engram UVA currently requires TP=1 until ranks share one host allocation")
        topology = detect_host_topology(device=device)
        require_discrete_uva_capability(device, topology=topology)
        sizes = [s.rows * s.row_bytes for s in specs.values()]
        for size in sizes:
            reason = policy.refusal(size, topology.host_free_bytes)
            if reason:
                raise RuntimeError(f"Engram UVA: {reason}")
        if parse_embed_mode(os.environ.get(EMBED_MODE_ENV)) == "host_ram":
            embed = inventory[None]["embed"]
            sizes.append(embed.rows * embed.row_bytes)
        require(sum(map(_pinned_alloc_bytes, sizes)) + policy.min_host_free_bytes <= topology.host_free_bytes,
                "Engram UVA: insufficient_host_memory for all pinned allocations")
    elif device.type == "cuda":
        import pqx_ext as ext
    files, digests, sources = {}, {}, {}
    with ExitStack() as cleanup:
        for layer in local:
            owner = f"layers.{layer}.engram.embed_tokens"
            name = cfg.checkpoint.sidecar_files.get(owner, f"engram/L{layer}.safetensors")
            digests[layer] = cfg.release.digest(name)
            files[layer] = table_source(cfg.release, name, tier)
            if type(files[layer]) is VerifiedFile:
                cleanup.callback(files[layer].close)
        if use_uva:
            for layer in local:
                table = OpenTable(files[layer], specs[layer], digests[layer], tier)
                source = UvaEngramRowSource.from_open_table(table, layer, device=device, topology=topology, policy=policy)
                cleanup.callback(source.close)
                sources[source.owner] = source
            cleanup.pop_all()
            return sources
        tables = open_tables(specs, files, digests, tier=tier, device=device, ext=ext)
        for table in tables.values():
            cleanup.callback(table.close)
        sources = {(source := FileRowSource(table, layer)).owner: source for layer, table in tables.items()}
        cleanup.pop_all()
        return sources


def join_experts(routed, shared, reduce, *, partial):
    """The end of a MoE layer: FP32 sums of this rank in, one BF16 tensor out. reduce adds the ranks, or is None for one rank.

    The reference model adds complete BF16 outputs of routed experts in FP32, adds the ranks, adds the complete BF16 output
    of the shared expert, and casts one time. vLLM splits the shared expert over the ranks, so its sum is completed in the
    same message and rounded before the addition. With partial, nothing is rounded before the one cast at the end."""
    require(routed.dtype == torch.float32 and (shared.dtype == torch.float32 or not partial and reduce is None), "expert sums must be FP32")
    if partial:
        total = routed + shared
        return (total if reduce is None else reduce(total)).to(torch.bfloat16)
    if reduce is not None:
        routed, shared = reduce(torch.cat((routed, shared), -1)).chunk(2, -1)
    return (routed + shared.to(torch.bfloat16)).to(torch.bfloat16)


class SwiGlu(torch.nn.Module):
    """BF16(silu(min(gate, limit)) * clamp(up, -limit, limit)) with one cast, as in the reference. The kernel behind vLLM's
    SiluAndMulWithClamp also casts silu(gate), so a shared expert would be rounded one time more than the routed ones."""

    def __init__(self, limit, rows):
        super().__init__()
        self.limit = limit
        self.register_buffer("rows", torch.zeros(rows, dtype=torch.int32), persistent=False)  # Every row holds a token.

    def forward(self, x):
        if x.is_cuda:
            from vllm.model_executor.layers.fused_moe.utils import swiglu_limit_func

            flat = x.reshape(-1, x.shape[-1])
            out = flat.new_empty((flat.shape[0], flat.shape[1] // 2))
            swiglu_limit_func(out, flat, self.limit, topk_ids=self.rows[:flat.shape[0]])  # With rows, a kernel that keeps FP32.
            return out.view(*x.shape[:-1], -1)
        gate, up = x.float().chunk(2, -1)
        return (torch.nn.functional.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit)).to(x.dtype)


def joined_moe(base, *, partial):
    """vLLM's MoE layer with the sum above. Its runner would add and reduce in the dtype of the activations."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import _unpack

    class JoinedMoE(base):
        def __init__(self, vllm_config, *args, **kwargs):
            super().__init__(vllm_config, *args, **kwargs)
            require(self.reduce_results and not self.use_sequence_parallel and not self.use_native_mega_moe
                    and self.experts.routed_scaling_factor == 1.0 and self.experts.routed_output_transform is None,
                    f"{self.prefix}: the expert sums end in this layer, with the routing scale already in the weights")
            self.shared_experts.act_fn = SwiGlu(float(self.swiglu_limit), vllm_config.scheduler_config.max_num_batched_tokens)
            if self.tp_size > 1 or partial:
                _fp32_output(self.shared_experts.down_proj, f"{self.prefix}.shared_experts.down_proj")

        def _forward_fused_moe(self, hidden_states, input_ids=None):
            # The body of the runner's custom op, as in vLLM's own forward_unfinalized: both sums, before any reduction.
            shared, routed = _unpack(self.experts._forward_impl(hidden_states, hidden_states, hidden_states, input_ids))
            return join_experts(routed, shared, tensor_model_parallel_all_reduce if self.tp_size > 1 else None,
                                partial=partial).view(hidden_states.shape)

    return JoinedMoE


def _fp32_output(layer, name):
    from .linear import PqxLinearMethod

    method = layer.quant_method
    require(isinstance(method, PqxLinearMethod) and all(s.quant_format in ("urtq1", "bf16", MXFP8, MXL1) for s in method.leaf_specs),
            f"{name} requires a projection with FP32 output")
    method.out_fp32 = True


@contextmanager
def replaced(module, **classes):
    """Build with other classes behind the names of vLLM's model module. One construction at a time."""
    with _CONSTRUCTION:
        saved = {name: getattr(module, name) for name in classes}
        vars(module).update(classes)
        try:
            yield
        finally:
            vars(module).update(saved)


class _PqxDeepseekV41:
    _model_module = None  # The module with vLLM's text model on NVIDIA, or None on ROCm.
    engram_steps = None

    def __init__(self, *, vllm_config, prefix=""):
        from .config import PqxConfig

        cfg, device = vllm_config.quant_config, torch.get_default_device()
        topology = detect_host_topology(device=device if device.type == "cuda" else "cpu")
        if not isinstance(cfg, PqxConfig):
            refuse_resident_tables(vllm_config, topology)
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            return
        if self._model_module is None:
            raise NotImplementedError("PQX has no adapter for DeepSeek V4.1 on ROCm: that model projects wo_a with kernels of its own "
                                      "and keeps the Engram tables resident")
        check_engine(vllm_config, topology)
        boundary = next(iter(cfg.checkpoint.must_understand & MOE_BOUNDARY_TOKENS), None)
        require(boundary is not None and not cfg._tied, f"a DeepSeek V4.1 artifact declares one of {sorted(MOE_BOUNDARY_TOKENS)} and has an lm_head of its own")
        text = json.loads(cfg.release.read("config.json"))["text_config"]
        cfg.apply_vllm_mapper(names_mapper())
        layers = assign_stages(cfg, text)
        align_router_bias(cfg, text, vllm_config.model_config.hf_config)
        self.__dict__["_pqx_tables"] = sources = open_engram(cfg, text, layers)
        module, steps, cfg.joins_moe_fp32 = self._model_module, Steps(), True

        class Head(module.ParallelLMHead):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, quant_config=cfg, **kwargs)

        with replaced(module, Engram=tiered_engram(module.Engram, sources, steps), ParallelLMHead=Head,
                      DeepseekV4MoE=joined_moe(module.DeepseekV4MoE, partial=boundary != MOE_REFERENCE_TOKEN)):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.__dict__.update(engram_steps=steps, _pqx_config=cfg)
        self.hf_to_vllm_mapper = names_mapper()
        for name in ("image_start", "image_end", "image_newline"):  # Vectors of the vision tower, which is not built.
            setattr(self, name, None)
        for layer in layers:
            engram = self.language_model.model.layers[layer].engram
            require(engram is None or isinstance(engram.embed_tokens, TieredTable), f"layer {layer} has a resident Engram table")
        self._fp32_logits()

    def close(self):
        if self.engram_steps is not None:
            self.engram_steps.abandon()
        steps = [source.close for source in self.__dict__.get("_pqx_tables", {}).values()]
        model = getattr(getattr(self, "language_model", None), "model", None)
        embed = getattr(model, "embed_tokens", None)
        close = getattr(getattr(embed, "quant_method", None), "close", None)
        if callable(close):
            steps.append(lambda: close(embed))
        run_all(steps)

    def _fp32_logits(self):
        """The reference computes logits in FP32. vLLM rounds them to the model dtype, and cannot widen a quantized head."""
        text = self.language_model
        if isinstance(text.lm_head, self._model_module.PPMissingLayer):
            return
        ck = self._pqx_config.checkpoint
        head = ck.leaves["language_model.lm_head"]
        if head.quant_format == "urtq1" or ck.declares_bf16(head):
            _fp32_output(text.lm_head, "lm_head")
            text.logits_processor.head_dtype = None  # The head method returns FP32 by itself.
        else:
            text.logits_processor.head_dtype = torch.float32

    def get_model_state_cls(self):
        base = super().get_model_state_cls()
        return base if self.engram_steps is None else step_state(base, self.engram_steps)

    def forward(self, *args, **kwargs):
        try:
            return super().forward(*args, **kwargs)
        except BaseException:
            if self.engram_steps is not None:
                self.engram_steps.abandon()
            raise

    def load_weights(self, weights):
        cfg = self.__dict__.get("_pqx_config")
        if cfg is None:
            return super().load_weights(weights)
        targets, raw = dict(self.named_parameters(remove_duplicate=False)), {}

        def active():
            for key, tensor in weights:
                leaf = cfg._raw_leaves.get(split_tensor_key(key)[0])
                if key in cfg.checkpoint.pad_tensors or leaf is not None and (leaf.name in cfg.excluded_leaves or key in cfg._remote_keys):
                    continue
                require(leaf is not None and key in leaf.stored_tensors, f"unexpected tensor {key}")
                if leaf.quant_format not in LEAF_TRELLIS_FORMATS and leaf.quant_format not in (*MX_FORMATS, MXL1):
                    name, shard = leaf.name + key[len(leaf.raw_name):], None
                    for part, (stack, index) in STACKED.items():
                        if part in name and name not in targets:
                            name, shard = name.replace(part, stack), index
                    if shard is not None and leaf.name not in cfg._claimed_leaves:
                        cfg.register_stacked_raw(name, (key,))
                    raw[key] = name, shard
                yield key, tensor

        loaded = super().load_weights(cfg.get_checkpoint_weight_mapper().apply(active()))
        for key, (name, shard) in raw.items():
            if key in cfg.written_keys or key in cfg.discarded_keys:
                continue
            require(name in loaded and name in targets, f"{key} was not loaded into {name}")
            shared = sum(cfg._elements(k) for k, (n, _) in raw.items() if n == name)
            cfg.record_write(key, name, shard, held=targets[name].numel() * cfg._elements(key) // shared)
        for source in self._pqx_tables.values():
            owner = f"language_model.model.{source.owner}"
            if owner in cfg.sidecar_bindings:
                cfg.mark_sidecar_bound(owner, cfg.sidecar_bindings[owner].tensor_keys)
        cfg.verify_complete_consumption(self, require_writes=True)
        return loaded


@cache
def _build(rocm):
    if rocm:
        from vllm.models.deepseek_v41.amd import vl_model as vl
        text = None
    else:
        from vllm.models.deepseek_v41.nvidia import model as text, vl_model as vl

    @vl.MULTIMODAL_REGISTRY.register_processor(vl.DeepseekV4VLMultiModalProcessor, info=vl.DeepseekV4VLProcessingInfo,
                                               dummy_inputs=vl.DeepseekV4VLDummyInputsBuilder)
    class PqxDeepseekV41ForCausalLM(_PqxDeepseekV41, vl.DeepseekV41ForCausalLM):
        _model_module = text

    return PqxDeepseekV41ForCausalLM


def __getattr__(name):
    if name != "PqxDeepseekV41ForCausalLM":
        raise AttributeError(name)
    from vllm.platforms import current_platform

    return _build(bool(current_platform.is_rocm()))
