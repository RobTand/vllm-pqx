"""DeepSeek-V4.1 on the vLLM model: the names of its fixed tensors, and Engram rows from a tiered source."""

import logging
from typing import Protocol

import torch
from torch import nn

from .spec import AuxiliaryGroupSpec, AuxiliaryTensorSpec, register_model_auxiliary
from .spec_ext import require

logger = logging.getLogger(__name__)


def auxiliary_groups(text):
    """The multi-tensor leaves of `layers.*` that are neither a weight nor a trellis, from the text config."""
    hc, dim = text["hc_mult"], text["hidden_size"]
    mix = (2 + hc) * hc
    f32 = lambda *shape: AuxiliaryTensorSpec("F32", shape)
    for i in range(text["num_hidden_layers"]):
        yield AuxiliaryGroupSpec(f"layers.{i}", {f"hc_{part}_{name}": f32(*shape) for part in ("attn", "ffn")
                                                 for name, shape in (("fn", (mix, hc * dim)), ("base", (mix,)), ("scale", (3,)))})
        yield AuxiliaryGroupSpec(f"layers.{i}.attn", {"attn_sink": f32(text["num_attention_heads"])})
    for i in text["engram_layer_ids"]:
        yield AuxiliaryGroupSpec(f"layers.{i}.engram", {k: AuxiliaryTensorSpec("BF16", (hc, dim)) for k in ("q_weight", "k_weight")})


class EngramRowSource(Protocol):
    """One Engram table behind any tier. dsv41_tables.FileRowSource implements it and owns the identity of the table bytes."""

    owner: str                                                       # the exact owner, `layers.1.engram.embed_tokens`
    rows: int
    dim: int

    def start(self, row_ids: torch.Tensor, first_head: int = 0) -> object:
        """Start the read of row_ids [T, heads] in order, duplicates included. Column 0 is hash head `first_head`.
        File reads refuse graph capture. Return a ticket for this request only."""

    def finish(self, ticket: object, out: torch.Tensor) -> None:
        """Publish the rows of the ticket as BF16 [T, heads, dim] into out, in stream order, or raise."""

    def cancel(self, ticket: object) -> None:
        """End the read of a ticket that nobody will finish."""


class Steps:
    """The step that the engine runs. The model state opens it before each forward pass, outside of every graph, so a read
    that an earlier step left is ended there, and no layer can publish rows of another step."""

    def __init__(self):
        self.number, self.layers = 0, []

    def begin(self):
        self.number += 1
        self.abandon()

    def abandon(self):
        """End every read that a failed or cancelled step has started."""
        for layer in self.layers:
            layer.abandon()


class TieredTable(nn.Module):
    """What the vLLM Engram layer reads from its table module when no row is resident. Each TP rank reads an equal part
    of the hash heads, and `Engram.embed` gathers the parts in rank order."""

    dp_size = 1
    cpu_offload = packed_fp4 = False
    _packed = None                                                   # vLLM collapses the huge pages of a host table only

    def __init__(self, source, heads):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        super().__init__()
        self.source, self.dim, self.tp_size = source, source.dim, get_tensor_model_parallel_world_size()
        require(heads % self.tp_size == 0, f"{source.owner} has {heads} hash heads for {self.tp_size} ranks")
        self.n_hash_cols, self.part_n_hash_cols = heads, heads // self.tp_size
        self.head_start = get_tensor_model_parallel_rank() * self.part_n_hash_cols


def tiered_engram(base, sources, steps):
    """A subclass of the vLLM Engram layer that reads each table from sources[owner]. It keeps wkv, the gates and the staging buffer.
    In a breakable graph both file steps run between the segments. In a full graph the source refuses."""
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, eager_break_during_capture

    device_only = all(getattr(s, "supports_cuda_graph", False) for s in sources.values())
    between_segments = (lambda fn: fn) if device_only else eager_break_during_capture

    class TieredEngram(base):
        def __init__(self, *args, prefix, **kwargs):
            # The owner is the artifact's name of the table: no model or wrapper prefix.
            self.__dict__["_owner"] = prefix[prefix.rindex("layers."):] + ".embed_tokens"
            super().__init__(*args, prefix=prefix, **kwargs)
            self._ticket = None                                      # (step, tokens, ticket of the source)
            steps.layers.append(self)

        def _create_embedding(self, layout, layer_hash_index):
            source = sources.get(self._owner)
            require(source is not None and source.owner == self._owner, f"no Engram source for {self._owner}")
            require((source.rows, source.dim) == (layout.num_embeddings[layer_hash_index], layout.head_dim),
                    f"{self._owner} source has {(source.rows, source.dim)} rows and width")
            return TieredTable(source, (layout.max_ngram_size - 1) * layout.n_heads)

        def abandon(self):
            """End the open read, if there is one. Its slabs are free afterwards and its late bytes reach no one."""
            ticket, self._ticket = self._ticket, None
            if ticket is not None:
                try:
                    self.embed_tokens.source.cancel(ticket[2])
                except Exception as exc:                              # the reads have ended, and nobody waits for their rows
                    logger.warning("%s: an abandoned read had failed: %s", self._owner, exc)

        @between_segments
        def prepare_embeddings(self, hash_ids):
            self.abandon()
            table = self.embed_tokens
            part = hash_ids[:, table.head_start:table.head_start + table.part_n_hash_cols]
            if not device_only and BreakableCUDAGraphCapture.is_active():                # a capture records the hash kernel and does not run it: no ID exists yet
                part = torch.full_like(part, -1)                     # vLLM's own dummy ID. Each replay reads the real ones.
            self._ticket = steps.number, len(part), table.source.start(part, table.head_start)

        @between_segments
        def _publish(self, out):
            step, tokens, ticket = self._ticket or (None, 0, None)
            if (step, tokens) != (steps.number, len(out)):
                self.abandon()
                raise ValueError(f"{self._owner} has no request for {len(out)} tokens of step {steps.number}, only {tokens} of step {step}")
            self._ticket = None
            self.embed_tokens.source.finish(ticket, out)

        def _ready_rows(self, num_tokens):
            self._publish(out := self.staged_rows[:num_tokens])
            return out

    return TieredEngram


def step_state(base, steps):
    """The model state of vLLM's runner, which opens a step before each forward pass and before each capture."""

    class PqxModelState(base):
        def prepare_inputs(self, *args, **kwargs):
            steps.begin()
            return super().prepare_inputs(*args, **kwargs)

        def prepare_dummy_inputs(self, *args, **kwargs):
            steps.begin()
            return super().prepare_dummy_inputs(*args, **kwargs)

    return PqxModelState


register_model_auxiliary("deepseek_v41", auxiliary_groups)
