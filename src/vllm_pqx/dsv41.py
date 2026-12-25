"""DeepSeek-V4.1 on the vLLM model: the names of its fixed tensors, and Engram rows from a tiered source."""

from contextlib import contextmanager
from typing import Protocol

import torch
from torch import nn

from .spec import AuxiliaryGroupSpec, AuxiliaryTensorSpec, register_model_auxiliary
from .spec_ext import require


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
    """One Engram table behind any tier (resident, NVMe, RDMA). WS-A implements it and owns the identity of the table bytes."""

    owner: str                                                       # the exact checkpoint owner, `layers.1.engram.embed_tokens`
    rows: int
    dim: int

    def start(self, row_ids: torch.Tensor) -> object:
        """Start the read of row_ids [T, heads] in order, duplicates included. Return a ticket for this request only."""

    def finish(self, ticket: object, out: torch.Tensor) -> None:
        """Publish the rows of the ticket as BF16 [T, heads, dim] into out, in stream order, or raise."""


class TieredTable(nn.Module):
    """What the vLLM Engram layer reads from its table module when no row is resident. Each rank reads every hash head."""

    tp_size = dp_size = 1
    cpu_offload = packed_fp4 = False

    def __init__(self, source, heads):
        super().__init__()
        self.source, self.dim = source, source.dim
        self.n_hash_cols = self.part_n_hash_cols = heads


def tiered_engram(base, sources):
    """A subclass of the vLLM Engram layer that reads each table from sources[owner]. It keeps wkv, the gates and the staging buffer."""

    class TieredEngram(base):
        def __init__(self, *args, prefix, **kwargs):
            self.__dict__["_owner"] = prefix.removeprefix("model.") + ".embed_tokens"
            super().__init__(*args, prefix=prefix, **kwargs)
            self._ticket = None

        def _create_embedding(self, layout, layer_hash_index):
            source = sources.get(self._owner)
            require(source is not None and source.owner == self._owner, f"no Engram source for {self._owner}")
            require((source.rows, source.dim) == (layout.num_embeddings[layer_hash_index], layout.head_dim),
                    f"{self._owner} source has {(source.rows, source.dim)} rows and width")
            return TieredTable(source, (layout.max_ngram_size - 1) * layout.n_heads)

        def prepare_embeddings(self, hash_ids):
            require(not torch.compiler.is_compiling() and not (hash_ids.is_cuda and torch.cuda.is_current_stream_capturing()),
                    f"{self._owner} tiered rows need an eager step")
            require(self._ticket is None, f"{self._owner} has an unread request")
            self._ticket = hash_ids.shape[0], self.embed_tokens.source.start(hash_ids)

        def _ready_rows(self, num_tokens):
            ticket, self._ticket = self._ticket, None
            require(ticket is not None and ticket[0] == num_tokens, f"{self._owner} has no request for {num_tokens} tokens")
            out = self.staged_rows[:num_tokens]
            self.embed_tokens.source.finish(ticket[1], out)
            return out

    return TieredEngram


@contextmanager
def tiered_engram_layers(model_module, sources):
    """Build the model inside this context: its Engram layers then read their tables from `sources`."""
    base = model_module.Engram
    model_module.Engram = tiered_engram(base, sources)
    try:
        yield
    finally:
        model_module.Engram = base


register_model_auxiliary("deepseek_v41", auxiliary_groups)
