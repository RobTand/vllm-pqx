"""A small DeepSeek V4.1 release: the 40 layers and the names of the released model, with small dimensions and two raw
Engram tables in files of their own."""

import hashlib
import json
import struct

import torch

import _oracle
from _checkpoint import QCFG, descriptors, shard
from _urtq1 import checkpoint, descriptor
from vllm_pqx.dsv41 import auxiliary_groups
from vllm_pqx.dsv41_tables import table_specs
from vllm_pqx.spec_ext import URTQ1_MARKER

PRIMES = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157]
SMALL = dict(vocab_size=256, hidden_size=128, moe_intermediate_size=64, num_attention_heads=64, head_dim=512, qk_rope_head_dim=64, q_lora_rank=32,
             o_lora_rank=16, n_routed_experts=8, num_experts_per_tok=3, index_n_heads=32, index_head_dim=128, engram_vocab_size=100, engram_n_heads=2,
             engram_head_dim=32, engram_compressed_vocab_size=50, engram_num_embeddings=[sum(PRIMES[:6]), sum(PRIMES[6:])], num_nextn_predict_layers=0)
WIRE = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16", torch.int16: "I16", torch.int32: "I32", torch.uint8: "U8"}


def raw(t):
    return WIRE[t.dtype], list(t.shape), t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def text_config(released, **changes):
    return released | SMALL | changes


def one_layer():
    return text_config(dict(hc_mult=2, num_hidden_layers=1, o_groups=8, compress_ratios=[1],
                            kv_source_layer_ids=[], index_source_layer_ids=[], engram_layer_ids=[0],
                            engram_max_ngram_size=4), engram_num_embeddings=[sum(PRIMES[:6])])


class Content:
    """Seeded tensors. A leaf has the same content on every rank that builds the release."""

    def __init__(self, seed=0):
        self.g = torch.Generator().manual_seed(seed)

    def urtq1(self, name, k, n, rate=2, scale=1.0):
        side = lambda size: (torch.rand(size, generator=self.g) * scale + 0.1).half()
        words = torch.randint(-32768, 32768, (k // 16, n // 16, int(16 * rate)), dtype=torch.int16, generator=self.g)
        return {f"{name}.ext.trellis": raw(words), f"{name}.su": raw(side(k)), f"{name}.sv": raw(side(n)),
                f"{name}.urtq1": raw(torch.tensor(URTQ1_MARKER, dtype=torch.int32))}

    def plain(self, name, *shape, dtype=torch.bfloat16):
        return {name: raw(torch.randn(shape, generator=self.g).to(dtype) * 0.1)}


def body(text, *, head=True, bias_vl=False, content=None):
    """(tensors, URTQ1 descriptors) of the released names, as DSV41_TENSOR_MAP lists them."""
    c, data, rates = content or Content(), {}, {}
    H, I, Q, D, heads, G, O = (text[k] for k in ("hidden_size", "moe_intermediate_size", "q_lora_rank", "head_dim", "num_attention_heads", "o_groups", "o_lora_rank"))

    def leaf(name, k, n, rate=2):
        data.update(c.urtq1(name, k, n, rate))
        rates[name] = descriptor(rate)

    for i in range(text["num_hidden_layers"]):
        a, f, ratio = f"layers.{i}.attn", f"layers.{i}.ffn", text["compress_ratios"][i]
        leaf(f"{a}.wq_a", H, Q), leaf(f"{a}.wkv", H, D), leaf(f"{a}.wq_b", Q, heads * D), leaf(f"{a}.wo_b", G * O, H)
        for g in range(G):
            leaf(f"{a}.wo_a.g{g}", heads * D // G, O, 2 + g % 2)
        for e in range(text["n_routed_experts"]):
            for role, k, n in (("w1", H, I), ("w3", H, I), ("w2", I, H)):
                leaf(f"{f}.experts.{e}.{role}", k, n, 1 + e % 2 / 2)
        for role, k, n in (("w1", H, I), ("w3", H, I), ("w2", I, H)):
            leaf(f"{f}.shared_experts.{role}", k, n)
        data.update(c.plain(f"{f}.gate.weight", text["n_routed_experts"], H))
        for bias in ("e_score_correction_bias", *(("bias_vl",) if bias_vl else ())):
            data.update(c.plain(f"{f}.gate.{bias}", text["n_routed_experts"], dtype=torch.float32))
        for norm, size in ((f"layers.{i}.attn_norm", H), (f"layers.{i}.ffn_norm", H), (f"{a}.q_norm", Q), (f"{a}.kv_norm", D)):
            data.update(c.plain(f"{norm}.weight", size))
        if i in text["kv_source_layer_ids"]:
            data.update(c.plain(f"{a}.compressor.wkv.weight", D, H) | c.plain(f"{a}.compressor.norm.weight", D))
            if ratio > 1:
                data.update(c.plain(f"{a}.compressor.wgate.weight", D, H))
        if i in text["index_source_layer_ids"]:
            qk = text["index_head_dim"]
            data.update(c.plain(f"{a}.indexer.wq_b.weight", text["index_n_heads"] * qk, Q) | c.plain(f"{a}.indexer.weights_proj.weight", text["index_n_heads"], H))
            if i in text["kv_source_layer_ids"]:
                data.update(c.plain(f"{a}.indexer.wk.weight", qk, D) | c.plain(f"{a}.indexer.k_norm.weight", qk))
        if i in text["engram_layer_ids"]:
            inner = (text["engram_max_ngram_size"] - 1) * text["engram_n_heads"] * text["engram_head_dim"]
            data.update(c.plain(f"layers.{i}.engram.wkv.weight", (text["hc_mult"] + 1) * H, inner))
    for group in auxiliary_groups(text):
        for name, t in group.tensors.items():
            data.update(c.plain(f"{group.owner}.{name}", *t.shape, dtype=torch.float32 if t.dtypes == ("F32",) else torch.bfloat16))
    data.update(c.plain("embed.weight", text["vocab_size"], H) | c.plain("norm.weight", H))
    if head:
        leaf("lm_head", H, text["vocab_size"], 6)
    return data, rates


def raw_table(spec, g):
    """The value and scale planes of the source checkpoint."""
    values = torch.randint(0, 127, (spec.rows, spec.dim), dtype=torch.uint8, generator=g)
    scales = torch.randint(110, 130, (spec.rows, spec.dim // 32), dtype=torch.uint8, generator=g)
    return {f"{spec.owner}.weight": ("F8_E4M3", [*values.shape], values.numpy().tobytes()), f"{spec.owner}.scale": ("F8_E8M0", [*scales.shape], scales.numpy().tobytes())}, None


def ring_table(spec, g):
    """A strict ring sidecar in two shards, with one bias for each hash head."""
    rows = torch.randint(-32768, 32768, (spec.rows, 1 + spec.dim * spec.k // 16), dtype=torch.int16, generator=g)
    rows[:, 0] = (torch.rand(spec.rows, generator=g) * 0.2 + 0.01).half().view(torch.int16)
    size = -(-spec.rows // 2)
    data = {f"{spec.owner}.shard_{i}.trellis": raw(part) for i, part in enumerate(rows.split(size))}
    data[f"{spec.owner}.head_bias"] = raw((torch.randn(spec.heads, spec.dim, generator=g) * 0.1).half())
    data |= {f"{spec.owner}.{name}": ("I64", [len(v)], torch.tensor(v).numpy().tobytes()) for name, v in spec.companions.items()}
    return data, dict(format="pqx_ngram_trellis", version="1", codebook="mul1", source="", K=str(spec.k), row_dim=str(spec.dim), rows=str(spec.rows), shard_rows=str(size))


def ring_dequant(packed, k, heads, aux, out, rotate):
    """pqx_ext.ngram_dequant on the CPU: row i uses row i % len(aux) of the bias."""
    assert heads is None and rotate is False and packed.dtype == torch.int16
    out.copy_(torch.stack([torch.from_numpy(_oracle.ring_row(row.numpy(), k, aux[i % len(aux)].numpy())) for i, row in enumerate(packed)]))


def release(root, text, *, boundary="moe_reference_boundaries", rings=False, **kwargs):
    """Write the release and return the digest that pins it. rings declares the tables in the config, else they are raw files."""
    data, rates = body(text, **kwargs)
    g = torch.Generator().manual_seed(5)
    tables = {f"engram/{name}.safetensors": (ring_table if rings else raw_table)(spec, g)
              for name, spec in table_specs(text, engram_k=4 if rings else None).items() if name != "embed"}
    checkpoint(root, data, rates, tokens=("per_expert_mixed_k", *((boundary,) if boundary else ())), index=True, changes=dict(ngram_sidecars=[*tables]) if rings else None,
               config=dict(architectures=["DeepseekV41ForCausalLM"], model_type="deepseek_v41", dtype="bfloat16", tie_word_embeddings=False,
                           text_config=text | dict(tie_word_embeddings=False), vision_config={}))
    (root / "engram").mkdir()
    for file, (table, meta) in tables.items():
        shard(root / file, table, (lambda head, meta=meta: head.update(__metadata__=meta)) if meta else None)
    if rings:
        path = root / QCFG
        config = json.loads(path.read_text())
        for table, _ in tables.values():
            config["tensor_storage"] |= descriptors(table)
        path.write_text(json.dumps(config))
    return pin(root)


def pin(root):
    names = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    text = "".join(f"{hashlib.sha256((root / n).read_bytes()).hexdigest()}  {n}\n" for n in names)
    (root / "SHA256SUMS").write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def table_row(root, layer):
    """row(row ID, hash head) -> the BF16 values, read and decoded with no code of the reader."""
    blob = (root / f"engram/L{layer}.safetensors").read_bytes()
    n, = struct.unpack("<Q", blob[:8])
    planes = {name.split(".embed.")[-1].split(".embed_tokens.")[-1]: (d, blob[8 + n + d["data_offsets"][0]:8 + n + d["data_offsets"][1]])
              for name, d in json.loads(blob[8:8 + n]).items() if name != "__metadata__"}
    if "weight" in planes:
        (w, values), (s, scales) = planes["weight"], planes["scale"]
        return lambda r, head: _oracle.engram_row(values[r * w["shape"][1]:(r + 1) * w["shape"][1]], scales[r * s["shape"][1]:(r + 1) * s["shape"][1]])
    width = planes["shard_0.trellis"][0]["shape"][1]
    rows = torch.frombuffer(bytearray(planes["shard_0.trellis"][1] + planes["shard_1.trellis"][1]), dtype=torch.int16).view(-1, width)
    d, bias = planes["head_bias"]
    bias = torch.frombuffer(bytearray(bias), dtype=torch.half).view(d["shape"])
    k = 16 * (width - 1) // d["shape"][1]
    return lambda r, head: torch.from_numpy(_oracle.ring_row(rows[r].numpy(), k, bias[head].numpy())).to(torch.bfloat16).tolist()
