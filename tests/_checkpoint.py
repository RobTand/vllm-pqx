import json
import re
import struct

from vllm_pqx.spec_ext import URTQ1_MARKER

NAME = "model.layers.0.self_attn.q_proj"
PAD = "__pqx_pad__.000000"
MODEL = "model.safetensors"
INDEX = "model.safetensors.index.json"
QCFG = "quantization_config.json"


def dense(name=NAME, k=3, *, d=128, n=128, scale="fp16"):
    words = int(16 * k)
    tag = "BF16" if scale == "bf16" else "F16"
    return {
        name + ".ext.trellis": ("I16", [d // 16, n // 16, words], bytes(d * n // 256 * words * 2)),
        name + ".su": (tag, [d], bytes(d * 2)),
        name + ".sv": (tag, [n], bytes(n * 2)),
        name + ".urtq1": ("I32", [], struct.pack("<I", URTQ1_MARKER)),
    }


def shard(path, tensors, edit=None):
    header, data = {}, bytearray()
    for key, (dtype, shape, block) in tensors.items():
        start = len(data)
        data.extend(block)
        header[key] = dict(shape=shape, dtype=dtype, data_offsets=[start, len(data)])
    if edit:
        edit(header)
    payload = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + data)
    return len(data)


def write(root, tensors=None, *, extended=True, index=False, tokens=(),
          changes=None, config=None, edit=None, extra=None):
    tensors = dense() if tensors is None else tensors
    has_urtq1 = any(key.endswith(".urtq1") for key in tensors)
    has_bf16_urtq1 = any(
        key.endswith(".su") and tensors[key][0] == "BF16" and (key[:-3] + ".urtq1") in tensors
        for key in tensors
    )
    required = list(tokens)
    if has_urtq1:
        required.extend(("urtq1", "custom_rotation"))
    if has_bf16_urtq1:
        required.append("bf16_scales")
    summary = dict(
        quant_method="pqx",
        format_version="1.0",
        compat_profile="pqx-1.0",
        bits=3.25,
        codebook="urtq1_cubic" if has_urtq1 else "none",
        must_understand=sorted(set(required)),
    )
    summary.update(changes or {})
    (root / "config.json").write_text(json.dumps(dict(quantization_config=summary, **(config or {}))))
    storage = descriptors(tensors)
    if edit:
        edit(storage)
    (root / QCFG).write_text(json.dumps(dict(summary, tensor_storage=storage)))
    size = shard(root / MODEL, tensors | (extra or {}))
    if index:
        (root / INDEX).write_text(json.dumps(dict(metadata=dict(total_size=size),
                                                 weight_map=dict.fromkeys(tensors, MODEL))))
    return root


def descriptors(tensors):
    storage = {}
    for key, (dtype, shape, data) in tensors.items():
        if key.startswith("__pqx_pad__."):
            continue
        name, _, suffix = re.sub(r"\.(ext|shard_[0-9]+)\.", ".", key).rpartition(".")
        leaf = storage.setdefault(name, {"stored_tensors": {}})
        leaf["stored_tensors"][key] = dict(dtype=dtype, shape=shape, n_bytes=len(data))
        if suffix == "trellis" and len(shape) == 3 and (name + ".urtq1") in tensors:
            scale_dtype = "bf16" if tensors.get(name + ".su", ("F16",))[0] == "BF16" else "fp16"
            leaf.update(
                quant_format="urtq1",
                codebook="urtq1_cubic",
                bits_per_weight=shape[2] / 16,
                rotation=dict(kind="none", block_size=0, sides="none", scale_dtype=scale_dtype),
            )
    return storage


def change(path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj))


def configured(runtime, root):
    config = runtime.config.from_config(json.loads((root / "config.json").read_text())["quantization_config"])
    config.maybe_update_config(str(root))
    return config


def ple_table(prefix="ple", *, fmt="pqx_ngram_trellis", split=True, update=None):
    """Return the tensors and the header metadata of one PLE table."""
    data = {f"{prefix}.head_bias": ("F16", [1, 32], bytes(64)),
            f"{prefix}.head_offsets": ("I64", [1], bytes(8)),
            f"{prefix}.head_vocab_sizes": ("I64", [1], bytes(8)),
            f"{prefix}.layer_multipliers": ("I64", [1], bytes(8))}
    if split:
        for i in range(2):
            data[f"{prefix}.shard_{i}.trellis"] = ("I16", [1, 5], bytes(10))
    else:
        data[f"{prefix}.trellis"] = ("I16", [2, 5], bytes(20))
    meta = dict(format=fmt, version="1", codebook="mul1", source="", K="2",
                row_dim="32", rows="2", shard_rows="1" if split else "2")
    meta.update(update or {})
    return data, meta


def ple(root, *, fmt="pqx_ngram_trellis", split=True, misplaced=False, update=None, edit=None):
    data, meta = ple_table(fmt=fmt, split=split, update=update)

    def include(storage):
        storage.update(descriptors(data))
        storage["ple"]["quant_format"] = "mul1_ring"
        if edit:
            edit(storage)

    write(root, dense() | (data if misplaced else {}), index=True, edit=include)
    if not misplaced:
        shard(root / "ngram_embedding.safetensors", data, lambda h: h.update(__metadata__=meta))
    return data
