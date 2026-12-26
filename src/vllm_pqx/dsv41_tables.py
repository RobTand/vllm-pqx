"""The three file-backed tables of DeepSeek V4.1: embed and the two Engram tables, each with its own declared spec."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch

from .release import VerifiedFile
from .row_tables import OpenTable, RowTable, TableSpec
from .spec_ext import require
from .tiering import run_all

BLOCKED = -1  # A position before the sequence, or a masked token. It also blocks every older position.


def _is_prime(n):
    """Miller-Rabin, exact below 3.3e24 with these bases."""
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    if n < 2 or any(n % p == 0 for p in bases):
        return n in bases
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in bases:
        x = pow(a, d, n)
        if x not in (1, n - 1) and all((x := x * x % n) != n - 1 for _ in range(r - 1)):
            return False
    return True


def engram_vectors(text_config) -> dict:
    """layer -> (head sizes, head offsets, multipliers). All layers draw primes from one increasing sequence, and each
    layer seeds its own odd multipliers with 10007 * layer."""
    import numpy as np

    c = text_config
    orders, vocab = c["engram_max_ngram_size"], c["engram_compressed_vocab_size"]
    bound = max(1, np.iinfo(np.int64).max // vocab // 2)
    prime, out = c["engram_vocab_size"] - 1, {}
    for layer, rows in zip(c["engram_layer_ids"], c["engram_num_embeddings"], strict=True):
        sizes = []
        while len(sizes) < (orders - 1) * c["engram_n_heads"]:
            prime += 1
            if _is_prime(prime):
                sizes.append(prime)
        require(sum(sizes) == rows, f"Engram layer {layer}: primes sum to {sum(sizes)}, the config declares {rows} rows")
        offsets = tuple(sum(sizes[:i]) for i in range(len(sizes)))
        draw = np.random.default_rng(10007 * layer).integers(0, bound, size=orders, dtype=np.int64) * 2 + 1
        out[layer] = tuple(sizes), offsets, tuple(map(int, draw))
    return out


def table_specs(text_config, *, engram_k: int | None) -> dict:
    """name -> TableSpec. engram_k None reads the source planes (E4M3 values and UE8M0 scales) under their source name.
    1..8 reads a ring sidecar, whose owner is the vLLM module that the table replaces."""
    c = text_config
    specs = {"embed": TableSpec("embed", c["vocab_size"], c["hidden_size"], "bf16")}
    for layer, (sizes, offsets, multipliers) in engram_vectors(c).items():
        ring = {} if engram_k is None else {"k": engram_k, "companions": {
            "head_offsets": offsets, "head_vocab_sizes": sizes, "layer_multipliers": multipliers}}
        owner = f"layers.{layer}.engram.embed" + ("" if engram_k is None else "_tokens")
        specs[f"L{layer}"] = TableSpec(owner, sum(sizes), c["engram_head_dim"],
                                       "e4m3_ue8m0" if engram_k is None else "mul1_ring", heads=len(sizes), **ring)
    return specs


def engram_rows(window, vectors, pad):
    """Row ids [tokens, heads] of one table. window [tokens, orders] holds compressed ids, newest first; BLOCKED marks a
    missing or masked position. Integer arithmetic wraps at 64 bits as in the reference."""
    sizes, offsets, multipliers = (torch.tensor(v, dtype=torch.long, device=window.device) for v in vectors)
    window = window.long()
    products = window.masked_fill((window == BLOCKED).cumsum(1) > 0, pad) * multipliers
    rolling, per, cols = products[:, 0], len(sizes) // (window.size(1) - 1), []
    for order in range(1, window.size(1)):
        rolling = rolling ^ products[:, order]
        cols.append(rolling.unsqueeze(1) % sizes[(order - 1) * per:order * per])
    return torch.cat(cols, 1) + offsets


def open_tables(specs, files, digests, *, tier, device="cpu", budget_bytes=16 << 20, ext=None) -> dict:
    """name -> RowTable. Hashes the files in parallel. tier names the storage that must serve every file. budget_bytes
    bounds the staging of all tables together and is split by the bytes that each table moves for one token."""
    tables = dict.fromkeys(specs)

    def open_one(name):
        tables[name] = OpenTable(files[name], specs[name], digests[name], tier)

    try:
        total = sum(s.heads * s.row_bytes for s in specs.values())
        with ThreadPoolExecutor(len(specs)) as pool:
            opened = [pool.submit(open_one, name) for name in specs]
        for future in opened:
            future.result()
        for name, spec in specs.items():
            tables[name] = RowTable(tables[name], device=device, ext=ext,
                                    budget_bytes=budget_bytes * spec.heads * spec.row_bytes // total)
    except BaseException:
        run_all(t.close for t in tables.values() if t is not None)
        raise
    finally:
        run_all(f.close for f in files.values() if type(f) is VerifiedFile)
    return tables


class FileRowSource:
    """One Engram table for the vLLM Engram layer. start() takes the GPU hash's ids [tokens, heads]; finish() writes
    BF16 rows [tokens, heads, dim] in the same order to the layer's fixed staging address."""

    def __init__(self, table, layer):
        self.table, self.owner = table, f"layers.{layer}.engram.embed_tokens"
        self.rows, self.dim = table.spec.rows, table.spec.dim
        c = table.spec.companions
        self.ranges = [torch.tensor(c[k], device="cpu") for k in ("head_offsets", "head_vocab_sizes")] if c else None

    def start(self, row_ids, first_head=0):
        heads = slice(first_head, first_head + row_ids.size(1))
        require(0 <= heads.start and heads.stop <= self.table.spec.heads, f"{self.owner}: no hash heads {heads.start}:{heads.stop}")
        self.table.refuse_capture()
        allowed = nullcontext
        if row_ids.is_cuda:
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed as allowed
        with allowed():
            ids = row_ids.cpu()  # The host needs the ids: one synchronizing copy for each step and table.
        dead = ids < 0  # vLLM's dummy hashes of a profiling or idle step.
        if self.ranges:  # The bias belongs to the head, so rows of other heads would decode to wrong values.
            local = ids - self.ranges[0][heads]
            require(bool(((local >= 0) & (local < self.ranges[1][heads]) | dead).all()),
                    f"{self.owner}: row IDs do not belong to the hash heads {heads.start}:{heads.stop}")
        return self.table.start(ids.masked_fill(dead, 0)), dead if bool(dead.any()) else None, heads

    def cancel(self, ticket):
        self.table.cancel(ticket[0])

    def finish(self, ticket, out):
        read, dead, heads = ticket
        rows = self.table.decode(self.table.finish(read), out.dtype, heads).view(out.shape)
        out.copy_(rows if dead is None else rows.masked_fill(dead.to(rows.device).unsqueeze(-1), 0))
