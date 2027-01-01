"""A CPU stand-in for pqx_ext._urtq with the arithmetic boundaries of its plans. A tile of the "codebook" here is its own
int16 words, so a slice of the planes gives the same slice of the matrix. The bit format itself is tested elsewhere."""

from types import SimpleNamespace

import torch

BF16 = torch.bfloat16


def matrix(trellis, su, sv):
    rows, cols, words = trellis.shape
    index = (torch.arange(256).view(16, 16) * 7) % words
    tiles = trellis[:, :, index].permute(0, 2, 1, 3).reshape(16 * rows, 16 * cols)
    return tiles.float() / 32768 * su.float()[:, None] * sv.float()


class LinearPlan:
    formats = ("bf16", "fp8_e4m3", "int8", "nvfp4")

    def __init__(self, trellises, su, sv, k2, act=(), grouped=False):
        if grouped and any(a != "bf16" for a in act):
            raise RuntimeError("Urtq1LinearPlan: a grouped plan runs A16")
        self.views, self.act, self.grouped, self.calls = list(zip(trellises, su, sv)), list(act), grouped, []

    def info(self):
        return {"m_gemv": 4}

    def activation_formats(self, rows=-1):
        return [a if a in self.formats and not 0 <= rows <= 256 else "bf16" for a in self.act]

    def resident_tensors(self):
        return [t for view in self.views for t in view]

    def workspace_bytes(self, rows, selected):
        return 0

    def result(self, x):
        parts = x.chunk(len(self.views), 1) if self.grouped else [x] * len(self.views)
        return torch.cat([part.float() @ matrix(*view) for part, view in zip(parts, self.views)], 1)

    def run_into(self, x, out, work, bias=None):
        self.calls.append((x.shape[0], out.dtype))
        out.copy_(self.result(x))

    def columns_into(self, x, ids, out, work, bias=None):
        out.copy_(self.result(x).gather(1, ids.long().expand_as(out)))

    def decode_tiles_into(self, ids, out):
        out.zero_()


class MoePlan:
    """The three functions of Urtq1MoePlan. Expert terms are added in route order, as the plan does."""

    def __init__(self, trellises, su, sv, codec, k2, rotation, g2l, H, I, topk, activation, limit, reference=False, round_expert_bf16=True):
        if not reference and not round_expert_bf16:
            raise RuntimeError("Urtq1MoePlan: round_expert_bf16=False needs reference=True")
        self.planes, self.g2l, self.limit, self.topk = [*trellises, *su, *sv, g2l], g2l, limit, topk
        self.reference, self.rounds = reference, round_expert_bf16
        self.weights = [matrix(*view) for view in zip(trellises, su, sv)]
        n = len(trellises) // 3
        self.tables = [torch.empty((n, 3, 3), dtype=torch.int64), torch.empty((n, 3, 6), dtype=torch.int32), torch.empty(n, dtype=torch.int32)]

    def workspace_bytes(self, rows):
        return 0

    def resident_tensors(self):
        return self.planes + self.tables

    def expert(self, x, local, w):
        gate, up, down = self.weights[3 * local:3 * local + 3]
        g, u = (x.float() @ gate).to(BF16).float(), (x.float() @ up).to(BF16).float()
        if self.limit:
            g, u = g.clamp(max=self.limit), u.clamp(-self.limit, self.limit)
        mid = torch.nn.functional.silu(g) * u
        if not self.reference:
            return (mid.to(BF16).float() @ down) * w
        y = (w * mid).to(BF16).float() @ down
        return y.to(BF16).float() if self.rounds else y

    def run_into(self, x, ids, weights, out, work):
        if not self.rounds and out.dtype != torch.float32:
            raise RuntimeError("Urtq1MoePlan: partial sums need an FP32 output")
        total = torch.zeros(x.shape)
        for t, routes in enumerate(ids.tolist()):
            for j, e in enumerate(routes):
                if 0 <= e < len(self.g2l) and (local := int(self.g2l[e])) >= 0:
                    total[t] += self.expert(x[t], local, float(weights[t, j]))
        out.copy_(total)


def extension(linear=LinearPlan, moe=MoePlan):
    return SimpleNamespace(URTQ1_ABI_VERSION=1, __version__="0.4.1", Urtq1LinearPlan=linear, Urtq1MoePlan=moe)
