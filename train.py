"""QLoRA training with InfoNCA, on the weights and KV cache that llama.cpp already has on the GPU.

One step costs about one generation-time forward pass and one backward pass over the replies:

* The prompt is not recomputed. The replies attend to llama.cpp's own KV cache for it, except for
  the last GRAD_CONTEXT tokens, which are recomputed so that gradients also flow through them.
  Prompts up to that length therefore get the exact gradient, longer ones a truncated one.
* Quantized matrices are expanded to fp16 one sublayer at a time and multiplied on the tensor cores.
  Residuals and LoRA gradients are fp32, everything between them is fp16. Turing has no bf16, so
  each sublayer's gradient is scaled to a maximum of 1 first; there is no global loss scale.
* Every sublayer's input is parked in host memory on the way forward. On the way back the sublayer
  is recomputed from it, but only the parts its gradient needs. The gradients are written out by
  hand for this reason; tests/test_train.py checks them against autograd.
* The LoRA parameters are llama.cpp's LoRA tensors, so the optimizer updates the model in place.

InfoNCA (Chen et al., https://arxiv.org/abs/2402.05369) for replies y_i with rewards r_i:

    loss = -sum_i softmax(r / alpha)_i * log softmax(f)_i,   f_i = beta * log(pi(y_i|x) / mu(y_i|x))

The reference mu must be the distribution the replies came from, which here is the current model.
So f = 0 when the step starts, and d loss / d log pi(y_i|x) = beta * (1/K - softmax(r / alpha)_i).
"""

import math
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.nn.functional import silu

RANK = 16  # rank, alpha, targets and beta are those of the InfoNCA paper's QLoRA recipe
ALPHA = 16
TARGETS = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
BETA = 0.01

GRAD_CONTEXT = 1024
MICROBATCH = 6144  # tokens trained at once, unless a single reply is longer
MLP_ROWS = 1024
ATTENTION_CELLS = 1 << 26  # attention scores held at once
VOCAB_ROWS = 4096

F32, F16, Q4_K, Q6_K = 0, 1, 12, 14


@dataclass
class Shape:
    """Qwen2.5-7B."""

    layers: int = 28
    dim: int = 3584
    ff: int = 18944
    heads: int = 28
    kv_heads: int = 4
    head_dim: int = 128
    vocab: int = 152064
    theta: float = 1e6
    eps: float = 1e-6

    def target(self, name: str) -> tuple[int, int]:
        kv = self.kv_heads * self.head_dim
        return {
            "attn_q": (self.dim, self.dim),
            "attn_k": (self.dim, kv),
            "attn_v": (self.dim, kv),
            "attn_output": (self.dim, self.dim),
            "ffn_gate": (self.dim, self.ff),
            "ffn_up": (self.dim, self.ff),
            "ffn_down": (self.ff, self.dim),
        }[name]


# ---------------------------------------------------------------- adapter files


def write_adapter(path: Path, arrays: dict[str, np.ndarray]):
    """Write a LoRA in llama.cpp's format; any llama.cpp program can load it with --lora."""
    w = gguf.GGUFWriter(path, "qwen2")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(ALPHA))
    for name, array in arrays.items():
        w.add_tensor(name, array)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def new_adapter(shape: Shape = Shape()) -> dict[str, np.ndarray]:
    """B = 0, so an untrained adapter changes nothing."""
    rng, arrays = np.random.default_rng(), {}
    for layer in range(shape.layers):
        for target in TARGETS:
            n_in, n_out = shape.target(target)
            bound = n_in**-0.5
            name = f"blk.{layer}.{target}.weight"
            arrays[f"{name}.lora_a"] = rng.uniform(-bound, bound, (RANK, n_in)).astype(np.float32)
            arrays[f"{name}.lora_b"] = np.zeros((n_out, RANK), np.float32)
    return arrays


# ---------------------------------------------------------------- shared memory, quantization


def wrap(address: int, dtype: torch.dtype, shape: tuple, device: torch.device) -> torch.Tensor:
    """A tensor over memory that belongs to llama.cpp."""
    size = math.prod(shape) * dtype.itemsize
    storage = torch._C._construct_storage_from_data_pointer(address, device, size)
    return torch.empty(0, dtype=dtype, device=device).set_(storage, 0, shape)


def dequantize(raw: torch.Tensor, kind: int, dtype: torch.dtype) -> torch.Tensor:
    """Expand rows of ggml blocks (uint8) to a matrix. Layouts: ggml-quants.c."""
    rows = raw.shape[0]
    if kind in (F32, F16):
        return raw.contiguous().view(torch.float32 if kind == F32 else torch.float16).to(dtype)
    if kind == Q4_K:
        b = raw.reshape(-1, 144)
        d, dmin = b[:, :4].contiguous().view(torch.float16).float()[..., None].unbind(1)
        s0, s1, s2 = b[:, 4:8], b[:, 8:12], b[:, 12:16]
        scale = torch.cat([s0 & 63, (s2 & 15) | ((s0 >> 6) << 4)], 1)
        low = torch.cat([s1 & 63, (s2 >> 4) | ((s1 >> 6) << 4)], 1)
        q = b[:, 16:].reshape(-1, 4, 32)
        q = torch.stack([q & 15, q >> 4], 2).view(-1, 8, 32).to(dtype)
        return q.mul_((d * scale).to(dtype)[..., None]).sub_((dmin * low).to(dtype)[..., None]).view(rows, -1)
    if kind == Q6_K:
        b = raw.reshape(-1, 210)
        low, high = b[:, :128].reshape(-1, 2, 2, 32), b[:, 128:192].reshape(-1, 2, 32)
        l0, l1 = low[:, :, 0], low[:, :, 1]
        q = torch.stack(
            [
                (l0 & 15) | ((high & 3) << 4),
                (l1 & 15) | (((high >> 2) & 3) << 4),
                (l0 >> 4) | (((high >> 4) & 3) << 4),
                (l1 >> 4) | ((high >> 6) << 4),
            ],
            2,
        )
        scale = b[:, 192:208].contiguous().view(torch.int8) * b[:, 208:].contiguous().view(torch.float16).float()
        return q.view(-1, 16, 16).to(dtype).sub_(32).mul_(scale.to(dtype)[..., None]).view(rows, -1)
    raise ValueError(f"unsupported ggml tensor type {kind}")


# ---------------------------------------------------------------- operators


def scaled_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a @ b for an fp32 `a`, computed in b's precision with every row of `a` scaled to max 1."""
    peak = a.abs().amax(-1, keepdim=True).clamp_min_(1e-30)
    return ((a / peak).to(b.dtype) @ b).float().mul_(peak)


def outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a.T @ b in fp32 for a small `b`, scaled so that a sum over many rows cannot overflow fp16."""
    b = b.float()
    scale = b.abs().amax().clamp_min(1e-30) * math.sqrt(len(b))
    return (a.mT @ (b / scale).to(a.dtype)).float().mul_(scale)


class Linear:
    """A frozen matrix plus its LoRA, with the two halves of the backward pass kept separate."""

    def __init__(self, matrix, a, b, bias):
        self.matrix, self.bias = matrix, bias
        self.a, self.b = a, b
        self.a_half = a.to(matrix.dtype)
        self.b_peak = b.abs().amax().clamp_min(1e-30)  # B starts tiny; keep it out of fp16's subnormals
        self.b_half = (b / self.b_peak).to(matrix.dtype)

    def down(self, x):
        return x @ self.a_half.mT

    def forward(self, x, z):
        """The output for input x, given z = down(x)."""
        y = (x @ self.matrix.mT).addmm_((z.float() * self.b_peak).to(x.dtype), self.b_half.mT)
        return y if self.bias is None else y.add_(self.bias)

    def input_gradient(self, g):
        """The gradient for x, and u = g @ B, which `accumulate` needs."""
        u = ((g @ self.b_half).float() * self.b_peak).to(g.dtype)
        return (g @ self.matrix).addmm_(u, self.a_half), u

    def accumulate(self, g, u, x, z, scale):
        for param, grad in ((self.a, outer(x, u).mT), (self.b, outer(g, z))):
            grad = (grad * scale).contiguous()
            param.grad = grad if param.grad is None else param.grad.add_(grad)


class Norm:
    """RMSNorm on the fp32 residual."""

    def __init__(self, weight, eps):
        self.weight, self.eps = weight, eps

    def forward(self, x):
        self.x, self.r = x, (x.square().mean(-1, keepdim=True) + self.eps).rsqrt_()
        return (x * self.r).mul_(self.weight)

    def backward(self, g):
        h = (g.float() * self.r).mul_(self.weight)
        return h - self.x * ((self.x * h).mean(-1, keepdim=True) * self.r.square())


def attend(q, k, v, cache_k, cache_v, segments, g=None):
    """Attention over packed segments: the prompt tail, then the replies.

    Every row sees the frozen cache, the tail, and the earlier rows of its own segment. Scores are
    made in blocks of ATTENTION_CELLS, so memory stays bounded at any context length, and query
    heads that share a key head are stacked, so keys are never repeated.

    q: (rows, heads, d), already divided by sqrt(d); k, v: (rows, kv_heads, d);
    cache_k, cache_v: (cells, kv_heads, d). Returns the output and, given its gradient g, the
    gradients of q, k and v, all from a single evaluation of the scores.
    """
    (heads, d), kv_heads, dtype = q.shape[1:], k.shape[1], q.dtype
    frozen, tail = len(cache_k), segments[0][1]
    out = torch.empty_like(q)
    if g is not None:
        dq, dk, dv = torch.empty_like(q), torch.zeros_like(k.float()), torch.zeros_like(v.float())

    def stack(x):  # (rows, heads, d) -> (kv_heads, queries per key head * rows, d)
        return x.view(len(x), kv_heads, -1, d).permute(1, 2, 0, 3).reshape(kv_heads, -1, d)

    def unstack(x, rows):
        return x.view(kv_heads, -1, rows, d).permute(2, 0, 1, 3).reshape(rows, heads, d)

    for start, end in segments:
        if start == end:
            continue
        own = [slice(0, tail)] + ([slice(start, end)] if start else [])
        keys, values = (
            torch.cat([cache.to(dtype)] + [x[s] for s in own]).transpose(0, 1).contiguous()
            for cache, x in ((cache_k, k), (cache_v, v))
        )
        columns = keys.shape[1]
        step = max(1, ATTENTION_CELLS // (heads * columns))
        for a in range(start, end, step):
            b = min(a + step, end)
            query = stack(q[a:b])
            score = query @ keys.mT
            future = torch.ones(b - a, end - start, dtype=torch.bool, device=q.device).triu_(a - start + 1)
            by_row = score.view(kv_heads, -1, b - a, columns)
            by_row[..., columns - (end - start) :].masked_fill_(future, -torch.inf)
            prob = score.softmax(-1)
            del score, by_row
            x = prob @ values
            out[a:b] = unstack(x, b - a)
            if g is None:
                continue
            gx = stack(g[a:b])
            # d score = prob * (gx @ values.T - sum(prob * that)), and the sum is gx . x
            ds = gx @ values.mT
            ds.sub_((gx.float() * x.float()).sum(-1, keepdim=True).to(dtype)).mul_(prob)
            dq[a:b] = unstack(ds @ keys, b - a)
            gk, gv = ds[..., frozen:].mT @ query, prob[..., frozen:].mT @ gx
            at = 0
            for s in own:
                n = s.stop - s.start
                dk[s] += gk[:, at : at + n].transpose(0, 1)
                dv[s] += gv[:, at : at + n].transpose(0, 1)
                at += n
            del ds
    return out if g is None else (out, dq, dk.to(dtype), dv.to(dtype))


def infonca(rewards: torch.Tensor, f: torch.Tensor, alpha: float) -> torch.Tensor:
    """The loss for one prompt, given each reply's reward and f."""
    return -((rewards / alpha).softmax(0) * f.log_softmax(0)).sum()


# ---------------------------------------------------------------- model


@dataclass
class Pack:
    """The prompt tail and some replies, as one row of tokens."""

    tokens: list[int]
    positions: list[int]
    segments: list[tuple[int, int]]
    predictors: list[int]  # rows whose output predicts a reply token
    targets: list[int]  # those tokens
    lengths: list[int]  # predictors per reply

    @staticmethod
    def build(tail: list[int], start: int, replies: list[list[int]]) -> "Pack":
        p = Pack(list(tail), list(range(start, start + len(tail))), [(0, len(tail))], [], [], [])
        for reply in replies:
            row = len(p.tokens)
            p.tokens += reply[:-1]
            p.positions += range(start + len(tail), start + len(tail) + len(reply) - 1)
            p.segments.append((row, len(p.tokens)))
            p.predictors += [len(tail) - 1, *range(row, len(p.tokens))]
            p.targets += reply
            p.lengths.append(len(reply))
        return p


class Trainer:
    def __init__(self, tensors: dict, gguf_path: str, lr: float, shape=Shape(), device="cuda:0", dtype=torch.float16):
        self.shape, self.device, self.dtype = shape, torch.device(device), dtype
        self.weights, self.params = {}, {}
        for name, t in sorted(tensors.items()):  # sorted: the optimizer state is saved by position
            if name.startswith("cache_"):
                if t.type != F16:
                    raise ValueError("training reads the KV cache and needs it in fp16")
                view = wrap(t.data, torch.float16, (t.ne[1], shape.kv_heads, shape.head_dim), self.device)
                self.weights[name] = view
            elif ".lora_" in name:
                self.params[name] = wrap(t.data, torch.float32, (t.ne[1], t.ne[0]), self.device).requires_grad_()
            elif name.endswith((".bias", "_norm.weight")):
                self.weights[name] = wrap(t.data, torch.float32, (t.ne[0],), self.device)
            else:
                self.weights[name] = wrap(t.data, torch.uint8, (t.ne[1], t.nb[1]), self.device), t.type
        expected = shape.layers * len(TARGETS) * 2
        if len(self.params) != expected:
            raise RuntimeError(f"found {len(self.params)} of {expected} LoRA tensors")
        # llama.cpp keeps the embedding table on the CPU; read its rows straight from the file.
        self.embedding = next(t for t in gguf.GGUFReader(gguf_path).tensors if t.name == "token_embd.weight")
        self.optimizer = torch.optim.AdamW(
            self.params.values(), lr=lr, weight_decay=0.0, fused=self.device.type == "cuda"
        )
        self.parked = None

    # -- state

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: p.detach().cpu().numpy() for name, p in self.params.items()}

    def load_optimizer(self, state: dict):
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.load_state_dict(state)
        self.optimizer.param_groups[0]["lr"] = lr

    # -- layers

    def _embed(self, tokens: list[int]) -> torch.Tensor:
        rows = gguf.quants.dequantize(self.embedding.data[tokens], self.embedding.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(rows, np.float32)).to(self.device)

    def _linear(self, name: str) -> Linear:
        matrix = dequantize(*self.weights[f"{name}.weight"], self.dtype)
        lora = (self.params[f"{name}.weight.lora_{c}"] for c in "ab")
        return Linear(matrix, *lora, self.weights.get(f"{name}.bias"))

    def _norm(self, name: str) -> Norm:
        return Norm(self.weights[f"{name}.weight"], self.shape.eps)

    def _rope(self, positions: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.shape.head_dim
        inverse = self.shape.theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
        angle = torch.tensor(positions, dtype=torch.float64)[:, None] * inverse
        return tuple(f(angle).to(self.device, self.dtype)[:, None] for f in (torch.cos, torch.sin))

    def _attention(self, layer: int, pack: "Pack", rope, frozen: int):
        """The attention sublayer: run(x) is what it adds to x, run(x, g) the gradient for x."""
        s, blk = self.shape, f"blk.{layer}"
        norm = self._norm(f"{blk}.attn_norm")
        lin_q, lin_k, lin_v, lin_o = (self._linear(f"{blk}.attn_{n}") for n in ("q", "k", "v", "output"))
        cache = [self.weights[f"cache_{c}_l{layer}"][:frozen] for c in "kv"]
        (cos, sin), root = rope, math.sqrt(s.head_dim)

        def rotate(x, sin):
            x1, x2 = x.chunk(2, -1)
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

        def run(x, g=None):
            rows = len(x)
            h = norm.forward(x).to(self.dtype)
            zq, zk, zv = (lin.down(h) for lin in (lin_q, lin_k, lin_v))
            q, k, v = (
                lin.forward(h, z).view(rows, -1, s.head_dim) for lin, z in ((lin_q, zq), (lin_k, zk), (lin_v, zv))
            )
            q, k = rotate(q, sin).div_(root), rotate(k, sin)
            if g is None:
                o = attend(q, k, v, *cache, pack.segments).view(rows, -1)
                return lin_o.forward(o, lin_o.down(o))
            peak = g.abs().amax().clamp_min(1e-30)
            g = (g / peak).to(self.dtype)
            go, uo = lin_o.input_gradient(g)
            o, gq, gk, gv = attend(q, k, v, *cache, pack.segments, go.view(rows, -1, s.head_dim))
            o = o.view(rows, -1)
            lin_o.accumulate(g, uo, o, lin_o.down(o), peak)
            gq, gk = rotate(gq, -sin).div_(root), rotate(gk, -sin)
            gh = 0
            for lin, gy, z in ((lin_q, gq, zq), (lin_k, gk, zk), (lin_v, gv, zv)):
                gy = gy.reshape(rows, -1)
                gx, u = lin.input_gradient(gy)
                lin.accumulate(gy, u, h, z, peak)
                gh = gx.float() + gh
            return norm.backward(gh).mul_(peak)

        return run

    def _mlp(self, layer: int):
        """The MLP sublayer, with the same interface."""
        blk = f"blk.{layer}"
        norm = self._norm(f"{blk}.ffn_norm")
        lin_gate, lin_up, lin_down = (self._linear(f"{blk}.ffn_{n}") for n in ("gate", "up", "down"))

        def run(x, g=None):
            h = norm.forward(x).to(self.dtype)
            zg, zu = lin_gate.down(h), lin_up.down(h)
            gate, up = lin_gate.forward(h, zg), lin_up.forward(h, zu)
            act = silu(gate)
            inner = act * up
            zd = lin_down.down(inner)
            if g is None:
                return lin_down.forward(inner, zd)
            peak = g.abs().amax().clamp_min(1e-30)
            g = (g / peak).to(self.dtype)
            gi, ud = lin_down.input_gradient(g)
            lin_down.accumulate(g, ud, inner, zd, peak)
            del inner
            g_up, g_gate = act.mul_(gi), torch.ops.aten.silu_backward(up.mul_(gi), gate)
            gh, uu = lin_up.input_gradient(g_up)
            lin_up.accumulate(g_up, uu, h, zu, peak)
            gx, ug = lin_gate.input_gradient(g_gate)
            lin_gate.accumulate(g_gate, ug, h, zg, peak)
            return norm.backward(gh.float().add_(gx)).mul_(peak)

        return run

    def _head(self, x: torch.Tensor, targets: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's log-probability of its target, and the gradient of that with respect to x."""
        raw, kind = self.weights["output.weight"]
        total = x.new_full((len(x),), -torch.inf)
        for part in raw.split(VOCAB_ROWS):
            logits = scaled_matmul(x, dequantize(part, kind, self.dtype).mT)
            total = torch.logaddexp(total, logits.logsumexp(-1))
        target = dequantize(raw[torch.tensor(targets, device=self.device)], kind, self.dtype).float()
        logp = (x * target).sum(-1) - total
        grad = target
        for part in raw.split(VOCAB_ROWS):
            matrix = dequantize(part, kind, self.dtype)
            grad -= scaled_matmul((scaled_matmul(x, matrix.mT) - total[:, None]).exp_(), matrix)
        return logp, grad

    # -- passes

    def _park(self, rows: int):
        need = (2 * self.shape.layers, rows, self.shape.dim)
        if self.parked is None or self.parked.shape[1] < rows:
            self.parked = None
            self.parked = torch.empty(need, dtype=self.dtype, pin_memory=self.device.type == "cuda")
        return self.parked[:, :rows]

    def _forward(self, pack: Pack, frozen: int, rope) -> tuple[torch.Tensor, torch.Tensor]:
        parked = self._park(len(pack.tokens))
        x = self._embed(pack.tokens)
        for layer in range(self.shape.layers):
            parked[2 * layer].copy_(x, non_blocking=True)
            x = x + self._attention(layer, pack, rope, frozen)(x)
            parked[2 * layer + 1].copy_(x, non_blocking=True)
            mlp = self._mlp(layer)
            for rows in x.split(MLP_ROWS):
                rows += mlp(rows)
            del mlp
        return x, parked

    def _backward(self, pack: Pack, frozen: int, rope, parked: torch.Tensor, grad: torch.Tensor):
        def load(x):
            return x.to(self.device, non_blocking=True).float()

        for layer in reversed(range(self.shape.layers)):
            mlp = self._mlp(layer)
            for x, g in zip(load(parked[2 * layer + 1]).split(MLP_ROWS), grad.split(MLP_ROWS)):
                g += mlp(x, g)
            del mlp, x
            grad += self._attention(layer, pack, rope, frozen)(load(parked[2 * layer]), grad)

    @torch.no_grad()
    def accumulate(self, prompt, replies, slopes, tail: int, tokens: int, progress=lambda: None) -> list[float]:
        """Add sum_i slopes[i] * d log pi(reply_i | prompt) to the gradients; returns each log pi.

        The KV cache must hold the prompt, apart from its last token, in its first cells.
        """
        frozen = max(0, len(prompt) - tail)
        tail_tokens = prompt[frozen:]
        groups, size = [], 0
        for i, reply in enumerate(replies):
            if not groups or size + len(reply) > tokens:
                groups.append([])
                size = len(tail_tokens)
            groups[-1].append(i)
            size += len(reply)
        result = []
        for group in groups:
            pack = Pack.build(tail_tokens, frozen, [replies[i] for i in group])
            rope = self._rope(pack.positions)
            x, parked = self._forward(pack, frozen, rope)
            rows = torch.tensor(pack.predictors, device=self.device)
            norm = self._norm("output_norm")
            logp, g = self._head(norm.forward(x[rows]), pack.targets)
            weight = torch.tensor([slopes[i] for i in group], device=self.device, dtype=torch.float32)
            g *= weight.repeat_interleave(torch.tensor(pack.lengths, device=self.device))[:, None]
            grad = torch.zeros_like(x).index_add_(0, rows, norm.backward(g))
            del x, g, norm
            self._backward(pack, frozen, rope, parked, grad)
            result += [part.sum().item() for part in logp.split(pack.lengths)]
            progress()
        return result

    def step(self, prompt: list[int], replies: list[list[int]], rewards: list[float], alpha: float) -> dict:
        """One InfoNCA step. The caller synchronizes llama.cpp first, and resets its cache after."""
        r = torch.tensor(rewards, dtype=torch.float32)
        f = torch.zeros_like(r, requires_grad=True)  # f = beta * (log pi - log mu), and pi = mu
        loss = infonca(r, f, alpha)
        loss.backward()
        slopes = (BETA * f.grad).tolist()
        attempts = [(GRAD_CONTEXT, MICROBATCH), (GRAD_CONTEXT, 0), (1, 0)]
        for i, (tail, tokens) in enumerate(attempts):
            self.optimizer.zero_grad(set_to_none=True)
            try:
                logp = self.accumulate(prompt, replies, slopes, tail, tokens)
                break
            except torch.OutOfMemoryError:
                if i + 1 == len(attempts):
                    self.optimizer.zero_grad(set_to_none=True)
                    raise
            torch.cuda.empty_cache()
        norm = torch.nn.utils.get_total_norm([p.grad for p in self.params.values()]).item()
        if math.isfinite(norm):
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        if not math.isfinite(norm):
            raise FloatingPointError("the gradient is not finite; the weights were left unchanged")
        return {"loss": loss.item(), "logp": logp, "grad_norm": norm}
