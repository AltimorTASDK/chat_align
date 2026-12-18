"""The trainer against a plain autograd model, on the CPU with a tiny Qwen2."""

import math

import gguf
import numpy as np
import pytest
import torch

import train
from engine import TensorInfo
from train import BETA, TARGETS, Shape, Trainer, dequantize, infonca, new_adapter

TINY = Shape(layers=2, dim=64, ff=96, heads=8, kv_heads=2, head_dim=8, vocab=300)
CELLS = 64


@pytest.mark.parametrize("kind", [gguf.GGMLQuantizationType.Q4_K, gguf.GGMLQuantizationType.Q6_K])
def test_dequantize_matches_gguf(kind):
    size = gguf.GGML_QUANT_SIZES[kind][1]
    raw = np.random.default_rng(0).integers(0, 256, (6, 2 * size), dtype=np.uint8)
    half = np.array([0.013, 0.021], np.float16).view(np.uint8)
    for block in (0, size):
        if kind == gguf.GGMLQuantizationType.Q4_K:
            raw[:, block : block + 4] = half
        else:
            raw[:, block + size - 2 : block + size] = half[:2]
    expected = gguf.quants.dequantize(raw, kind)
    actual = dequantize(torch.from_numpy(raw), int(kind), torch.float32)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-5, atol=1e-7)


@pytest.fixture
def model(tmp_path):
    rng, s, arrays = np.random.default_rng(1), TINY, {}

    def rand(*shape, scale=1.0):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    for name, a in new_adapter(s).items():
        arrays[name] = rand(*a.shape, scale=0.05)
    for layer in range(s.layers):
        for t in TARGETS:
            n_in, n_out = s.target(t)
            arrays[f"blk.{layer}.{t}.weight"] = rand(n_out, n_in, scale=n_in**-0.5)
            if t in ("attn_q", "attn_k", "attn_v"):
                arrays[f"blk.{layer}.{t}.bias"] = rand(n_out, scale=0.1)
        for n in ("attn_norm", "ffn_norm"):
            arrays[f"blk.{layer}.{n}.weight"] = 1 + rand(s.dim, scale=0.1)
        for c in "kv":
            arrays[f"cache_{c}_l{layer}"] = np.zeros((CELLS, s.kv_heads * s.head_dim), np.float16)
    arrays["output.weight"] = rand(s.vocab, s.dim, scale=0.3)
    arrays["output_norm.weight"] = 1 + rand(s.dim, scale=0.1)
    embedding = rand(s.vocab, s.dim)
    path = tmp_path / "embedding.gguf"
    w = gguf.GGUFWriter(path, "qwen2")
    w.add_tensor("token_embd.weight", embedding)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    infos = {}
    for name, a in arrays.items():
        ne = (*a.shape[::-1], 1, 1, 1)[:4]
        infos[name] = TensorInfo(a.ctypes.data, int(a.dtype == np.float16), ne, (a.itemsize, a.strides[0], 0, 0))
    trainer = Trainer(infos, str(path), 1e-3, TINY, "cpu", torch.float32)
    return trainer, arrays, torch.from_numpy(embedding)


def reference(params, arrays, embedding, tokens, detach=0):
    """Plain forward pass. Keys and values of the first `detach` tokens carry no gradient."""
    s, n = TINY, len(tokens)
    w = {k: torch.from_numpy(a) for k, a in arrays.items() if ".lora_" not in k and "cache" not in k}
    cache = {}

    def linear(x, name):
        y = x @ w[name + ".weight"].T + x @ params[name + ".weight.lora_a"].T @ params[name + ".weight.lora_b"].T
        return y + w.get(name + ".bias", 0)

    def norm(x, name):
        return x / (x.pow(2).mean(-1, keepdim=True) + s.eps).sqrt() * w[name]

    half = s.head_dim // 2
    angle = torch.arange(n)[:, None] / s.theta ** (torch.arange(half) / half)
    cos, sin = torch.cat([angle.cos()] * 2, -1), torch.cat([angle.sin()] * 2, -1)

    def rope(x):  # heads, n, d
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin

    x = embedding[tokens]
    for layer in range(s.layers):
        b = f"blk.{layer}."
        h = norm(x, b + "attn_norm.weight")
        q, k, v = (linear(h, b + t).view(n, -1, s.head_dim).transpose(0, 1) for t in ("attn_q", "attn_k", "attn_v"))
        q, k = rope(q), rope(k)
        cache[f"cache_k_l{layer}"], cache[f"cache_v_l{layer}"] = k.detach(), v.detach()
        k, v = (torch.cat([t[:, :detach].detach(), t[:, detach:]], 1) for t in (k, v))
        k, v = (t.repeat_interleave(s.heads // s.kv_heads, 0) for t in (k, v))
        score = (q @ k.mT / math.sqrt(s.head_dim)).masked_fill(torch.ones(n, n).triu(1).bool(), -torch.inf)
        x = x + linear((score.softmax(-1) @ v).transpose(0, 1).reshape(n, -1), b + "attn_output")
        h = norm(x, b + "ffn_norm.weight")
        gate = torch.nn.functional.silu(linear(h, b + "ffn_gate"))
        x = x + linear(gate * linear(h, b + "ffn_up"), b + "ffn_down")
    return (norm(x, "output_norm.weight") @ w["output.weight"].T).log_softmax(-1), cache


@pytest.mark.parametrize("tail", [1, 7, 100])
@pytest.mark.parametrize("microbatch", [0, 10_000])
def test_gradient_matches_autograd(model, tail, microbatch, monkeypatch):
    monkeypatch.setattr(train, "ATTENTION_CELLS", 1000)  # several blocks per segment
    monkeypatch.setattr(train, "MLP_ROWS", 5)
    monkeypatch.setattr(train, "VOCAB_ROWS", 128)
    trainer, arrays, embedding = model
    rng = np.random.default_rng(2)
    prompt = rng.integers(0, TINY.vocab, 20).tolist()
    replies = [rng.integers(0, TINY.vocab, n).tolist() for n in (9, 1, 14)]
    rewards = torch.tensor([7.0, 5.0, 8.0])
    params = {k: torch.from_numpy(a.copy()).requires_grad_() for k, a in arrays.items() if ".lora_" in k}

    frozen = max(0, len(prompt) - tail)
    logp = []
    for reply in replies:
        out, _ = reference(params, arrays, embedding, prompt + reply, detach=frozen)
        logp.append(sum(out[len(prompt) - 1 + i, t] for i, t in enumerate(reply)))
    logp = torch.stack(logp)
    infonca(rewards, BETA * (logp - logp.detach()), 1.0).backward()

    _, cache = reference(params, arrays, embedding, prompt)
    for name, t in cache.items():  # what llama.cpp leaves in the KV cache, in fp16
        arrays[name][: len(prompt) - 1] = t.transpose(0, 1).flatten(1)[:-1].numpy()

    slopes = (BETA * (1 / 3 - rewards.softmax(0))).tolist()
    actual = trainer.accumulate(prompt, replies, slopes, tail, microbatch)
    np.testing.assert_allclose(actual, logp.detach().numpy(), rtol=2e-3)
    for name, p in params.items():
        got = trainer.params[name].grad
        error = (got - p.grad).norm() / p.grad.norm()
        assert error < (2e-2 if frozen else 1e-3), (name, error)


def test_step_updates_shared_memory_towards_the_better_reply(model):
    trainer, arrays, embedding = model
    prompt, replies = [1, 2, 3, 4], [[5, 6, 7], [8, 9, 10, 11]]
    trainer.optimizer.param_groups[0]["lr"] = 1e-4

    def score():
        params = {k: torch.from_numpy(a) for k, a in arrays.items() if ".lora_" in k}
        out = [reference(params, arrays, embedding, prompt + r)[0] for r in replies]
        return [sum(o[3 + i, t] for i, t in enumerate(r)).item() for o, r in zip(out, replies)]

    before = score()
    stats = trainer.step(prompt, replies, [2.0, 9.0], alpha=1.0)
    after = score()
    assert after[1] - after[0] > before[1] - before[0]
    np.testing.assert_allclose(stats["logp"], before, rtol=1e-4)


def test_equal_rewards_give_no_gradient():
    f = torch.zeros(4, requires_grad=True)
    infonca(torch.full((4,), 6.0), f, 1.0).backward()
    assert f.grad.abs().max() < 1e-7
