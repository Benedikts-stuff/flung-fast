"""A faster drop-in sampler for FLUNG-8B.

Same model, same denoising process as BFL's `generate_chat`, three changes:

1. **Faster forward pass.** adaLN modulation vectors are precomputed per noise level (see `modulation.py`) and the
   clean-state estimate averages only the top-k embeddings instead of sorting the full 151,936-token vocabulary.
2. **Fewer forward passes.** 24 instead of 32 denoising steps per 128-token block, and a block is committed once its
   argmax readout up to <|im_end|> is unchanged for 2 instead of 4 steps.
3. **Lower memory.** The embedding table is normalized in place, removing a ~3 GiB spike (upstreamed as PR #7).
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

BLOCK_SIZE = 128
SDE_GAMMA = 5.0
T_MIN = 0.01
EPS_MIN = 0.001
FLOW_RESIDUAL_SCALE = 1.0
MAX_CONTEXT = 16384
END_OF_TURN = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
CLEAN_TOPK = 64  # at temperature 0.3 the top-p nucleus never held more than 16 tokens in our runs


def time_grid(steps: int, device: torch.device, t_max: float = 1.0) -> Tensor:
    return torch.linspace(t_max, T_MIN, steps + 1, device=device, dtype=torch.float32)


def draw_noise(shape, device: torch.device, gen: torch.Generator) -> Tensor:
    return torch.randn(shape, device=device, dtype=torch.float32, generator=gen)


def top_p_mask(logits: Tensor, p: float) -> Tensor:
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
    drop = sorted_logits.softmax(dim=-1).cumsum(dim=-1) > p
    drop[..., 1:] = drop[..., :-1].clone()
    drop[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, sorted_idx, drop)
    return logits.masked_fill(mask, float("-inf"))


def normalize_embeddings(model) -> None:
    """Normalizes the embedding table in place and computes expected states in bf16. BFL's code keeps a second
    normalized copy and casts it to fp32 under autocast, a ~3 GiB peak this avoids without changing results."""
    if getattr(model, "rep_mode", None) != "embedding" or model.embed_table is None or getattr(model, "_embed_prenormalized", False):
        return
    with torch.no_grad():
        w = model.embed_table.weight.data
        for s in range(0, w.shape[0], 16384):
            w[s : s + 16384].copy_(F.normalize(w[s : s + 16384].float(), dim=-1).to(torch.bfloat16))
    model.__dict__.pop("_normalized_embed_cache", None)

    def expected_state(logits: Tensor, temperature: float = 1.0) -> Tensor:
        x = F.softmax(logits.float() / temperature, dim=-1).to(torch.bfloat16) @ model.embed_table.weight
        return x if model.embed_scale == 1.0 else x * model.embed_scale

    model.expected_state_from_logits = expected_state
    model._embed_prenormalized = True


def prepare(model, steps: tuple[int, ...] = (24, 32, 64)) -> None:
    """Applies the memory fix and the precomputed adaLN table for the given step grids. Call once after loading."""
    from .modulation import precompute_and_offload_modulation

    normalize_embeddings(model)
    precompute_and_offload_modulation(model, step_grids=tuple(sorted(set(steps))))


def clean_estimate(model, logits: Tensor, temperature: float, top_p: float) -> Tensor:
    """x0_hat = E[normalized embedding] under softmax(top_p(logits / temperature)), computed over the top-k tokens.
    Falls back to the full-vocabulary path if the nucleus does not end inside the top-k at some position."""
    z = logits.float() / temperature
    if top_p < 1.0 and getattr(model, "_embed_prenormalized", False):
        p, idx = z.softmax(dim=-1).topk(CLEAN_TOPK, dim=-1)
        before = p.cumsum(dim=-1) - p
        if bool((before[..., -1] + p[..., -1] > top_p).all()):
            w = p * (before <= top_p)  # BFL's rule: keep a token while the mass ranked above it is <= top_p
            table = model.embed_table.weight
            x = torch.einsum("blk,blkd->bld", (w / w.sum(dim=-1, keepdim=True)).to(table.dtype), table[idx])
            return x if model.embed_scale == 1.0 else x * model.embed_scale
    return model.expected_state_from_logits(top_p_mask(z, top_p))


def run_clean(model, ids: Tensor, positions: Tensor, caches: list) -> None:
    """Forwards clean tokens at t = 0 and appends their K/V to `caches`."""
    clean = model.clean_state_from_ids(ids)
    sigma = torch.zeros(ids.shape, device=ids.device, dtype=torch.float32)
    hint = clean if model.self_conditioning else None
    t_ref = sigma if model.flow_map else None
    _, new_kvs = model(clean, sigma, self_cond=hint, position_ids=positions, decode_caches=caches, t_ref=t_ref)
    for i, (k, v) in enumerate(new_kvs):
        caches[i] = (k, v) if caches[i] is None else (torch.cat([caches[i][0], k], dim=2), torch.cat([caches[i][1], v], dim=2))


def prefill(model, prompt: Tensor, offset: int) -> list:
    """Caches the prompt chunk by chunk on the 128-token block grid, shifted by `offset` pad positions."""
    caches: list = [None] * len(model.blocks)
    start = 0
    while start < prompt.numel():
        end = min(prompt.numel(), start + BLOCK_SIZE - (offset + start) % BLOCK_SIZE)
        positions = torch.arange(offset + start, offset + end, device=prompt.device)[None]
        run_clean(model, prompt[None, start:end], positions, caches)
        start = end
    return caches


def render_prompt(tokenizer, messages: list[dict[str, str]]) -> Tensor:
    """Qwen3 chat template with the empty think block removed, as in BFL's `render`."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return torch.tensor(tokenizer(text.replace(EMPTY_THINK, ""), add_special_tokens=False)["input_ids"], dtype=torch.long)


def sde_backtrack(x: Tensor, t: Tensor, t_next: Tensor, gen: torch.Generator, gamma: float = SDE_GAMMA) -> tuple[Tensor, Tensor]:
    """BFL's SDE backtrack with per-token t of shape [B, L]: re-noise x_t up to s = 1 - a (1 - t)."""
    dt = (t - t_next).clamp(min=0.0)
    a = (1.0 - gamma * dt).clamp(0.0, 1.0)
    s = 1.0 - a * (1.0 - t)
    std = (s * s - (a * t) ** 2).clamp(min=0.0).sqrt()
    z = draw_noise(x.shape, x.device, gen)
    active = t > EPS_MIN
    return torch.where(active.unsqueeze(-1), a.unsqueeze(-1) * x + std.unsqueeze(-1) * z, x), torch.where(active, s, t)


def unchanged_until_eos(ids: Tensor, prev_ids: Tensor, end_id: int) -> bool:
    """True if every token up to and including the first <|im_end|> equals the previous readout. Positions after
    the end of the answer keep flickering and would otherwise block the early stop."""
    eos = (ids[0] == end_id).nonzero()
    n = int(eos[0]) + 1 if eos.numel() else ids.shape[1]
    return bool((ids[:, :n] == prev_ids[:, :n]).all())


@torch.no_grad()
def generate(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    *,
    steps: int = 24,
    stable_stop: int = 2,
    temperature: float = 0.3,
    top_p: float = 0.9,
    max_new_tokens: int = 512,
    seed: int = 1973,
) -> dict[str, Any]:
    """Replies to `messages` (last one from the user). `stable_stop=0` disables the early stop.
    Returns text, reply_ids, ids (full block grid), n_tokens, n_blocks, forwards and wall_s."""
    device = next(model.parameters()).device
    end_id = int(tokenizer.convert_tokens_to_ids(END_OF_TURN))
    prompt = render_prompt(tokenizer, messages).to(device=device).reshape(-1)
    budget = min(max_new_tokens, MAX_CONTEXT - prompt.numel())
    if budget <= 0:
        raise ValueError(f"conversation too long for the {MAX_CONTEXT}-token context")
    gen = torch.Generator(device=device).manual_seed(seed)
    pad = -prompt.numel() % BLOCK_SIZE  # the reply starts on the block grid
    grid = 1.0 - torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
    blocks: list[Tensor] = []
    forwards = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        caches = prefill(model, prompt, pad)
        while (produced := sum(b.numel() for b in blocks)) < budget:
            length = min(BLOCK_SIZE, budget - produced)
            start = pad + prompt.numel() + produced
            positions = torch.arange(start, start + length, device=device)[None]
            ones = torch.ones((1, length), device=device, dtype=torch.float32)
            x = draw_noise((1, length, model.embed_rep_dim), device, gen)
            hint = torch.zeros_like(x)
            prev_ids, unchanged = None, 0
            for i in range(steps):
                t = (T_MIN + (ones - T_MIN) * grid[i]).clamp(min=T_MIN)
                t_next = (T_MIN + (ones - T_MIN) * grid[i + 1]).clamp(min=T_MIN)
                x, t = sde_backtrack(x, t, t_next, gen)
                logits, _, r = model(
                    x, t, self_cond=hint if model.self_conditioning else None, position_ids=positions,
                    decode_caches=caches, t_ref=t_next, return_flow=True,
                )  # fmt: skip
                forwards += 1
                ids = logits.argmax(dim=-1)
                if prev_ids is not None:
                    unchanged = unchanged + 1 if unchanged_until_eos(ids, prev_ids, end_id) else 0
                if i == steps - 1 or (stable_stop and unchanged >= stable_stop):
                    break
                prev_ids = ids
                x0 = hint = clean_estimate(model, logits, temperature, top_p).float()
                euler = x + ((x - x0) / t.clamp(min=EPS_MIN).unsqueeze(-1) + FLOW_RESIDUAL_SCALE * r.float()) * (t_next - t).unsqueeze(-1)
                renoised = (1.0 - t_next).unsqueeze(-1) * x0 + t_next.unsqueeze(-1) * draw_noise(x.shape, device, gen)
                x = torch.where((t_next > EPS_MIN).unsqueeze(-1), renoised, euler)
            blocks.append(ids[0])
            if bool((ids == end_id).any()) or produced + ids.shape[1] >= budget:
                break
            run_clean(model, ids, positions, caches)
    torch.cuda.synchronize()

    out = torch.cat(blocks).tolist()
    reply = out[: out.index(end_id)] if end_id in out else out
    return {
        "text": tokenizer.decode(reply, skip_special_tokens=True).strip(),
        "reply_ids": reply,
        "ids": out,
        "n_tokens": len(reply),
        "n_blocks": len(blocks),
        "forwards": forwards,
        "wall_s": time.perf_counter() - t0,
    }
