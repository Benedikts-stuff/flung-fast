"""Flow-map step distillation of FLUNG-8B into a LoRA, with the released model as its own teacher.

FLUNG paper, Sec. 5.3, Eq. 12: for nodes t_i > t_j of the teacher's sampling trajectory the student jumps
x_{t_i} -> t_j in one forward pass and is trained with KL(teacher's last prediction into t_j || student).
Here the teacher is the frozen model on a `--teacher-steps` grid (LoRA off) and the student (LoRA on) learns the
jumps of the coarser `--student-steps` grid. One optimizer step covers all jumps of one 128-token block.

  python scripts/distill.py --mix math --out runs/lora_math   # ~15 min on one RTX 3090
  python scripts/distill.py --mix mix  --max-steps 450 --out runs/lora_mix
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flung_fast import generate, prepare  # noqa: E402
from flung_fast.data import distill_prompts  # noqa: E402
from flung_fast.lora import get_lora_state_dict, inject_lora_and_checkpointing, reference_policy  # noqa: E402
from flung_fast.sampler import (  # noqa: E402
    BLOCK_SIZE, END_OF_TURN, clean_estimate, draw_noise, prefill, render_prompt, run_clean, sde_backtrack, time_grid,
)  # fmt: skip


@torch.no_grad()
def teacher_block(model, caches, positions, gen, *, steps: int, m: int, temperature: float = 0.3, top_p: float = 0.9):
    """The sampler on the full `steps` grid without early stop. At every m-th step it keeps the state and
    self-conditioning hint the student starts from, and the logits of the last fine step into the next node."""
    L, dev = positions.shape[1], positions.device
    x = draw_noise((1, L, model.embed_rep_dim), dev, gen)
    hint = torch.zeros_like(x)
    ts = time_grid(steps, dev)
    starts, targets = [], []
    for i in range(steps):
        if i % m == 0:
            starts.append((x, hint))
        t = torch.full((1, L), float(ts[i]), device=dev)
        t_next = torch.full((1, L), float(ts[i + 1]), device=dev)
        xs, s = sde_backtrack(x, t, t_next, gen)
        logits, _ = model(xs, s, self_cond=hint, position_ids=positions, decode_caches=caches, t_ref=t_next)
        if i % m == m - 1:
            targets.append(logits.float())
        if i == steps - 1:
            break
        x0 = hint = clean_estimate(model, logits, temperature, top_p).float()
        x = (1.0 - t_next).unsqueeze(-1) * x0 + t_next.unsqueeze(-1) * draw_noise(x.shape, dev, gen)
    return logits.argmax(dim=-1), ts, starts, targets


def student_backward(model, caches, positions, ts, starts, targets, gen, *, m: int) -> tuple[float, list[float]]:
    """Accumulates the gradient of the mean KL over all coarse jumps of one block.
    Returns the mean KL and the per-jump argmax agreement with the teacher."""
    L, dev = positions.shape[1], positions.device
    kls, agree = [], []
    for c, ((x, hint), target) in enumerate(zip(starts, targets)):
        t = torch.full((1, L), float(ts[c * m]), device=dev)
        t_next = torch.full((1, L), float(ts[(c + 1) * m]), device=dev)
        xs, s = sde_backtrack(x, t, t_next, gen)  # the coarse sampler's own, larger backtrack
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(xs, s, self_cond=hint, position_ids=positions, decode_caches=caches, t_ref=t_next)
        kl = F.kl_div(F.log_softmax(logits.float(), -1), F.log_softmax(target, -1), log_target=True, reduction="sum") / L
        (kl / len(starts)).backward()
        kls.append(kl.item())
        agree.append(float((logits.argmax(-1) == target.argmax(-1)).float().mean()))
    return sum(kls) / len(kls), agree


def cosine_lr(step: int, max_steps: int, warmup: int, base: float, floor: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return floor + 0.5 * (base - floor) * (1.0 + math.cos(math.pi * progress))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="black-forest-labs/flung-8b", help="Hub id or local directory")
    p.add_argument("--out", required=True, help="directory for adapter.pt and metrics.jsonl")
    p.add_argument("--mix", choices=["math", "mix"], default="math", help="math = GSM8K + MATH; mix = 50%% math, 35%% code, 15%% chat")
    p.add_argument("--teacher-steps", type=int, default=32)
    p.add_argument("--student-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--max-blocks", type=int, default=4, help="blocks per prompt")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    assert args.teacher_steps % args.student_steps == 0, "the student grid must be a sub-grid of the teacher grid"
    m = args.teacher_steps // args.student_steps

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = distill_prompts(args.mix, seed=args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
    prepare(model, steps=(args.student_steps, args.teacher_steps, 64))
    params = inject_lora_and_checkpointing(model, rank=args.lora_rank, alpha=2.0 * args.lora_rank)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    end_id = int(tok.convert_tokens_to_ids(END_OF_TURN))
    dev = torch.device("cuda")

    def setup(prompt_text: str, seed: int):
        msgs = [{"role": "user", "content": prompt_text}]
        prompt = render_prompt(tok, msgs).to(dev)
        return msgs, prompt, -prompt.numel() % BLOCK_SIZE, torch.Generator(device=dev).manual_seed(seed)

    # Self-check: the teacher loop must reproduce the sampler (same seed, no early stop) on one block.
    msgs, prompt, pad, gen = setup(prompts[0][1], args.seed)
    positions = torch.arange(pad + prompt.numel(), pad + prompt.numel() + BLOCK_SIZE, device=dev)[None]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ids, *_ = teacher_block(model, prefill(model, prompt, pad), positions, gen, steps=args.teacher_steps, m=m)
    ref = generate(model, tok, msgs, steps=args.teacher_steps, stable_stop=0, max_new_tokens=BLOCK_SIZE, seed=args.seed)
    match = sum(a == b for a, b in zip(ids[0].tolist(), ref["ids"])) / BLOCK_SIZE
    assert match >= 0.9, f"teacher loop diverges from the sampler ({100 * match:.0f}% identical tokens)"

    step, cursor, t0 = 0, 0, time.perf_counter()
    while step < args.max_steps:
        cursor += 1
        source, prompt_text = prompts[cursor % len(prompts)]
        _, prompt, pad, gen_t = setup(prompt_text, args.seed * 7919 + cursor)
        gen_s = torch.Generator(device=dev).manual_seed(args.seed * 104729 + cursor)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            with reference_policy(model):
                caches_t = prefill(model, prompt, pad)
            caches_s = prefill(model, prompt, pad)  # at inference the student reads its own clean-context K/V
        for b in range(args.max_blocks):
            start = pad + prompt.numel() + b * BLOCK_SIZE
            positions = torch.arange(start, start + BLOCK_SIZE, device=dev)[None]
            with torch.autocast("cuda", dtype=torch.bfloat16), reference_policy(model):
                ids, ts, starts, targets = teacher_block(model, caches_t, positions, gen_t, steps=args.teacher_steps, m=m)
            if int(ids[0, 0]) == end_id:  # the answer ended on the block boundary: nothing to learn here
                break
            step += 1
            lr = cosine_lr(step - 1, args.max_steps, args.warmup_steps, args.lr, 0.1 * args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            kl, agree = student_backward(model, caches_s, positions, ts, starts, targets, gen_s, m=m)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            del starts, targets

            rec = {"step": step, "source": source, "lr": lr, "kl": round(kl, 4), "agree": round(sum(agree) / len(agree), 4),
                   "agree_per_jump": [round(a, 3) for a in agree], "grad_norm": round(grad_norm, 3), "block": b}  # fmt: skip
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            if step % 10 == 0:
                print(f"step {step}/{args.max_steps}  kl {kl:.3f}  agreement {100 * rec['agree']:.1f}%  "
                      f"{(time.perf_counter() - t0) / step:.1f} s/step", flush=True)  # fmt: skip
            if step % args.save_every == 0 or step == args.max_steps:
                torch.save({"step": step, "lora_config": model._lora_config, "lora_state_dict": get_lora_state_dict(model),
                            "args": vars(args)}, out / "adapter.pt")  # fmt: skip
            if step >= args.max_steps or bool((ids == end_id).any()):
                break
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                with reference_policy(model):
                    run_clean(model, ids, positions, caches_t)
                run_clean(model, ids, positions, caches_s)


if __name__ == "__main__":
    main()
