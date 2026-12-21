"""Evaluates a sampler on GSM8K, MATH-500 and HumanEval and writes one row per problem.

  python scripts/evaluate.py --sampler bfl  --steps 32 --stable-stop 4 --out results/heldout/bfl_32steps.json
  python scripts/evaluate.py --sampler fast --steps 24 --stable-stop 2 --out results/heldout/fast_24steps.json
  python scripts/evaluate.py --sampler fast --steps 24 --stable-stop 2 --adapter runs/lora_math/adapter.pt \
      --out results/heldout/fast_24steps_lora_math.json

The default split is the held-out one behind the README numbers. HumanEval runs generated code in a subprocess.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flung_fast import generate, load_adapter, prepare  # noqa: E402
from flung_fast.data import benchmark_items  # noqa: E402
from flung_fast.sampler import BLOCK_SIZE  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="black-forest-labs/flung-8b", help="Hub id or local directory")
    p.add_argument("--sampler", choices=["bfl", "fast"], default="fast", help="bfl = the model's own generate_chat")
    p.add_argument("--steps", type=int, default=24, help="denoising steps per 128-token block")
    p.add_argument("--stable-stop", type=int, default=2, help="commit a block after n unchanged readouts (0 = off)")
    p.add_argument("--adapter", default="", help="LoRA checkpoint from scripts/distill.py, merged into the weights")
    p.add_argument("--gsm8k", type=int, nargs=2, default=(120, 500), metavar=("START", "N"))
    p.add_argument("--math500", type=int, nargs=2, default=(150, 350), metavar=("START", "N"))
    p.add_argument("--humaneval", type=int, nargs=2, default=(80, 84), metavar=("START", "N"))
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=1973)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    items = benchmark_items(gsm8k=tuple(args.gsm8k), math500=tuple(args.math500), humaneval=tuple(args.humaneval), seed=args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
    if args.sampler == "fast":
        prepare(model, steps=(args.steps, 64))
    if args.adapter:
        load_adapter(model, args.adapter, merge=True)

    rows = []
    for n, it in enumerate(items, 1):
        msgs = [{"role": "user", "content": it["prompt"]}]
        if args.sampler == "bfl":
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = model.generate_chat(msgs, tok, steps=args.steps, stable_stop=args.stable_stop, max_new_tokens=args.max_new_tokens, seed=it["seed"])
            torch.cuda.synchronize()
            n_blocks = min(args.max_new_tokens // BLOCK_SIZE, -(-(o["n_tokens"] + 1) // BLOCK_SIZE))  # generate_chat reports NFE per block only
            out = {"text": o["text"], "n_tokens": o["n_tokens"], "n_blocks": n_blocks,
                   "forwards": round(o["nfe_per_block"] * n_blocks), "wall_s": time.perf_counter() - t0}  # fmt: skip
        else:
            out = generate(model, tok, msgs, steps=args.steps, stable_stop=args.stable_stop, max_new_tokens=args.max_new_tokens, seed=it["seed"])
        rows.append({"suite": it["suite"], "id": it["id"], "ok": bool(it["grade"](out["text"])), "n_tokens": out["n_tokens"],
                     "n_blocks": out["n_blocks"], "forwards": out["forwards"], "wall_s": round(out["wall_s"], 3)})  # fmt: skip
        if n % 50 == 0 or n == len(items):
            print(f"{n}/{len(items)}  accuracy {100 * sum(r['ok'] for r in rows) / n:.1f}%  "
                  f"{sum(r['forwards'] for r in rows) / n:.1f} forwards  {sum(r['wall_s'] for r in rows) / n:.2f} s/problem", flush=True)  # fmt: skip

    settings = {k: v for k, v in vars(args).items() if k != "out"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({**settings, "configs": [{"steps": args.steps, "block_size": BLOCK_SIZE, "rows": rows}]}, indent=1) + "\n")


if __name__ == "__main__":
    main()
