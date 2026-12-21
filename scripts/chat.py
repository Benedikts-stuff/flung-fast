"""Chat with FLUNG-8B using the fast sampler.

  python scripts/chat.py "A train leaves at 9:40 and arrives at 13:15. How long is the trip in minutes?"
  python scripts/chat.py --adapter runs/lora_math/adapter.pt "Write a Python function that merges two sorted lists."
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flung_fast import generate, load_adapter, prepare  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt")
    p.add_argument("--model", default="black-forest-labs/flung-8b", help="Hub id or local directory")
    p.add_argument("--adapter", default="", help="LoRA checkpoint from scripts/distill.py")
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--stable-stop", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=1973)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
    prepare(model, steps=(args.steps, 64))
    if args.adapter:
        load_adapter(model, args.adapter)
    out = generate(model, tok, [{"role": "user", "content": args.prompt}], steps=args.steps, stable_stop=args.stable_stop,
                   max_new_tokens=args.max_new_tokens, seed=args.seed)  # fmt: skip
    print(out["text"])
    print(f"\n{out['n_tokens']} tokens · {out['forwards']} forward passes · {out['wall_s']:.2f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
