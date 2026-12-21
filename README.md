<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <img src=".github/assets/banner-light.svg" alt="flung-fast: 2x faster sampling for FLUNG-8B, without training" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.5+">
  <img src="https://img.shields.io/badge/CUDA-RTX%203090%2024%20GB-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA RTX 3090 24 GB">
  <a href="https://huggingface.co/BNENGL/flung-8b-fast"><img src="https://img.shields.io/badge/Hugging%20Face-flung--8b--fast-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Model on Hugging Face"></a>
</p>

<p align="center"><b>2.1× faster without training, 2.7× with a 15-minute LoRA, at the same accuracy.</b></p>

A faster sampler for Black Forest Labs' [FLUNG-8B](https://huggingface.co/black-forest-labs/flung-8b) language flow
model, plus an optional step-distilled adapter. Measured against BFL's own sampler on 934 held-out problems, with no
statistically significant accuracy change.

![Accuracy against speedup on GSM8K, MATH-500 and HumanEval](assets/fig1_speed_vs_accuracy.png)

| Sampler | Accuracy (934 problems) | Δ vs BFL | Forward passes | Seconds / problem | Speedup |
|---|---:|---:|---:|---:|---:|
| BFL `generate_chat`, 32 steps | 68.7% | – | 35.6 | 2.10 | 1.00× |
| **flung-fast, 24 steps** | 68.0% | −0.7 ± 1.8 | 26.9 | 1.00 | **2.10×** |
| flung-fast + [distilled LoRA (math)](https://huggingface.co/BNENGL/flung-8b-fast) | 68.6% | −0.1 ± 1.8 | 20.7 | 0.79 | 2.65× |
| flung-fast + distilled LoRA (math, code, chat) | 67.2% | −1.5 ± 2.0 | 20.2 | 0.77 | 2.74× |

One RTX 3090, bf16, batch 1. Δ is the paired difference in percentage points with a 95% interval; running BFL's own
sampler twice already moves it by −0.4 ± 1.4. Per-benchmark numbers are in [`results/summary.md`](results/summary.md).

## Quickstart

```bash
git clone https://github.com/Benedikts-stuff/flung-fast && cd flung-fast
pip install -e .
python scripts/chat.py "A train leaves at 9:40 and arrives at 13:15. How long is the trip in minutes?"
```

```python
import torch
from transformers import AutoModel, AutoTokenizer
from flung_fast import generate, prepare

repo = "black-forest-labs/flung-8b"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
prepare(model)  # once: memory fix + precomputed adaLN table

out = generate(model, tokenizer, [{"role": "user", "content": "What is 17 + 25?"}])
print(out["text"], out["forwards"], out["wall_s"])
```

For the distilled weights, set `repo = "BNENGL/flung-8b-fast"`. They are on
[Hugging Face](https://huggingface.co/BNENGL/flung-8b-fast) with the adapter merged in, plus both adapters separately.

`generate` is a drop-in for the model's `generate_chat`: same denoising process, same temperature, top-p and seed
semantics. Peak GPU memory during generation drops from 20.2 GiB to 12.5 GiB.

## How it works

FLUNG writes 128 tokens at a time: each block starts as noise and is refined over a fixed grid of denoising steps.
Wall-clock time is the number of forward passes times the cost of one pass, and both can shrink.

![Speedup split into faster and fewer forward passes](assets/fig3_speedup_sources.png)

**Faster forward passes (1.6×).**
- *Precomputed adaLN.* 2.6B of FLUNG's 7.9B transformer parameters only turn the noise level into per-block scale,
  shift and gate vectors. The sampler visits a few hundred noise levels, so the vectors are computed once, kept on the GPU,
  and the 2.6B modulation parameters move to CPU ([`modulation.py`](flung_fast/modulation.py)).
- *Top-k clean estimate.* Every step averages token embeddings under the top-p distribution, which BFL computes by
  sorting all 151,936 logits per position. At temperature 0.3 the nucleus never held more than 16 tokens in our runs,
  so the top 64 suffice, with an exact fallback to the full vocabulary ([`sampler.py`](flung_fast/sampler.py)).

**Fewer forward passes (1.3×).**
- 24 instead of 32 steps per block, and a block is committed once its readout is unchanged for 2 steps instead of 4.
- The stability check stops at `<|im_end|>`: positions after the end of the answer keep flickering and otherwise
  delay the stop.

**Optional: step distillation (another 1.3×).** Following the paper's flow-map distillation (Sec. 5.3, Eq. 12), a
rank-16 LoRA learns to make the jumps of an 8-step grid from the frozen model's own 32-step trajectories. No labels,
no second model in memory: the teacher is the same weights with the adapter switched off. 300 steps take 15 minutes
on one RTX 3090 ([`scripts/distill.py`](scripts/distill.py)). The adapter is merged into the weights, so it adds no
runtime cost.

**Memory.** BFL's code keeps an fp32 copy of the 151,936 × 3584 embedding table during sampling. Normalizing it in
place removes a ~3 GiB peak; the fix is upstreamed as
[PR #7](https://huggingface.co/black-forest-labs/flung-8b/discussions/7) ([patch](patches/pr7-normalized-embedding-vram.patch)).

## Accuracy

![Paired accuracy difference to BFL's sampler](assets/fig2_accuracy_delta.png)

All settings were chosen on a development split (GSM8K test[20:120], MATH-500 test[50:150], HumanEval[0:80]) and
evaluated once on problems never used for any decision: GSM8K test[120:620], MATH-500 test[150:500] and
HumanEval[80:164]. GPU kernels are not bit-exact, so even BFL's sampler changes 46 of 934 outcomes when run twice;
that run is shown as the noise floor. The LoRA distilled on mixed prompts trades a little more accuracy for speed,
mostly on MATH-500 (−2.9 points, not significant).

## Reproduce

```bash
# held-out evaluation (writes one row per problem; about 30 min for BFL's sampler, 15 min for flung-fast)
python scripts/evaluate.py --sampler bfl  --steps 32 --stable-stop 4 --out results/heldout/bfl_32steps.json
python scripts/evaluate.py --sampler fast --steps 24 --stable-stop 2 --out results/heldout/fast_24steps.json

# distill an adapter and evaluate it
python scripts/distill.py --mix math --out runs/lora_math
python scripts/evaluate.py --adapter runs/lora_math/adapter.pt --out results/heldout/fast_24steps_lora_math.json

# figures and table
pip install -e ".[plots]" && python scripts/make_plots.py
```

Pass `--model /path/to/flung-8b` to use a local copy, and set `HF_DATASETS_CACHE` to reuse downloaded datasets.

## What did not work

Measured on the development split and dropped:

- **Length-reward RL** (JET-style GRPO on FLUNG's energy objective). It shortened answers, but cost scales with
  128-token blocks, not tokens, so forward passes barely moved while MATH-500 lost 7 points.
- **Smaller blocks** (32 or 64 tokens). Accuracy held, but a forward pass has a fixed cost of about 20 ms on an
  RTX 3090 regardless of block size, so more, smaller blocks were slower.
- **On-policy distillation and a weaker SDE backtrack.** Both landed on the same accuracy as plain teacher-state
  distillation.
- **A hard cap on forward passes per block, a confidence-gated stop and warped time grids.** None beat the simple
  24-step, stop-after-2 rule.

## Limitations

- One GPU (RTX 3090), batch size 1, one sampling seed on the held-out split.
- Accuracy is graded on math and code only; open-ended chat was compared by reading 16 answers side by side
  ([`results/chat_samples`](results/chat_samples)).
- The baseline is BFL's fast setting (32 steps, stop after 4). Their default of 64 steps is slower still.

## Layout

```
flung_fast/
  sampler.py      generate(), prepare(), top-k clean estimate, early stop
  modulation.py   precomputed adaLN table
  lora.py         LoRA injection, reference toggle, merge
  data.py         benchmarks, answer grading, distillation prompts
scripts/          chat.py · evaluate.py · distill.py · make_plots.py
results/heldout/  per-problem results behind every number above
```

## Citation

This work builds on the FLUNG paper and model by Black Forest Labs:

```bibtex
@article{abdessaied2026flung,
  title   = {Towards Training Your Language Flow Model from Scratch},
  author  = {Abdessaied, Adnen and Addanki, Ravichandra and Sauer, Axel and Podell, Dustin and Rombach, Robin},
  journal = {arXiv preprint arXiv:2612.06003},
  year    = {2026}
}
```

## License

Code: MIT. FLUNG-8B weights, and any adapter or checkpoint derived from them, remain under Black Forest Labs'
[CC BY-NC 4.0](https://huggingface.co/black-forest-labs/flung-8b) license.
