| Sampler | Benchmark | n | Accuracy | Δ vs BFL (pp, 95% CI) | only run / only BFL correct | Forwards / problem | Seconds / problem | Tokens / s | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BFL sampler · 32 steps | GSM8K | 500 | 87.8% | – | – | 24.2 | 1.42 | 94 | 1.00× |
| BFL sampler · 32 steps | MATH-500 | 350 | 45.4% | – | – | 54.3 | 3.20 | 93 | 1.00× |
| BFL sampler · 32 steps | HumanEval | 84 | 52.4% | – | – | 25.3 | 1.56 | 120 | 1.00× |
| BFL sampler · 32 steps | All 934 problems | 934 | 68.7% | – | – | 35.6 | 2.10 | 95 | 1.00× |
| Optimized sampler · 24 steps · no training | GSM8K | 500 | 87.0% | -0.8 ± 2.1 | 12 / 16 | 17.8 | 0.66 | 202 | 2.16× |
| Optimized sampler · 24 steps · no training | MATH-500 | 350 | 44.9% | -0.6 ± 3.5 | 19 / 21 | 41.8 | 1.55 | 192 | 2.07× |
| Optimized sampler · 24 steps · no training | HumanEval | 84 | 51.2% | -1.2 ± 5.2 | 2 / 3 | 18.8 | 0.75 | 254 | 2.09× |
| Optimized sampler · 24 steps · no training | All 934 problems | 934 | 68.0% | -0.7 ± 1.8 | 33 / 40 | 26.9 | 1.00 | 200 | 2.10× |
| + distilled LoRA · math prompts | GSM8K | 500 | 88.6% | +0.8 ± 1.8 | 13 / 9 | 13.1 | 0.50 | 261 | 2.84× |
| + distilled LoRA · math prompts | MATH-500 | 350 | 44.9% | -0.6 ± 3.8 | 22 / 24 | 32.8 | 1.25 | 239 | 2.57× |
| + distilled LoRA · math prompts | HumanEval | 84 | 48.8% | -3.6 ± 6.2 | 2 / 5 | 15.2 | 0.63 | 313 | 2.49× |
| + distilled LoRA · math prompts | All 934 problems | 934 | 68.6% | -0.1 ± 1.8 | 37 / 38 | 20.7 | 0.79 | 252 | 2.65× |
| + distilled LoRA · math, code & chat prompts | GSM8K | 500 | 87.4% | -0.4 ± 2.0 | 12 / 14 | 12.9 | 0.49 | 271 | 2.89× |
| + distilled LoRA · math, code & chat prompts | MATH-500 | 350 | 42.6% | -2.9 ± 4.1 | 22 / 32 | 31.9 | 1.21 | 245 | 2.66× |
| + distilled LoRA · math, code & chat prompts | HumanEval | 84 | 50.0% | -2.4 ± 7.4 | 4 / 6 | 14.3 | 0.59 | 312 | 2.65× |
| + distilled LoRA · math, code & chat prompts | All 934 problems | 934 | 67.2% | -1.5 ± 2.0 | 38 / 52 | 20.2 | 0.77 | 259 | 2.74× |
| BFL sampler, run again (noise floor) | GSM8K | 500 | 88.2% | +0.4 ± 0.6 | 2 / 0 | 24.3 | 1.45 | 93 | 0.99× |
| BFL sampler, run again (noise floor) | MATH-500 | 350 | 43.7% | -1.7 ± 3.7 | 19 / 25 | 54.4 | 3.29 | 91 | 0.97× |
| BFL sampler, run again (noise floor) | HumanEval | 84 | 52.4% | +0.0 ± 0.0 | 0 / 0 | 26.3 | 1.67 | 116 | 0.94× |
| BFL sampler, run again (noise floor) | All 934 problems | 934 | 68.3% | -0.4 ± 1.4 | 21 / 25 | 35.8 | 2.16 | 94 | 0.98× |
