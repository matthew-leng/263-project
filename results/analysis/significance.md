# AD-VQA60 — statistical significance

Bootstrap = 10,000 resamples · seed = 12345 · α = 0.05 · chance = 25%. Correctness is strict (empty prediction = incorrect, denominator = 60), so all conditions are fully paired by item.


## 1. Accuracy vs. chance (25%)

| Model | Prompt | Acc | 95% CI | p vs chance | |
|---|---|--:|---|--:|:--|
| Qwen2-VL-7B | baseline | 40.0% | [28.3%, 53.3%] | 0.0075 | ** |
| Qwen2-VL-7B | grounded | 50.0% | [38.3%, 63.3%] | 0.0000 | *** |
| Qwen3-VL-30B | baseline | 45.0% | [31.7%, 58.3%] | 0.0006 | *** |
| Qwen3-VL-30B | grounded | 51.7% | [38.3%, 65.0%] | 0.0000 | *** |
| GPT-4o | baseline | 55.0% | [41.7%, 66.7%] | 0.0000 | *** |
| GPT-4o | grounded | 43.3% | [31.7%, 55.0%] | 0.0015 | ** |

## 2. Grounded-prompt remedy (baseline → grounded, paired)

| Model | Base | Grnd | Δ | 95% CI on Δ | McNemar b/c | p | |
|---|--:|--:|--:|---|:--:|--:|:--|
| Qwen2-VL-7B | 40.0% | 50.0% | +10.0 pt | [+0.0, +20.0] | 2/8 | 0.1094 | ns |
| Qwen3-VL-30B | 45.0% | 51.7% | +6.7 pt | [-5.0, +18.3] | 4/8 | 0.3877 | ns |
| GPT-4o | 55.0% | 43.3% | -11.7 pt | [-21.7, -1.7] | 9/2 | 0.0654 | ns |

*Per-axis remedy (McNemar):*

| Model | Axis | Δ | b/c | p |
|---|---|--:|:--:|--:|
| Qwen2-VL-7B | spatial | +5.0 pt | 1/2 | 1.0000 |
| Qwen2-VL-7B | temporal | +5.0 pt | 1/2 | 1.0000 |
| Qwen2-VL-7B | 3d | +20.0 pt | 0/4 | 0.1250 |
| Qwen3-VL-30B | spatial | +10.0 pt | 1/3 | 0.6250 |
| Qwen3-VL-30B | temporal | +5.0 pt | 2/3 | 1.0000 |
| Qwen3-VL-30B | 3d | +5.0 pt | 1/2 | 1.0000 |
| GPT-4o | spatial | -15.0 pt | 3/0 | 0.2500 |
| GPT-4o | temporal | -5.0 pt | 2/1 | 1.0000 |
| GPT-4o | 3d | -15.0 pt | 4/1 | 0.3750 |

## 3. Pairwise model comparison (paired by item, McNemar)

| Prompt | A vs B | Acc A | Acc B | wins A/B | p | |
|---|---|--:|--:|:--:|--:|:--|
| baseline | Qwen2-VL-7B vs Qwen3-VL-30B | 40.0% | 45.0% | 12/15 | 0.7011 | ns |
| baseline | Qwen2-VL-7B vs GPT-4o | 40.0% | 55.0% | 12/21 | 0.1628 | ns |
| baseline | Qwen3-VL-30B vs GPT-4o | 45.0% | 55.0% | 4/10 | 0.1796 | ns |
| grounded | Qwen2-VL-7B vs Qwen3-VL-30B | 50.0% | 51.7% | 11/12 | 1.0000 | ns |
| grounded | Qwen2-VL-7B vs GPT-4o | 50.0% | 43.3% | 17/13 | 0.5847 | ns |
| grounded | Qwen3-VL-30B vs GPT-4o | 51.7% | 43.3% | 10/5 | 0.3018 | ns |

_Significance: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant._
