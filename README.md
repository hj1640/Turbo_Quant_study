# TurboQuant study: reproduction, KV-cache analysis, and edge measurement

Undergraduate research project (URP, SKKU, Fall 2026, advisor Prof. Yul-hwa Kim) on
[TurboQuant](https://arxiv.org/abs/2504.19874) (Zandieh et al., ICLR 2026), an online vector quantizer for LLM KV caches.

1. **Reproduce** Algorithm 1 (Q_mse) and Algorithm 2 (Q_prod) from scratch on synthetic vectors.
2. **Apply** my Q_mse to real model KV caches (fake quantization) and find why Qwen2.5 collapses.
3. **Measure** a TurboQuant KV cache on a Jetson Orin Nano 8GB with llama.cpp (accuracy, memory, decode speed).

## Repository layout

```
notebooks/
  01_algorithm_verification.ipynb   rotation, Lloyd-Max codebook, Q_mse, Q_prod, bounds (synthetic, d=128)
  02_kv_cache_ppl.ipynb             Q_mse inside HF DynamicCache: Qwen2.5-1.5B/7B, Llama-3.1-8B, layer-0 ablation
  results/layer0_test.txt           layer-0 ablation log (server run, 2026-11-23)
jetson/
  commands.md                       build and measurement commands
  results/ppl.csv, kv_memory.csv, decode_speed.csv
references/                         MIT Efficient AI course material (submodule)
```

All numbers below come from the saved outputs in these notebooks or from the Jetson logs summarized in `jetson/results/`.

## 1. Algorithm reproduction (synthetic, d = 128, 10,000 unit vectors)

| bits | Q_mse MSE (mine) |
|-|-|
| 1 | 0.360 |
| 2 | 0.116 |
| 3 | 0.0339 |
| 4 | 0.0093 |

These match the paper's reported values, and all four points fall between the lower bound 4^−b and the upper bound (√3·π/2)·4^−b.
Q_mse shrinks inner products (slope 0.63 at b = 1, close to 2/π), while Q_prod keeps slope ≈ 1 at the cost of higher variance.

## 2. Real KV cache, fake quantization (WikiText-2, 2048 × 30 windows)

| model | FP16 | K+V 4-bit | K+V 4-bit, key mean removed |
|-|-|-|-|
| Qwen2.5-1.5B-Instruct | 9.833 | 8,713 | 10.087 |
| Qwen2.5-7B-Instruct | 7.477 | 6,128 | 7.581 |
| Llama-3.1-8B-Instruct | 7.643 | 7.759 | 7.784 |

- On Qwen2.5-1.5B, quantizing only K gives 9,258 and only V gives 9.90, so the collapse comes from the keys.
- Share of the shared (mean) key component, layer 0 vs. other layers: Qwen2.5-1.5B 0.999 vs 0.494, Qwen2.5-7B 0.996 vs 0.498, Llama-3.1-8B 0.458 vs 0.495.
- Layer-0 ablation on Qwen2.5-1.5B (K only, 4-bit): all layers 9,257.6, all except layer 0 10.260, layer 0 only 7,120.0.
  Layer 0 alone is enough to cause the collapse, and skipping it alone restores the model.
  These values come from the logged run in `notebooks/results/layer0_test.txt`; the re-entered notebook cell has not been re-run yet.
- Subtracting the per-head key mean before quantization does not change attention (q·μ is the same constant for every key) and removes the collapse.
  The mean here is taken over the whole window, which is an oracle setting.

## 3. Jetson Orin Nano 8GB (llama.cpp with TurboQuant KV types)

Qwen2.5-1.5B-Instruct FP16 weights, MAXN_SUPER, flash attention on. llama.cpp perplexity is not comparable with the Hugging Face numbers above.

| K / V cache | PPL | KV @ 32K (MiB) | decode tok/s @ 32K |
|-|-|-|-|
| f16 / f16 | 9.06 | 896 | 15.66 |
| turbo4 / turbo4 | 4,812 | 231 | 15.96 |
| q8_0 / turbo4 | 9.14 | 354 | 9.13 |
| q8_0 / q4_0 | 9.13 | — | — |
| q4_0 / q4_0 | 2,540 | 252 | 6.75 |

- Quantizing keys to 4 bits collapses Qwen2.5 on the real engine too; keeping K at q8_0 and quantizing V fixes accuracy.
- Mixed q8_0 / q4_0 falls back to CPU for part of the graph (58 graph splits vs 2), which slows evaluation about 5×.
- See `jetson/results/` for all contexts (8K to 128K) and the Llama-3.2-1B control.

## Related work

The Qwen key-bias issue and the mean-removal fix were reported independently before this project, in
TurboQuantDC (per-head key mean removal) and vLLM PRs #59671, #59674, and #63081.
This repository is an independent reproduction with a per-layer analysis and measurements on an edge device.
