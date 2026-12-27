---
name: viral-style-benchmark
description: Same-track viral benchmarks, Colab GPU/Flow recipes, and >= 85 visual excellence gate.
---

# Viral style benchmark

```bash
reelforge benchmark-style --style luxury_editorial --video film.mp4 --json
reelforge cloud-recipe --style anime_cinematic_cm --target colab --out out/colab
```

- Benchmark >= 3 same-track references first; prioritize Flow 2K+Omni/Veo and Colab Cycles GPU over flat placeholders.
- Require >= 85 (`PASS_EXCELLENCE`) across all 6 axes; treat `FAIL_TOY_QUALITY` as a hard stop and fix every defect before delivery.
