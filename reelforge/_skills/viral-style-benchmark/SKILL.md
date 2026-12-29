---
name: viral-style-benchmark
description: 7-track benchmarks, >= 85 excellence gate, Colab/Flow recipes, and bible.
---

# Viral style benchmark

```bash
reelforge benchmark-style --style luxury_editorial --video film.mp4 --with-anti-slop --json
```

- Benchmark >= 3 references; prefer Flow 2K+Omni/Veo and Colab Cycles GPU over flat placeholders.
- Require >= 85 (`PASS_EXCELLENCE`) + clean `anti-slop`; treat `FAIL_TOY_QUALITY` as hard stop.
