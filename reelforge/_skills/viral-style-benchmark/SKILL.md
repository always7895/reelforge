---
name: viral-style-benchmark
description: 7-track benchmarks, anti-slop >= 85 excellence gate, Colab/Flow recipes, and production bible.
---

# Viral style benchmark

```bash
reelforge benchmark-style --style luxury_editorial --video film.mp4 --with-anti-slop --json
reelforge produce-bible --topic "Subject" --style luxury_editorial --out out/bible
```

- Benchmark >= 3 same-track references first; prioritize Flow 2K+Omni/Veo and Colab Cycles GPU over flat placeholders.
- Require >= 85 (`PASS_EXCELLENCE`) + clean `anti-slop`; treat `FAIL_TOY_QUALITY` / `SOFT_BLUR_DETAIL` as hard stops.
