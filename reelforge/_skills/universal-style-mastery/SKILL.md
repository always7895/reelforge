---
name: universal-style-mastery
description: Route 22 StylePacks, same-track benchmarks, Colab GPU/Flow recipes, CPU engines, and editorial VF typography.
---

# Universal style mastery

```bash
reelforge styles --json && reelforge benchmark-style --list && reelforge cloud-recipe --style luxury_editorial --target flow --out out/flow
```

- Benchmark >= 3 same-track references first; send heavy cinema/anime/FOOH/HD-2D visuals to Flow + Colab GPU (`cloud-recipe`) and keep `mini3d`/`puppet2d` for deterministic CPU motion.
- Enforce `benchmark-style` >= 85 (`PASS_EXCELLENCE`). For silent luxury ads: omit TTS, hold >50% text-free frames, lock VF `font_weight=620`, set `strip_trailing_punct=True`.
