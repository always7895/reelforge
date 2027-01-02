---
name: viral-style-benchmark
description: 7-track benchmarks, >= 85 excellence gate, and production bible.
---

```bash
reelforge benchmark-style --style luxury_editorial --video film.mp4 --with-anti-slop --json
```
- Require >= 85 (`PASS_EXCELLENCE`) + clean `anti-slop`; treat `FAIL_TOY_QUALITY` as hard stop.
