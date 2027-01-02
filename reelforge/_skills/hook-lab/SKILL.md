---
name: hook-lab
description: A/B hook discipline, cross-film dedup, and honest reporting.
---

```bash
reelforge hooks examples/brief.json --axes axes.json --out variants
```
- Open on physical subject (not logo), vary one control variable per A/B test, enforce zero cross-film clip reuse (`UNVERIFIED`).
