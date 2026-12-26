---
name: hook-lab
description: Minimal CLI-first A/B hook discipline and honest analysis pointers for ReelForge.
---

# Hook lab

```bash
reelforge hooks examples/brief.json --axes axes.json --out variants && reelforge audit-production plan.json
```

- Every forecast is `UNVERIFIED`; pre-register metric, sample size, and end date before publishing, varying one control-first variable per test.
- Open on the physical subject (never a logo) with non-redundant text; report `INSUFFICIENT_SAMPLE` / `NO_DIFFERENCE_FOUND` honestly rather than picking winners by aesthetics.
