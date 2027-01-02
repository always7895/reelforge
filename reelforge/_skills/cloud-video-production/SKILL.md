---
name: cloud-video-production
description: CLI-first schema, rights, T4 Int8 precision, and GPU isolation rules.
---

```bash
reelforge schema brief && reelforge schema licenses && reelforge lint-rules --all
```
- Stay `HOLD` (`REELFORGE_DISABLE_LOCAL_GPU=1`, `auto_publish_allowed=false`); block L3/pickle/T4-FP16/`/content/` paths.
- Keep unverified rights `"unknown"`, require `consent_recorded=True`, stop on CAPTCHA/login.
