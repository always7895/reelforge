---
name: cloud-video-production
description: CLI-first safety, rights, L2 consent, and GPU isolation rules.
---

# Video production

```bash
reelforge schema brief && reelforge schema licenses && reelforge lint-rules --all
```

- Stay `HOLD` (`REELFORGE_DISABLE_LOCAL_GPU=1`); never publish, confirm rights, or spend without sign-off.
- Keep unverified rights `"unknown"`; `sam3` needs L2 confirmation; stop on CAPTCHA/login.
