---
name: cloud-video-production
description: CLI-first safety, rights, L2 consent, and GPU isolation rules for ReelForge.
---

# Video production

Run schemas and linters before editing (`HOLD` default, `REELFORGE_DISABLE_LOCAL_GPU=1`):

```bash
reelforge schema brief && reelforge schema licenses && reelforge lint-rules --all
```

- Never pass `--approve-publish`, `--confirm-rights`, `--force-republish`, `--max-usd > 0`, or `--force-resend` without human sign-off after watching the film.
- Keep unverified rights `"unknown"`; `enhance-stage --matte sam3` requires L2 commercial confirmation (default L1 `sam2_birefnet`); stop on CAPTCHA/login walls.
