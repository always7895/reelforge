---
name: cloud-video-production
description: Minimal CLI-first safety, rights, and consent pointers for ReelForge.
---

# Video production

Run live schemas and mechanical linters before editing any brief or plan (`HOLD` default, `REELFORGE_DISABLE_LOCAL_GPU=1`):

```bash
reelforge schema brief && reelforge schema licenses && reelforge lint-rules --all
```

- Never enable `--approve-publish`, `--confirm-rights`, `--force-republish`, `--max-usd > 0`, or `--force-resend` without human sign-off after watching the film (with sound and muted).
- Keep unverified third-party rights `"unknown"`; never set `consent_recorded=True` without documented human consent; stop on CAPTCHA/login walls or unknown remote status.
