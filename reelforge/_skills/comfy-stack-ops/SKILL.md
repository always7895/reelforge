---
name: comfy-stack-ops
description: Manage comfy-stack-manifest/v1 and sota-stack audits, storage, and routing.
---

```bash
reelforge comfy-stack audit --manifest M.json --commercial-only
reelforge sota-stack --capability i2v
```
- Block `L3_NON_COMMERCIAL_ONLY`, unverified `L2_CONDITIONAL`, and `.ckpt/.pt` pickle weights; keep >= 20 GB headroom.
