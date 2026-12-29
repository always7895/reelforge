---
name: comfy-stack-ops
description: Manage comfy-stack-manifest/v1 audits, storage plans, and mount YAMLs.
---

# ComfyUI model stack

```bash
reelforge comfy-stack audit --manifest M.json --commercial-only
reelforge comfy-stack plan --manifest M.json --free-gb 120
```

- `--commercial-only` blocks `L3_NON_COMMERCIAL_ONLY` and unverified `L2_CONDITIONAL`.
- Never auto-delete existing files; keep >= 20 GB headroom.
