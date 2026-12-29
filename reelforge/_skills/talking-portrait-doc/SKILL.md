---
name: talking-portrait-doc
description: ComfyUI 14B talking portraits, J/L-cut timelines, and lip-sync/color gates.
---

# Talking-portrait & doc

```bash
reelforge talking-portrait plan spec.json --manifest M.json --out out/tp
reelforge doc-timeline validate doc.json && reelforge lip-sync film.mp4 --strict-naturalness --json
```

- Resolve weights by `role_id` (`consent_recorded=True`, never override FPS headers).
- Keep `director` locked (`HOLD`, `auto_publish_allowed=False`).
