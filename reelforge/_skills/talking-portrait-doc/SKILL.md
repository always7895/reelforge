---
name: talking-portrait-doc
description: ComfyUI 14B talking portraits, J/L-cut timelines, and lip-sync/color gates.
---

```bash
reelforge talking-portrait plan spec.json --manifest M.json --out out/tp
reelforge doc-timeline validate doc.json && reelforge lip-sync film.mp4 --strict-naturalness --json
```
- Require `consent_recorded=True`, non-speaking lip lock, continuous room tone, and `HOLD` lock.
