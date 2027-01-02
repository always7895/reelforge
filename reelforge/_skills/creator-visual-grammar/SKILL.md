---
name: creator-visual-grammar
description: Visual restraint, Shotcraft camera, safe-zone chyron, anti-slop, and WCAG rules.
---

```bash
reelforge sota-gate --chyron-preview && reelforge anti-slop --video film.mp4 --json
```
- Keep WCAG contrast via color/backing (never weaken gates), clamp chyrons inside 5-platform safe zones, verify LUT rights.
