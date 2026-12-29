---
name: creator-visual-grammar
description: Visual restraint, Shotcraft continuous camera, anti-slop, and WCAG rules.
---

# Visual grammar

```bash
reelforge shotcraft --list-recipes --json && reelforge anti-slop --video film.mp4 --json
```

- Fix WCAG contrast via color/backing, never weaken gates; prefer `shotcraft` One-Take cameras.
- Pass `anti-slop` (zero neon slop, cliches, or badge clutter); verify custom LUT rights.
