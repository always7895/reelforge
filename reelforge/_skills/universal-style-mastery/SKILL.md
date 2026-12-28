---
name: universal-style-mastery
description: 100-style matrix, Blender/MCP, Flow+Colab GPU, and VF typography.
---

# Universal style mastery

```bash
reelforge styles --matrix --json && reelforge blender-stage spec.json --out out/3d --json
```

- Route 100 styles (`styles-matrix`) and 22 StylePacks; send 3D/FOOH to `blender-stage` (`BLACKMAN_HARRIS`, `Khronos PBR Neutral`) or `cloud-recipe`.
- Enforce `benchmark-style` >= 85; lock VF `font_weight=620`, `strip_trailing_punct=True`.
