"""Scene file run by Manim, not imported by the package. manim_fx copies it next to spec.json and calls `manim render`.

Every animation length is a whole number of frames, so the clip has exactly spec["frames"] frames.
"""
import json
import re
from pathlib import Path

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Create,
    Dot,
    FadeIn,
    GrowArrow,
    GrowFromEdge,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    RoundedRectangle,
    Scene,
    Text,
    Transform,
    TransformMatchingTex,
    VGroup,
    VMobject,
    Write,
    config,
    linear,
)

_CODE_KEYWORDS = frozenset({
    "def", "class", "return", "if", "elif", "else", "for", "while", "with", "as", "import", "from", "try", "except",
    "raise", "yield", "async", "await", "pass", "break", "continue", "and", "or", "not", "in", "is", "lambda",
    "True", "False", "None", "const", "let", "var", "function", "export", "type", "interface", "fn", "pub", "match",
    "SELECT", "FROM", "WHERE", "JOIN", "GROUP", "ORDER", "LIMIT",
})
_STR_RX = re.compile(r"(['\"])(?:\\.|(?!\1).)*\1")
_NUM_RX = re.compile(r"\b\d+(?:\.\d+)?\b")
_IDENT_RX = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

SPEC = json.loads(Path(__file__).with_name("spec.json").read_text(encoding="utf-8"))
config.frame_height = 14.0 if SPEC["height"] > SPEC["width"] else 8.0
config.frame_width = config.frame_height * SPEC["width"] / SPEC["height"]
config.background_color = SPEC["background"]
INK, ACCENT = SPEC["ink"], SPEC["accent"]


class DataScene(Scene):
    def construct(self):
        self.safe = config.frame_width * 0.78, config.frame_height * 0.62  # inside the 9:16 interface margins
        left = SPEC["frames"]
        intro, outro = max(1, left // 6), max(1, left // 4)
        title = self.fit(self.text(SPEC["title"], 0.6), self.safe[0]).move_to(UP * config.frame_height * 0.33)
        self.step(intro, FadeIn(title, shift=DOWN * 0.3))
        body = getattr(self, SPEC["kind"])(left - intro - outro)
        everything = VGroup(title, *body)
        self.step(outro, everything.animate(rate_func=linear).scale(1.04))  # keeps the last part moving

    def text(self, value, size):
        kw = {"font": SPEC["font"]} if SPEC["font"] else {}
        t = Text(value, color=INK, **kw)
        return t.scale(size / 0.6)

    @staticmethod
    def fit(m, width, height=None):
        k = min(1, width / m.width, height / m.height if height else 1)
        return m.scale(k)

    def step(self, frames, *animations):
        # Manim emits one frame per 1/fps from 0 up to run_time, exclusive. Half a frame less gives exactly `frames`.
        self.play(*animations, run_time=(frames - 0.5) / SPEC["fps"])

    def split(self, frames, parts):
        return [frames * (i + 1) // parts - frames * i // parts for i in range(parts)]

    def bars(self, frames):
        w, h = self.safe
        values, top = SPEC["values"], max(SPEC["values"])
        slot = w / len(values)
        base = -h / 2
        bars, marks = VGroup(), VGroup()
        for i, (v, label) in enumerate(zip(values, SPEC["labels"])):
            x = -w / 2 + slot * (i + 0.5)
            bar = Rectangle(width=slot * 0.62, height=max(0.02, h * 0.78 * v / top), stroke_width=0, fill_color=ACCENT, fill_opacity=1)
            bar.move_to([x, base, 0], aligned_edge=DOWN)
            bars.add(bar)
            marks.add(self.fit(self.text(f"{v:g}{SPEC['unit']}", 0.45), slot * 0.9).next_to(bar, UP, buff=0.15),
                      self.fit(self.text(label, 0.4), slot * 0.9).next_to([x, base, 0], DOWN, buff=0.2))
        grow, rest = self.split(frames, 2)
        self.step(grow, LaggedStart(*(GrowFromEdge(b, DOWN) for b in bars), lag_ratio=0.2))
        self.step(rest, LaggedStart(*(FadeIn(m, shift=UP * 0.1) for m in marks), lag_ratio=0.1))
        return bars, marks

    def line(self, frames):
        w, h = self.safe
        values = SPEC["values"]
        lo, hi = min(0, *values), max(0, *values)
        points = [[-w / 2 + w * i / (len(values) - 1), -h / 2 + h * 0.8 * (v - lo) / (hi - lo), 0] for i, v in enumerate(values)]
        zero = -h / 2 + h * 0.8 * (0 - lo) / (hi - lo)
        axis = Line([-w / 2, zero, 0], [w / 2, zero, 0], color=INK, stroke_opacity=0.4)
        curve = VMobject(color=ACCENT, stroke_width=8).set_points_as_corners(points)
        slot = w / len(values)
        dots = VGroup(*(Dot(p, color=ACCENT, radius=0.1) for p in points))
        marks = VGroup(*(self.fit(self.text(f"{v:g}{SPEC['unit']}", 0.4), slot * 0.9).next_to(p, UP, buff=0.2) for v, p in zip(values, points)),
                       *(self.fit(self.text(x, 0.36), slot * 0.9).move_to([p[0], -h / 2 - 0.5, 0]) for x, p in zip(SPEC["labels"], points)))
        draw, rest = self.split(frames, 2)
        self.step(draw, Create(axis), Create(curve, rate_func=linear))
        self.step(rest, LaggedStart(*(FadeIn(m) for m in (*dots, *marks)), lag_ratio=0.05))
        return axis, curve, dots, marks

    def steps(self, frames):
        w, h = self.safe
        rows = VGroup()
        for i, label in enumerate(SPEC["labels"], 1):
            number = self.text(str(i), 0.6).set_color(ACCENT)
            rows.add(VGroup(number, self.fit(self.text(label, 0.5), w - number.width - 0.4)).arrange(RIGHT, buff=0.4))
        self.fit(rows.arrange(DOWN, buff=0.6, aligned_edge=LEFT), w, h).move_to([0, -config.frame_height * 0.04, 0])
        for part, row in zip(self.split(frames, len(rows)), rows):
            self.step(part, FadeIn(row, shift=RIGHT * 0.3))
        return rows

    def formula(self, frames):
        """LaTeX steps, each morphing into the next. Needs a LaTeX installation."""
        lines = [self.fit(MathTex(x, color=INK).scale(1.6), self.safe[0]) for x in SPEC["labels"]]
        parts = self.split(frames, len(lines))
        self.step(parts[0], Write(lines[0]))
        for part, a, b in zip(parts[1:], lines, lines[1:]):
            self.step(part, TransformMatchingTex(a, b))
        return [lines[-1]]

    def graph(self, frames):
        """Deterministic architecture / flow node diagram with layered DAG layout."""
        w, h = self.safe
        labels = SPEC["labels"]
        edges = [tuple(e) for e in SPEC.get("edges", [])] or [(i, i + 1) for i in range(len(labels) - 1)]
        n = len(labels)
        layers = [0] * n
        for _ in range(n):
            changed = False
            for u, v in edges:
                if layers[v] < layers[u] + 1 <= n - 1:
                    layers[v] = layers[u] + 1
                    changed = True
            if not changed:
                break
        by_layer: dict[int, list[int]] = {}
        for idx, lv in enumerate(layers):
            by_layer.setdefault(lv, []).append(idx)
        num_layers = max(1, len(by_layer))
        max_col = max(len(g) for g in by_layer.values())
        portrait = SPEC["height"] > SPEC["width"]
        box_w = min(w * 0.44, (w / max(1, max_col if portrait else num_layers)) * 0.78)
        box_h = min(h * 0.16, (h / max(1, num_layers if portrait else max_col)) * 0.62)
        nodes = [None] * n
        node_group = VGroup()
        for lv_pos, lv in enumerate(sorted(by_layer)):
            group = by_layer[lv]
            for pos, idx in enumerate(group):
                u_frac = (pos + 0.5) / len(group) - 0.5
                v_frac = (lv_pos + 0.5) / num_layers - 0.5
                cx, cy = (u_frac * w * 0.88, -v_frac * h * 0.82 - config.frame_height * 0.03) if portrait else (v_frac * w * 0.86, -u_frac * h * 0.78 - config.frame_height * 0.03)
                box = RoundedRectangle(corner_radius=0.18, width=box_w, height=box_h, stroke_color=ACCENT, stroke_width=3.0, fill_color=ACCENT, fill_opacity=0.14)
                box.move_to([cx, cy, 0])
                lbl = self.fit(self.text(labels[idx], 0.42), box_w * 0.86, box_h * 0.72).move_to(box)
                nodes[idx] = VGroup(box, lbl)
                node_group.add(nodes[idx])
        arrows = VGroup()
        for u, v in edges:
            a, b = nodes[u][0], nodes[v][0]
            start, end = a.get_center(), b.get_center()
            if portrait and abs(start[1] - end[1]) > 0.1:
                p0, p1 = (a.get_bottom(), b.get_top()) if start[1] > end[1] else (a.get_top(), b.get_bottom())
            elif not portrait and abs(start[0] - end[0]) > 0.1:
                p0, p1 = (a.get_right(), b.get_left()) if start[0] < end[0] else (a.get_left(), b.get_right())
            else:
                p0, p1 = start, end
            arrows.add(Arrow(p0, p1, buff=0.12, color=ACCENT, stroke_width=3.5, max_tip_length_to_length_ratio=0.18))
        p_nodes, p_edges = self.split(frames, 2)
        self.step(p_nodes, LaggedStart(*(FadeIn(nd, shift=UP * 0.15) for nd in node_group), lag_ratio=0.12))
        self.step(p_edges, LaggedStart(*(GrowArrow(ar) for ar in arrows), lag_ratio=0.12))
        return node_group, arrows

    def _code_line(self, line_no, raw, max_w):
        """Pure-CPU syntax-highlighted code line without external highlighter dependencies."""
        t2c: dict[str, str] = {}
        comment_idx = raw.find("#") if "//" not in raw else min((i for i in (raw.find("#"), raw.find("//")) if i >= 0), default=-1)
        code_part = raw[:comment_idx] if comment_idx >= 0 else raw
        if comment_idx >= 0 and raw[comment_idx:].strip():
            t2c[raw[comment_idx:]] = "#8A94A6"
        for m in _STR_RX.finditer(code_part):
            t2c[m.group(0)] = "#F6C177"
        for m in _NUM_RX.finditer(code_part):
            t2c[m.group(0)] = "#80CBC4"
        for m in _IDENT_RX.finditer(code_part):
            if m.group(0) in _CODE_KEYWORDS:
                t2c[m.group(0)] = ACCENT
        kw = {"font": SPEC["font"]} if SPEC["font"] else {}
        num = Text(f"{line_no:>2d} ", color="#8A94A6", **kw).scale(0.48)
        code = Text(raw if raw.strip() else " ", color=INK, t2c=t2c, **kw).scale(0.48)
        row = VGroup(num, code).arrange(RIGHT, buff=0.16, aligned_edge=DOWN)
        return self.fit(row, max_w)

    def code_walkthrough(self, frames):
        """Deterministic syntax-highlighted code panel with step-by-step spotlight bar."""
        w, h = self.safe
        lines_raw = SPEC["labels"]
        highlights = SPEC.get("highlights") or [i for i, ln in enumerate(lines_raw) if ln.strip()]
        notes = SPEC.get("notes") or []
        panel_h = h * 0.78
        panel = RoundedRectangle(corner_radius=0.22, width=w, height=panel_h, stroke_color=ACCENT, stroke_width=2.5, fill_color="#161C24", fill_opacity=0.92)
        panel.move_to([0, -config.frame_height * 0.01, 0])
        rows = VGroup(*(self._code_line(i + 1, ln, w * 0.90) for i, ln in enumerate(lines_raw)))
        self.fit(rows.arrange(DOWN, buff=0.24, aligned_edge=LEFT), w * 0.90, panel_h * 0.82)
        rows.move_to(panel.get_center()).align_to(panel.get_left() + RIGHT * (w * 0.05), LEFT)
        badge = VGroup()
        if SPEC.get("language"):
            b_txt = self.fit(self.text(SPEC["language"].upper(), 0.28).set_color(ACCENT), w * 0.26)
            b_txt.next_to(panel.get_corner(UP + RIGHT), DOWN + LEFT, buff=0.2)
            badge.add(b_txt)
        parts = self.split(frames, len(highlights) + 1)
        for r in rows:
            r.set_opacity(0.42)
        self.step(parts[0], FadeIn(panel), FadeIn(rows), *(FadeIn(b) for b in badge))
        bar = Rectangle(width=w * 0.96, height=max(0.28, rows[0].height * 1.45), stroke_width=0, fill_color=ACCENT, fill_opacity=0.20)
        bar.move_to([panel.get_center()[0], rows[highlights[0]].get_center()[1], 0])
        callout = self.fit(self.text(notes[0] if notes else f"Line {highlights[0] + 1}", 0.40).set_color(ACCENT), w * 0.95)
        callout.next_to(panel, DOWN, buff=0.28)
        for step_i, (part, line_idx) in enumerate(zip(parts[1:], highlights)):
            target_y = rows[line_idx].get_center()[1]
            anims = [r.animate.set_opacity(1.0 if i == line_idx else 0.35) for i, r in enumerate(rows)]
            note_txt = notes[step_i] if step_i < len(notes) else f"Line {line_idx + 1}"
            if step_i == 0:
                self.step(part, FadeIn(bar), FadeIn(callout), *anims)
            else:
                next_callout = self.fit(self.text(note_txt, 0.40).set_color(ACCENT), w * 0.95).next_to(panel, DOWN, buff=0.28)
                self.step(part, bar.animate.move_to([panel.get_center()[0], target_y, 0]), Transform(callout, next_callout), *anims)
        return panel, bar, rows, badge, callout
