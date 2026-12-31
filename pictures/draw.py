"""Draws skip-masked.svg: the same shortcut, once harmless and once wrong. Numbers are worked out, not typed in."""

import math
from pathlib import Path

INK, SOFT, RED, GREEN, LINE = "#191919", "#5f6368", "#c62828", "#1a7f37", "#d0d7de"
WEIGHTS = [0.75, 0.25, 0.0]  # the last key is hidden
out = []


def text(x, y, said, color=INK, size=16, weight=400, anchor="start"):
    out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{said}</text>')


def number(x):
    return "NaN" if math.isnan(x) else "∞" if math.isinf(x) else f"{x:g}"


def card(top, title, values):
    out.append(f'<rect x="12" y="{top}" width="496" height="226" rx="10" fill="#ffffff" stroke="{LINE}" stroke-width="1.5"/>')
    text(30, top + 30, title, weight=600, size=17)
    for x, said in ((225, "weight"), (325, "value"), (470, "weight × value")):
        text(x, top + 58, said, SOFT, 14, anchor="end")
    parts = [w * v for w, v in zip(WEIGHTS, values)]
    for i, (w, v, p) in enumerate(zip(WEIGHTS, values, parts)):
        y = top + 84 + 27 * i
        if i == 2:
            out.append(f'<rect x="22" y="{y - 19}" width="476" height="27" rx="5" fill="#eef1f4"/>')
        bad = RED if math.isnan(p) else INK
        text(30, y, "hidden key" if i == 2 else f"key {i + 1}", SOFT if i == 2 else INK)
        for x, n, color in ((225, w, INK), (325, v, bad), (470, p, bad)):
            text(x, y, number(n), color, anchor="end", weight=600 if color == RED else 400)
    full, short = sum(parts), sum(parts[:2])
    same = full == short
    text(30, top + 178, "Add up all keys")
    text(30, top + 204, "Skip the hidden key")
    text(290, top + 178, number(full), INK if same else RED, anchor="end", weight=600)
    text(290, top + 204, number(short), anchor="end", weight=600)
    text(470, top + 191, "same answer" if same else "different answer", GREEN if same else RED, 17, 600, "end")


card(12, "Usually, skipping is fine", [4, 8, 6])
card(252, "But one infinite value breaks it", [4, 8, math.inf])
body = "\n".join(out)
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="520" height="490" viewBox="0 0 520 490" font-family="system-ui, sans-serif">
<rect width="520" height="490" rx="12" fill="#f6f8fa"/>
{body}
</svg>
'''
(Path(__file__).parent / "skip-masked.svg").write_text(svg, encoding="utf-8", newline="\n")
