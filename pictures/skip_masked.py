"""Draws the picture at the top of the README, in light and dark:  python pictures/skip_masked.py"""

from pathlib import Path

import look

SAYS = ("Attention adds up weight times value. A hidden value has weight 0. Usually the sum is 5 with or without it. "
        "If it is infinite, the full sum is NaN and the short one is 5.")  # fmt: skip


def side(c, x, heading, hidden, product, total, verdict):
    """One half: the three products, and what comes out with and without the hidden one."""
    wrong = product == "NaN"
    red = ("#ff7b72" if c is look.DARK else "#c62828") if wrong else c.ink
    end = x + 256
    rows = [("0.75", "4", "3"), ("0.25", "8", "2"), ("0", hidden, product)]
    parts = [look.text(c, x, 66, heading, bold=True)]
    for i, (weight, value, result) in enumerate(rows):
        y, last = 96 + 27 * i, i == 2
        parts += [look.text(c, x + 42, y, weight, anchor="end"), look.text(c, x + 62, y, "×", color=c.soft, anchor="middle"),
                  look.text(c, x + 82, y, value, color=red if last else c.ink, bold=last and wrong),
                  look.text(c, end, y, result, anchor="end", color=red if last else c.ink, bold=last and wrong)]  # fmt: skip
        if last:
            parts.append(look.text(c, x + 112, y, "hidden", look.SMALL, c.soft))
    parts.append(look.line(c, x, 166, end, 166))
    parts += [look.text(c, x, 192, "Add up all three"), look.text(c, end, 192, total, anchor="end", color=red, bold=True)]
    parts += [look.text(c, x, 219, "Skip the hidden one"), look.text(c, end, 219, "5", anchor="end", bold=True)]
    return [*parts, look.text(c, x, 250, verdict, color=red, bold=True)]


def draw(c):
    return [
        look.title(c, "Skipping a hidden value is fine, until it's infinite"),
        *side(c, look.SIDE, "Usually", "6", "0", "5", "Same answer"),
        look.line(c, 300, 52, 300, 254),
        *side(c, 328, "With an infinite value", "∞", "NaN", "NaN", "Different answer"),
    ]


if __name__ == "__main__":
    print(look.save(Path(__file__).parent / "skip-masked", 268, draw, SAYS))
