"""Draws two pictures of the README, in light and dark:  python pictures/results.py"""

from pathlib import Path

import look

HERE = Path(__file__).parent
LIMITS = [  # in percent: what it is, for which inputs, proved limit, worst error found. From tools/rounding.py on tests/rounding
    ("Attention", "1,024 keys", 5.3, 0.11),
    ("Softmax attention", "128 keys", 1.9, 0.11),
    ("The same, if the chip", "turns tiny numbers into 0", 3.5, 1.4),
    ("Size of a row", "divided by its largest first", 0.26, 0.11),
]
LEFT, ROW, TOP = 226, 62, 82


def limits(c):
    def length(percent):
        return percent / 5.3 * (look.WIDTH - LEFT - 70)

    parts = [look.title(c, "How far off 16-bit numbers can make a kernel")]
    for x, color, words in ((look.SIDE, c.ours, "Proved: never more than this"), (250, c.other, "Worst we found")):
        parts += [look.box(c, x, 48, 12, 12, color, 2), look.text(c, x + 19, 59, words, look.SMALL, c.soft)]
    for i, (name, inputs, proved, found) in enumerate(LIMITS):
        y = TOP + ROW * i
        parts += [look.text(c, look.SIDE, y + 17, name), look.text(c, look.SIDE, y + 36, inputs, look.SMALL, c.soft)]
        for down, percent, color in ((2, proved, c.ours), (23, found, c.other)):
            parts.append(look.bar(c, LEFT, y + down, length(percent), 18, color))
            parts.append(look.text(c, LEFT + length(percent) + 8, y + down + 14, f"{percent}%", look.SMALL, bold=color == c.ours))
    return parts


def weights(c):
    parts = [look.title(c, "Each weight is too small to matter. Together they aren't")]
    for x, heading, many, verdict, fine in ((look.SIDE, "One small weight", 1, "0.02% off: fine", True), (328, "63 small weights", 63, "1.2% off: too much", False)):
        share = many / 5000 / (1 + many / 5000)  # the large weight is 1, before dividing by the sum
        right, color = 1000 + share * 1000, c.ink if fine else ("#ff7b72" if c is look.DARK else "#c62828")
        assert fine == ((right - 1000) / right <= 0.01) and f"{(right - 1000) / right * 100:.2g}%" in verdict
        end = x + 256
        parts.append(look.text(c, x, 66, heading, bold=True))
        for k in range(many):
            parts.append(look.box(c, x + 12 * (k % 21), 82 + 12 * (k // 21), 9, 9, c.ours, 2))
        parts += [look.text(c, x, 146, "Right answer"), look.text(c, end, 146, f"{right:,.1f}", anchor="end"),
                  look.text(c, x, 173, "Without them" if many > 1 else "Without it"), look.text(c, end, 173, "1,000", anchor="end", color=color, bold=not fine),
                  look.text(c, x, 206, verdict, color=color, bold=True)]  # fmt: skip
    return [*parts, look.line(c, 300, 52, 300, 210)]


if __name__ == "__main__":
    said = "; ".join(f"{a} {b}: {p}% proved, {f}% found" for a, b, p, f in LIMITS)
    print(look.save(HERE / "limits", TOP + ROW * len(LIMITS) + 2, limits, f"Proved limits on the error in 16-bit numbers, and the worst error found. {said}"))
    print(look.save(HERE / "small-weights", 224, weights, "Leaving out one weight of 1/5000 moves the answer from 1,000.2 to 1,000, which is fine. "
                    "Leaving out 63 of them moves it from 1,012.4 to 1,000, which is 1.2% off"))  # fmt: skip
