"""Mistakes that we planted in the three compiler passes. bridge/check.py mustn't accept them, unless they do no harm in the programs that it tries.

    python tests/test_passes.py AGENTIC_ATTENTION [--lean "command that runs Lean"] [--only NAME ...]

Needs what bridge/check.py needs: Linux, tinygrad 0.15.0 and NumPy. About half an hour.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
TEST = "x.isfinite().logical_not().any(-1).contiguous().any().contiguous()"
JOINED = "reduce(UOp.bitwise_or, odd).contiguous()"
EDGES = 'low, high = edge(a, block, "vmin"), edge(b, block, "vmax")'
POSSIBLE = "return a & b if (u.op is Ops.AND) == want else a | b"
NOT_LESS = "a, b = u.src if want else (u.src[1], u.src[0] + 1)"
NEEDED = "needed = u.src[0]._broadcast_to(u.shape)"
NEW = "new = {r: r.replace(arg=(r.axis_type, *place.axis_id)) for r, place in zip(order, loops)}"
ALLOWED = "return allowed if inner is None else allowed & inner"
SPOT = 'skip["team"]: group % groups, skip["step"]: pair}'
ODD_AT = "odd_at=before * blocks + step)"
# The pass to check: {a name: (the file, what stands there, what we write instead)}
MISTAKES = {
    "shared_heads": {
        "length": ("shared_heads", "r.src[0].const_like(size),)", "r.src[0].const_like(size - 1),)"),
        "place": ("shared_heads", "outer * size + inner", "outer * (size + 1) + inner"),
        "swaps_lengths": ("shared_heads", NEW, "new = dict(zip(order, loops))"),
        "one_number_for_all": ("shared_heads", NEW, "new = {r: r.replace(arg=(r.axis_type, *loops[0].axis_id)) for r in order}"),
        "more_than_it_says": ("shared_heads", "ast = ast.substitute(new, extra_pm=pm_flatten_range)",
                              "ast = ast.substitute(new, extra_pm=pm_flatten_range)\n    ast = ast.substitute({u: u.src[0] for u in ast.toposort() if u.op is Ops.EXP2})"),
    },
    "skip_masked": {
        "always_skips": ("skip_masked", "needed = needed.simplify()", "needed = (needed & (loop.const_like(1) < 1)).simplify()"),
        "only_and": ("one_kernel", POSSIBLE, "return a & b"),
        "edges_swapped": ("one_kernel", EDGES, 'low, high = edge(a, block, "vmax"), edge(b, block, "vmin")'),
        "inner_loop_forgotten": ("skip_masked", "True, block | {inner})", "True, block)"),
        "lanes_forgotten": ("skip_masked", "r.axis_type in (AxisType.UPCAST, AxisType.WARP)}", "r.axis_type in (AxisType.WARP,)}"),
        "crashes": ("skip_masked", NEEDED, 'raise ValueError("planted")'),
        "mask_flipped": ("skip_masked", NEEDED, "needed = u.src[0].logical_not()._broadcast_to(u.shape)"),
        "mask_turned": ("skip_masked", NEEDED, "needed = (u.src[0].transpose(-1, -2) if u.src[0].shape[-1:] == u.src[0].shape[-2:-1] else u.src[0])._broadcast_to(u.shape)"),
        "no_test": ("skip_masked", "mask(x, is_inf, (*others, seen))", "mask(x, is_inf, others)"),
        "note_lost": ("skip_masked", "walk=True)})", "walk=True) if inside is not x else x})"),
        "off_by_one": ("one_kernel", NOT_LESS, "a, b = u.src if want else (u.src[1], u.src[0])"),
        "tests_only_nan": ("skip_masked", "x.isfinite().logical_not().any(-1)", "x.isnan().any(-1)"),
        "tests_if_all_are_bad": ("skip_masked", TEST, "x.isfinite().logical_not().all(-1).contiguous().all().contiguous()"),
        "tests_if_any_is_fine": ("skip_masked", TEST, "x.isfinite().any(-1).contiguous().any().contiguous()"),
        "test_and_false": ("skip_masked", JOINED, "(reduce(UOp.bitwise_or, odd) & odd[0].const_like(False)).contiguous()"),
        "all_tests_have_to_fail": ("skip_masked", JOINED, "reduce(UOp.bitwise_and, odd).contiguous()"),
        "pairs_wrong": ("skip_masked", "substitute({found[0]: x}).substitute({loop: pair * 2 + inner})", "substitute({found[0]: x}).substitute({loop: pair + inner * (loop.vmax // 2 + 1)})"),
        "wrong_side_of_a_choice": ("one_kernel", "(c & a) | (c.logical_not() & b)", "(c & a) | (c & b)"),
    },
    "one_kernel": {
        "and_or_mixed_up": ("one_kernel", POSSIBLE, POSSIBLE.replace("==", "!=")),
        "other_edge": ("one_kernel", EDGES, EDGES.replace("vmax", "vmin")),
        "wrong_edge": ("one_kernel", EDGES, EDGES.replace("vmin", "vmax")),
        "wrong_group": ("one_kernel", SPOT, SPOT.replace("% groups", "% groups // 2")),
        "pair_as_step": ("one_kernel", SPOT, SPOT.replace("pair}", "pair // 2}")),
        "mask_flipped": ("one_kernel", ALLOWED, "return allowed.logical_not() if inner is None else allowed & inner"),
        "one_mask_of_two": ("one_kernel", ALLOWED, "return allowed if inner is None else inner"),
        "no_test": ("one_kernel", 'skip["needed"].substitute(spot) | odd', 'skip["needed"].substitute(spot)'),
        "test_and": ("one_kernel", 'skip["needed"].substitute(spot) | odd', 'skip["needed"].substitute(spot) & odd'),
        "off_by_one": ("one_kernel", NOT_LESS, "a, b = u.src if want else (u.src[1], u.src[0])"),
        "one_step_stays": ("one_kernel", "needed.where(UOp.const(2), UOp.const(0))", "needed.where(UOp.const(2), UOp.const(1))"),
        "tests_only_nan": ("one_kernel", ".cast(dtypes.float).isfinite().logical_not()", ".cast(dtypes.float).isnan()"),
        "row_forgotten": ("one_kernel", "possible(allowed.substitute(spot), True, {row, column})", "possible(allowed.substitute(spot).substitute({row: row.const_like(0)}), True, {column})"),
        "other_order_of_steps": ("one_kernel", "start, turns = pair * 2 + inner,", "start, turns = pair * 2 + (1 - inner),"),
        "table_if_all_are_bad": ("one_kernel", "odd.cast(dtypes.int).max(-1)", "odd.cast(dtypes.int).min(-1)"),
        "table_of_next_block": ("one_kernel", ODD_AT, "odd_at=before * blocks + (step + 1) % blocks)"),
        "table_of_first_head": ("one_kernel", ODD_AT, "odd_at=step + before * 0)"),
    },
}
HARMLESS = {  # accepted, and why that's fine
    ("skip_masked", "wrong_side_of_a_choice"): "in a line that none of these programs use",
    ("one_kernel", "off_by_one"): "blocks start at multiples of 64, so it skips the same ones",
    ("one_kernel", "one_mask_of_two"): "in a line that none of these programs use",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--lean", default="lake env lean")
    parser.add_argument("--only", nargs="*", default=[])
    options = parser.parse_args()
    wrong, tried, accepted = [], 0, 0
    for name, mistakes in MISTAKES.items():
        for what, (file, old, new) in {"nothing changed": (name, "", ""), **mistakes}.items():
            if options.only and what not in options.only and name not in options.only:
                continue
            with tempfile.TemporaryDirectory() as place:
                place = Path(place) / f"{name}-{what.replace(' ', '-')}"
                shutil.copytree(Path(options.folder) / "passes", place / "passes", ignore=shutil.ignore_patterns("__pycache__"))
                for extra in ("compiler.py", "programs.py"):
                    shutil.copy(Path(options.folder) / extra, place / extra)
                path = place / f"passes/{file}.py"
                text = path.read_text(encoding="utf-8")
                assert not old or text.count(old) == 1, f"{name}, {what}: this line isn't in {file}.py once, so the pass has changed"
                path.write_text(text.replace(old, new) if old else text, encoding="utf-8")
                words = [sys.executable, str(HOME / "bridge/check.py"), str(place), "--only", name, "--lean", options.lean, "--programs", "0"]
                done = subprocess.run(words, cwd=HOME, capture_output=True, text=True)
            fine = done.returncode == 0
            said = [x for x in done.stdout.splitlines() if x][-1:] or done.stderr.splitlines()[-1:]
            expected = not old or (name, what) in HARMLESS
            tried, accepted = tried + bool(old), accepted + (fine and bool(old))
            print(f"{'ok   ' if fine == expected else 'WRONG'} {name}, {what}: {' '.join(said)}", f"({HARMLESS[name, what]})" if fine and old and expected else "", flush=True)
            if fine != expected:
                wrong.append((name, what, done.stdout[-600:] + done.stderr[-300:]))
    print(f"{tried - accepted} of {tried} planted mistakes weren't accepted.")
    assert not wrong, "\n".join(map(str, wrong))


if __name__ == "__main__":
    main()
