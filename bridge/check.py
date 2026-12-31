"""Did a compiler pass follow the rules that are proved for it? So far only for `shared_heads`.

    python bridge/check.py AGENTIC_ATTENTION [--lean "command that runs Lean"]

It can also be a round's own folder with `passes/` in it, and `programs.py` and `compiler.py` if possible.
The answer is the last line, and the exit code:

    0  FOLLOWS THE RULES    on every program tried, so the proofs cover those results
    1  NOT COVERED          the pass didn't follow the rules. It may still be right
    2  CAN'T TELL           the pass split nothing, or did something this check doesn't know

It covers what the pass itself does: splitting loops and swapping their numbers. It trusts tinygrad's own
simplifying in between, and says nothing about what tinygrad does afterwards. Needs Linux, tinygrad
0.15.0 and NumPy, and a built copy of this repo (`lake build Model`).
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
ANSWERS = {0: "FOLLOWS THE RULES", 1: "NOT COVERED BY THE PROOFS, may still be right", 2: "CAN'T TELL"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--lean", default="lake env lean", help="how to start Lean (default: %(default)s)")
    options, more = parser.parse_known_args()
    out = Path("work") / "graphs.jsonl"  # a path inside this repo, so that Lean may also run on Windows
    (HOME / "work").mkdir(exist_ok=True)
    (HOME / out).unlink(missing_ok=True)
    words = [sys.executable, "bridge/graphs.py", str(Path(options.folder).resolve()), out.as_posix(), *more]
    done = subprocess.run(words, cwd=HOME, capture_output=True, text=True)
    print(done.stdout, end="")
    code = 2
    if done.returncode:
        print("The pass or its programs crashed:", *done.stderr.strip().splitlines()[-1:])
    else:
        words = [*shlex.split(options.lean), "--run", "bridge/Compare.lean", out.as_posix()]
        lean = subprocess.run(words, cwd=HOME, capture_output=True, text=True)
        said = lean.stdout.strip().splitlines()
        if said and said[-1].endswith("didn't"):  # otherwise Lean itself failed
            code = lean.returncode
            print(*(x[:300] for x in said[:3] + said[3:][-1:]), sep="\n")
        else:
            print("Lean didn't run:", (lean.stdout + lean.stderr)[-500:])
    print(ANSWERS.get(code, ANSWERS[2]))
    return code


if __name__ == "__main__":
    sys.exit(main())
