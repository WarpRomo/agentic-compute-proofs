"""Did a compiler pass follow the rules that are proved for it? For the three passes below.

    python bridge/check.py AGENTIC_ATTENTION [--only PASS] [--lean "command that runs Lean"] [--log FILE]

It can also be a round's own folder with `passes/` in it, and `programs.py` and `compiler.py` (which
the last two need). Each pass gets an answer. The last line and the exit code are the worst of them:

    0  FOLLOWS THE RULES    on every program tried, so the proofs cover those results
    1  NOT COVERED          the pass didn't follow the rules. It may still be right
    2  CAN'T TELL           the pass changed nothing, or did something this check doesn't know
    3  NOT CHECKED          the pass, its programs or Lean crashed. The compiler itself goes on without a pass that crashes

It covers what the pass itself does:
    shared_heads    splitting loops and swapping their numbers
    skip_masked     which blocks are skipped, and if everything a hidden number is combined with is
                    tested for infinity and NaN first
    one_kernel      which blocks its kernel for NVIDIA GPUs skips, and if their values are tested first
It trusts tinygrad's own simplifying in between, and says nothing about what tinygrad does afterwards.
Needs Linux, tinygrad 0.15.0 and NumPy, and a built copy of this repo (`lake build Model`).
"""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
ANSWERS = {0: "FOLLOWS THE RULES", 1: "NOT COVERED BY THE PROOFS, may still be right", 2: "CAN'T TELL", 3: "NOT CHECKED, because something crashed"}
PASSES = {"shared_heads": ("graphs.py", "Compare.lean"), "skip_masked": ("masks.py", "CompareMasks.lean"),
          "one_kernel": ("walk.py", "CompareMasks.lean")}


class Both:
    """Prints to the screen and to a file."""

    def __init__(self, *to):
        self.to = to

    def write(self, text):
        return [x.write(text) for x in self.to][0]

    def flush(self):
        [x.flush() for x in self.to]


def version(folder):
    """The commit of a folder, and if something in it was changed since."""
    def git(*words):
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(folder), *words], capture_output=True, text=True).stdout.strip()
    return f"{git('rev-parse', '--short', 'HEAD') or 'no commit'}{' with changes' if git('status', '--short', '--untracked-files=no') else ''}"


def check(name, folder, lean, more):
    write, compare = PASSES[name]
    out = Path("work") / f"{Path(folder).name}-{name}.jsonl"  # a path inside this repo, so that Lean may also run on Windows
    (HOME / "work").mkdir(exist_ok=True)
    (HOME / out).unlink(missing_ok=True)
    words = [sys.executable, f"bridge/{write}", str(folder), out.as_posix(), *more]
    done = subprocess.run(words, cwd=HOME, capture_output=True, text=True)
    print(f"{name}\n{done.stdout}", end="")
    if done.returncode:
        print("The pass or its programs crashed:", *done.stderr.strip().splitlines()[-1:])
        return 3
    if crashed := [x for x in done.stderr.splitlines() if "crashed and was skipped" in x]:  # the compiler goes on without the pass
        print("The compiler left out a pass, because it or this check crashed:", crashed[0].split("Warning: ")[-1][:300])
        return 3
    words = [*shlex.split(lean), "--run", f"bridge/{compare}", out.as_posix()]
    ran = subprocess.run(words, cwd=HOME, capture_output=True, text=True)
    said = ran.stdout.strip().splitlines()
    if not said or not said[-1].endswith("didn't"):  # Lean itself failed
        print("Lean didn't run:", (ran.stdout + ran.stderr)[-500:])
        return 3
    print(*(x[:300] for x in said[:3] + said[3:][-1:]), sep="\n")
    return ran.returncode if ran.returncode in ANSWERS else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--only", choices=PASSES, help="check just this pass. More options then go to its script")
    parser.add_argument("--lean", default="lake env lean", help="how to start Lean (default: %(default)s)")
    parser.add_argument("--log", help="also add everything to this file, with the command and both commits")
    options, more = parser.parse_known_args()
    if more and not options.only:
        parser.error(f"{more[0]} needs --only")
    folder = Path(options.folder).resolve()
    if options.log:
        Path(options.log).parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = Both(sys.stdout, open(options.log, "a", encoding="utf-8", newline="\n"))
        rest = " ".join(["--only", options.only, *more]) if options.only else ""
        print(f"\n$ python bridge/check.py AGENTIC_ATTENTION {rest}".rstrip())
        print(f"This repo at {version(HOME)}, the passes at {version(folder)}, Python {sys.version.split()[0]}\n")
    names = [options.only] if options.only else [n for n in PASSES if (folder / f"passes/{n}.py").exists()]
    codes = [2] if not names else []
    for name in names:
        codes.append(check(name, folder, options.lean, more))
        if len(names) > 1:
            print(f"{name}: {ANSWERS[codes[-1]]}\n")
    code = 1 if 1 in codes else max(codes)
    print(ANSWERS[code])
    return code


if __name__ == "__main__":
    sys.exit(main())
