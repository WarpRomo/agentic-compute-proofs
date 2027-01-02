"""Writes rounds.csv: every round of a proving agent that we ran, from the notes that loop/loop.py keeps.

    python evidence/rounds.py

Claims that we keep back, so that other agents don't see them, are called "kept back". Then it prints the numbers in docs/CLAIMS.md."""

import csv
import json
import statistics
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "loop"))
import loop  # noqa: E402

TOKENS = {"read, new": "new tokens read", "read again": "tokens read again", "written": "tokens written"}


def main():
    rows = []
    for run in sorted(p.parent for p in loop.WORK.glob("*/run.json")):
        claim = loop.read(run / "run.json")["claim"]
        asked = claim == loop.ASKED
        text = (loop.claim_of(run, claim) / "Claim.lean")
        text = text.read_text(encoding="utf-8") if text.exists() else None
        public = {p.parent.name for p in (HOME / "claims").glob("*/Claim.lean") if asked and p.read_text(encoding="utf-8") == text or p.parent.name == claim}
        for folder in loop.rounds(run):
            if not loop.kept(folder).exists():
                continue
            state = loop.read(loop.kept(folder))
            same = bool(public) and (folder / "Claim.lean").read_text(encoding="utf-8") == (HOME / f"claims/{min(public)}/Claim.lean").read_text(encoding="utf-8")
            name = min(public) + ("" if same else " (an earlier wording)") if public else "kept back"
            tokens = state.get("tokens") or {}
            rows.append({"claim": name, "answer": state["verdict"], "tries": len(state["tries"]), "looks": state["looks"], "minutes": state.get("minutes"),
                         **{new: tokens.get(old) for old, new in TOKENS.items()}, "different calls outside its folder": len(set(state.get("outside", [])))})  # fmt: skip
    rows.sort(key=lambda x: (x["claim"] == "kept back", x["claim"], x["minutes"] or 0))
    with open(HOME / "evidence/rounds.csv", "w", encoding="utf-8", newline="\n") as file:
        out = csv.DictWriter(file, rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    settled = [x for x in rows if x["answer"] != "not settled"]
    print(f"{len(rows)} rounds, {sum(x['tries'] == 1 for x in settled)} settled on the first try, {sum(x['tries'] > 1 for x in settled)} later, {len(rows) - len(settled)} not settled")
    for name in TOKENS.values():
        some = [x[name] for x in rows if x[name] is not None]
        print(f"{name}: {min(some):,} to {max(some):,}, median {statistics.median(some):,.0f}")


if __name__ == "__main__":
    main()
