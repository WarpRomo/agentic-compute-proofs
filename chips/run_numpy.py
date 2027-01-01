"""Run the test programs of tools/chip.py with NumPy, which rounds after every step:  python chips/run_numpy.py FOLDER"""

import json
import platform
import sys
from pathlib import Path

import numpy as np

folder = Path(sys.argv[1])
inputs, answers = np.load(folder / "inputs.npz"), {}
for test in json.loads((folder / "tests.json").read_text()):
    made = [inputs[f"{test['name']}.{i}"] for i in range(len(test["inputs"]))]
    for step, *reads in test["steps"]:
        given = [made[i] for i in reads]
        with np.errstate(all="ignore"):
            made.append(given[0].sum(axis=-1, keepdims=step == "total") if step in ("sum", "total") else getattr(np, step)(*given))
    answers[test["name"]] = made[-1]
np.savez(folder / "answers.npz", **answers)
(folder / "about.json").write_text(json.dumps({"chip": platform.processor(), "through": f"NumPy {np.__version__}"}))
