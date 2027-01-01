"""Run the test programs of tools/chip.py on a chip that tinygrad knows:  python chips/run_tinygrad.py FOLDER CUDA"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor

folder, device = Path(sys.argv[1]), sys.argv[2]
inputs, answers = np.load(folder / "inputs.npz"), {}
STEPS = {
    "multiply": lambda a, b: a * b,
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "divide": lambda a, b: a / b,
    "exp": lambda a: a.exp(),
    "sqrt": lambda a: a.sqrt(),
    "matmul": lambda a, b: a @ b,
    "sum": lambda a: a.sum(-1),
    "total": lambda a: a.sum(-1, keepdim=True),
}
for test in json.loads((folder / "tests.json").read_text()):
    given = [inputs[f"{test['name']}.{i}"] for i in range(len(test["inputs"]))]
    made = [Tensor(x, device=device).realize() for x in given]
    for step, *reads in test["steps"]:
        made.append(STEPS[step](*(made[i] for i in reads)))
    answers[test["name"]] = made[-1].numpy()
np.savez(folder / "answers.npz", **answers)
chip = sys.argv[3] if len(sys.argv) > 3 else str(Device[device].renderer.target)
(folder / "about.json").write_text(json.dumps({"chip": chip, "through": f"tinygrad {version('tinygrad')}, {device}"}))
