"""Run the test programs of tools/chip.py with PyTorch:  python chips/run_torch.py FOLDER cuda [compile]

The device is cuda, xpu (an Intel GPU) or cpu. With "compile", each program goes through torch.compile as one piece.
Without it, PyTorch runs one step after the other."""

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

if sys.argv[2] == "xpu":  # with two GPUs, torch.compile needs to hear which one
    os.environ.setdefault("TRITON_DEFAULT_BACKEND", "intel")
import torch  # noqa: E402

folder, device, compiled = Path(sys.argv[1]), sys.argv[2], "compile" in sys.argv[3:]
inputs, answers = np.load(folder / "inputs.npz"), {}
STEPS = {
    "multiply": torch.mul,
    "add": torch.add,
    "subtract": torch.sub,
    "divide": torch.div,
    "exp": torch.exp,
    "sqrt": torch.sqrt,
    "matmul": torch.matmul,
    "sum": lambda a: a.sum(-1),
    "total": lambda a: a.sum(-1, keepdim=True),
}


def program(steps):
    def run(*given):
        made = list(given)
        for step, *reads in steps:
            made.append(STEPS[step](*(made[i] for i in reads)))
        return made[-1]

    return run


for test in json.loads((folder / "tests.json").read_text()):
    given = [torch.from_numpy(inputs[f"{test['name']}.{i}"]).to(device) for i in range(len(test["inputs"]))]
    run = program(test["steps"])
    if compiled:
        torch.compiler.reset()  # every program is new, so nothing has to be kept
        run = torch.compile(run, fullgraph=True)
    with torch.no_grad():
        answers[test["name"]] = run(*given).cpu().numpy()
np.savez(folder / "answers.npz", **answers)
chip = platform.processor() if device == "cpu" else getattr(torch, device).get_device_name()
about = {"chip": chip, "through": f"PyTorch {torch.__version__}, {device}", "settings": "torch.compile" if compiled else "one step at a time"}
(folder / "about.json").write_text(json.dumps(about))
