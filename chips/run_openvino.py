"""Run the test programs of tools/chip.py on a chip that OpenVINO knows:  python chips/run_openvino.py FOLDER NPU

Settings of OpenVINO can follow, for example INFERENCE_PRECISION_HINT=f32. Without it, some chips calculate 32-bit programs in 16 bits.
"""

import json
import sys
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13

folder, device = Path(sys.argv[1]), sys.argv[2]
settings = dict(x.split("=", 1) for x in sys.argv[3:])
core, inputs, answers = ov.Core(), np.load(folder / "inputs.npz"), {}
for test in json.loads((folder / "tests.json").read_text()):
    given = [inputs[f"{test['name']}.{i}"] for i in range(len(test["inputs"]))]
    made = [opset13.parameter(x.shape, x.dtype) for x in given]
    model_inputs = list(made)
    for step, *reads in test["steps"]:
        parts = [made[i] for i in reads]
        if step == "matmul":
            made.append(opset13.matmul(*parts, False, False))
        elif step in ("sum", "total"):
            made.append(opset13.reduce_sum(parts[0], np.array([-1]), step == "total"))
        else:
            made.append(getattr(opset13, step)(*parts))
    try:
        ready = core.compile_model(ov.Model([opset13.result(made[-1])], model_inputs), device, settings)
        answers[test["name"]] = ready([ov.Tensor(x.copy()) for x in given])[0].copy()
    except RuntimeError as problem:
        print(f"{test['name']} didn't run: {str(problem)[:200]}", file=sys.stderr)
np.savez(folder / "answers.npz", **answers)
about = {"chip": core.get_property(device, "FULL_DEVICE_NAME"), "through": f"OpenVINO {ov.__version__}, {device}"}
about["settings"] = " ".join(sys.argv[3:]) or "default"
(folder / "about.json").write_text(json.dumps(about))
