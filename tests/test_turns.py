"""If others on this computer are timed, every job waits for its turn, and a short turn ends when it should."""

import os
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import check  # noqa: E402

ME = Path(sys.executable).as_posix()
OURS = shlex.join([ME, "-c", "import sys; print('ready', flush=True); sys.stdin.read()"])


def test_turns():
    os.environ |= {"PROOFS_WAIT": shlex.join([ME, "-c", "pass"]), "PROOFS_WAIT_LONG": OURS}
    try:
        with check.quiet():
            raise AssertionError("it didn't wait for its turn")
    except SystemExit as said:
        assert "busy" in str(said)
    os.environ["PROOFS_WAIT"], check.TURN = OURS, 2
    turns = []

    def work():
        turns.append(time.time())
        with check.quiet():  # inside a turn, nothing waits again
            return check.run(ME, "-c", "import time; time.sleep(4)", seconds=60)[0]

    assert check.in_turn(work) and len(turns) == 2  # too long for a short turn, so it gets a long one
    assert turns[1] - turns[0] < 4 and check.turn["ends"] is None
    with check.quiet():
        assert check.run(ME, "-c", "pass")[0]
        assert check.run(ME, "-c", "import time; time.sleep(4)", seconds=1) == (False, "stopped after 1 seconds")


if __name__ == "__main__":
    test_turns()
    print("Jobs wait for their turn, and a short turn ends when it should.")
