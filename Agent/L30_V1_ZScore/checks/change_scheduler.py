"""Single live handoff. The replaced scheduler has no children by the time it is retired."""

import signal
import os
import time
from pathlib import Path
from common import OUT, read, save
from devices import now
import controller as control  # noqa: F401

path = OUT / "checks/scheduling_transition.json"
state = read(path)
parent, child = [Path("/proc") / str(state[k]) for k in ("previous", "still_running_child")]
assert (
    parent.joinpath("cwd").resolve() == OUT
    and (parent / "cmdline").read_bytes().split(b"\0")[1] == b"src/controller.py"
)
assert (parent / "stat").read_text().split()[2] == "T" and not (OUT / "training").exists()
while True:
    stat = (child / "stat").read_text().split()
    assert stat[3] == parent.name
    if stat[2] == "Z":
        state["dry_exit"] = os.waitstatus_to_exitcode(int(stat[51]))
        break
    time.sleep(1)
assert (parent / "stat").read_text().split()[2] == "T"
assert (parent / "task" / parent.name / "children").read_text().split() == [child.name]
assert not (OUT / "training").exists()
state.update(handoff_utc=now(), new_supervisor=os.getpid(), no_live_children=True)
save(path, state)
print("Switching scheduler", state, flush=True)
# Only the old L30 scheduler is stopped, after torchrun exits and all work processes have exited.
os.kill(int(parent.name), signal.SIGTERM)
os.kill(int(parent.name), signal.SIGCONT)
for _ in range(500):
    if not parent.exists():
        break
    time.sleep(0.01)
assert not parent.exists()
import sys, runpy

sys.argv = ["src/controller.py", "--after-initial-dry"]
runpy.run_path("src/controller.py", run_name="__main__")
