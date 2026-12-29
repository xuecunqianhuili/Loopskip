"""Only this tiny entry point runs inside the R13A simulator interpreter."""

from pathlib import Path
import sys, os

runtime = Path(os.environ["OUT"]).resolve()
parent = Path(os.environ["D"]).resolve()
if not runtime.is_relative_to(parent) or Path.cwd() != runtime:
    raise RuntimeError("invalid writable roots")


def audit(event, args):
    if event == "open":
        f, mode, flags = args
        if not (flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC)):
            return
    elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.rename", "os.chmod", "os.truncate"):
        f = args[0]
    else:
        return
    if isinstance(f, (str, bytes)):
        p = Path(os.fsdecode(f)).resolve()
        if not p.is_relative_to(parent) and not p.is_relative_to("/dev"):
            raise PermissionError(f"simulator attempted external write: {p}")


sys.addaudithook(audit)
if os.environ["BENCH"] != "robotwin":
    raise RuntimeError("RoboTwin only")
sys.path.insert(0,str(parent/"eval_stream"))
import native_twin
sys.modules["twin_sim"]=native_twin
sys.path.insert(0, str(Path(os.environ["A"]) / "src"))
import bridge

if Path(bridge.__file__).resolve() != Path(os.environ["A"]) / "src/bridge.py":
    raise RuntimeError("wrong simulator bridge")
if __name__ == "__main__":
    bridge.main()
