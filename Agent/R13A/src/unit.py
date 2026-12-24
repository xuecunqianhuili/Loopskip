"""CPU-only negative tests and unscored disk recovery fixture."""

from ledger import *
from report13 import paired, difference
from worker import native
from tempfile import TemporaryDirectory
import numpy as np, sys, signal


def fails(fn):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError("invalid input accepted")


def run():
    proof = {}
    dev = json.loads((OUT / "checks/devices.json").read_text())
    for b in MODEL:
        rows = layout(b, dev)
        keys = {(t["task"], t["condition"], t["trial"]) for t in rows}
        check(len(rows) == len(keys) == TOTAL[b], "key domain")
        check(rows == load(OUT / "plans" / f"{b}-B1-{digest(rows)[:16]}.json"), "immutable plan")
        proof[b] = dict(
            n=len(rows), per_gpu=[sum(t["worker"] == i for t in rows) for i in range(8)], sha256=digest(rows)
        )
    fixture = {str(i): dict(success=i < 5) for i in range(8)}
    rev = {str(i): dict(success=False) for i in range(8)}
    check(paired(fixture, rev)["p_two_sided"] == 0.0625 and paired(rev, fixture)["net"] == -5, "two-sided exact")
    check(paired(rev, rev)["p_two_sided"] == 1, "no discordant pairs")
    proof["both_directions"] = [fails(lambda: paired(fixture, {})), fails(lambda: paired({}, rev))]
    arr = np.arange(12 * 29, dtype=np.float32).reshape(1, 12, 29)
    names = ["left_arm", "right_arm", "left_hand", "right_hand", "waist"]
    cmd = {f"action.{g}": x for g, x in zip(names, np.split(arr, [7, 14, 20, 26], axis=-1))}
    slices = dict(right=[0, 7], right_gripper=[7, 13], left=[13, 20], left_gripper=[20, 26], torso=[26, 29])
    got = native("gr1", cmd, dict(control_slices=slices))
    check(
        got.tobytes() == arr[0][:, np.r_[7:14, 20:26, 0:7, 14:20, 26:29]].astype("float64").tobytes(),
        "native permutation",
    )
    with TemporaryDirectory(dir=OUT / "tmp") as w:
        p = Path(w) / "fixture.json"
        kid = os.fork()
        if kid == 0:
            seal(p, rows[0])
            os.kill(os.getpid(), signal.SIGKILL)
        _, code = os.waitpid(kid, 0)
        check(os.waitstatus_to_exitcode(code) == -9, "expected SIGKILL")
        prior = sha(p)
        seal(p, rows[0])
        check(load(p) == rows[0] and sha(p) == prior, "resume changed a committed record")
        proof["rejected_overwrite"] = fails(lambda: seal(p, rows[1]))
        raw = json.loads(p.read_text())
        raw["data"]["trial"] += 1
        atomic(p, raw)
        proof["reject_corrupt"] = fails(lambda: load(p))
    proof["stepwise"] = difference({"plans": [{"raw_sha256": "a"}]}, {"plans": [{"raw_sha256": "b"}]})
    proof["fixture_only"] = True
    atomic(OUT / "checks/unit.json", proof)
    print(proof)


if __name__ == "__main__":
    run()
