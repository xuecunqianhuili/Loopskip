"""Screening only. Recognize three pinned upstream missing-grasp failures.

No environment is patched. Native exceptions are classified after a real
sim.prepare call. Other errors reach the signed original same-key retry path.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys
import time
import traceback

import scenes
import sim

W=scenes.WORK
RT=scenes.RT
RUN=scenes.RUN
SELF=Path(__file__).resolve()
TARGET="target_pose cannot be None for move action."
original_prepare=sim.prepare


def prepare(row,folder):
    folder=Path(folder)
    reservation=scenes.unseal(folder/"reservation.json")
    if reservation["row"]!=row:
        raise RuntimeError("Classifier called on unreserved scene")
    provenance=dict(run_id=RUN,key=row["key"],pid=os.getpid(),classifier=CLASSIFIER,
                    trigger="expert_play only",attempt=reservation["attempt"])
    scenes.seal(folder/"classifier.json",provenance)
    try:
        return original_prepare(row,folder)
    except (AssertionError,IndexError,TypeError) as exc:
        records=[scenes.json.loads(line) for line in (folder/"sim_events.jsonl").read_text().splitlines()]
        if [r["event"] for r in records]!=["candidate","expert_setup","expert_play","error","closed"]:
            raise
        tb=list(traceback.walk_tb(exc.__traceback__))
        seq=[(Path(frame.f_code.co_filename).resolve(),frame.f_code.co_name) for frame,_ in tb]
        if isinstance(exc,TypeError):
            frame,lineno=tb[-1]
            if (str(exc)!="'NoneType' object is not subscriptable" or row["task"]!="click_alarmclock" or
                seq[-1]!=(RT/"envs/click_alarmclock.py","play_once") or lineno!=55):
                raise
            # This line slices get_grasp_pose(... )[:3] directly. With an
            # existing contact, the None comes from choose_best_pose finding
            # no successful plans. Missing contact metadata is an error.
            obj=frame.f_locals["self"]
            if (not obj.plan_success or int(obj.alarmclock_id) not in (1,3) or
                    obj.alarm.get_contact_point(0,"matrix") is None):
                raise
            cause="no pre-grasp pose at click_alarmclock.py:55 for contact 0"
        elif isinstance(exc,IndexError):
            if (str(exc)!="list index out of range" or row["task"]!="put_bottles_dustbin" or
                seq[-1]!=(RT/"envs/put_bottles_dustbin.py","play_once")):
                raise
            frame,lineno=tb[-1]
            side={97:"right_action",116:"left_action"}.get(lineno)
            # RoboTwin's grasp_actor returns exactly (None, []) when a
            # preceding operation failed, but this task still indexes [1][0].
            if (not side or frame.f_locals["self"].plan_success or
                frame.f_locals.get(side)!=(None,[])):
                raise
            cause=f"plan_success=False, empty {side} at put_bottles_dustbin.py:{lineno}"
        else:
            if str(exc)!=TARGET:
                raise
            if seq[-3:] != [(RT/f"envs/{row['task']}.py","play_once"),
                            (RT/"envs/_base_task.py","grasp_actor"),
                            (RT/"envs/utils/action.py","__init__")]:
                raise
            grasp=tb[-2][0].f_locals
            if (grasp["pre_grasp_pose"] is not None or grasp["grasp_pose"] is not None or
                    tb[-1][0].f_locals["target_pose"] is not None):
                raise
            cause="no pre-grasp or grasp pose"
        import torch
        torch.cuda.synchronize()
        free,_=torch.cuda.mem_get_info()
        if free<1600*1024**2 or torch.cuda.memory_stats().get("num_ooms",0):
            raise RuntimeError("Possible resource failure during expert planning") from exc
        reason=f"native expert rejected: {cause}, {type(exc).__name__}: {exc}"
        detail=dict(**provenance,event="rejected",ts=time.time(),reason=reason,
                    trace=traceback.format_exc(),cuda_free_bytes=free,
                    reference=str(RT/"script/eval_policy.py")+":270-292")
        with (folder/"sim_events.jsonl").open("ab") as f:
            f.write(scenes.raw(detail))
            f.flush()
            os.fsync(f.fileno())
        print("EXPERT_GEOMETRY_REJECTION",row["key"],detail["trace"],flush=True)
        return None


if __name__=="__main__":
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--classifier-sha256",required=True)
    p.add_argument("--replay-key")
    extra,rest=p.parse_known_args()
    if (SELF!=W/"src/scenes_expert3.py" or scenes.digest(SELF)!=extra.classifier_sha256 or
        "--split" not in rest or rest[rest.index("--split")+1]!="dev" or "--merge" in rest or
        "--shard-id" not in rest or "--num-shards" not in rest or "--name" in rest):
        raise ValueError("Only signed Dev pre-generation is permitted")
    dirs=[SELF,W/"src/scenes.py",W/"src/sim.py",W/"plans/protocol.json",RT/"envs/_base_task.py",
          RT/"envs/utils/action.py",RT/"script/eval_policy.py",RT/"envs/put_bottles_dustbin.py",RT/"envs/click_alarmclock.py"]
    CLASSIFIER={str(p):scenes.digest(p) for p in dirs}
    spec=scenes.unseal(W/"scenes/dev/plan.json")
    if spec["split"]!="dev" or spec["per_cell"]!=2 or spec["num_shards"]!=int(rest[rest.index("--num-shards")+1]):
        raise RuntimeError("Wrong original screening plan")
    for name in (W/"src/scenes.py", W/"src/sim.py", W/"plans/protocol.json"):
        if spec["sources"][str(name)]!=CLASSIFIER[str(name)]:
            raise RuntimeError("Original screening code changed")
    shard=int(rest[rest.index("--shard-id")+1])
    directory=W/f"scenes/dev/shard_{shard:04d}"
    directory.mkdir(exist_ok=True)
    if extra.replay_key is not None:
        if "--resume" not in rest:
            raise RuntimeError("Same-key replay requires --resume")
        state=scenes.unseal(directory/"state.json")
        pending,_=scenes.replay_state(W/"scenes/dev",spec,shard,state,verify=True)
        if not pending or pending["row"]["key"]!=extra.replay_key:
            raise ValueError("Not the next reserved scene")
    launch=dict(run_id=RUN,sources=CLASSIFIER,spec=spec,argv=sys.argv,pid=os.getpid())
    scenes.seal(directory/f"classifier_{time.time_ns()}.json",launch)
    print("EXPERT_CLASSIFIER",scenes.sha(scenes.raw(launch)),CLASSIFIER,flush=True)
    sim.prepare=prepare
    sys.argv=[str(SELF),*rest]
    scenes.main()
