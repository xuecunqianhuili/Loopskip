"""Read-only cross-task audit for signed R23 scene streams, no policy inference."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

WORK = Path(os.environ["WORK"]).resolve()
RID = os.environ["RUN_ID"]
RT = WORK / "deps/RoboTwin"
sys.path.insert(0,str(RT/"description/utils"))
import generate_episode_instructions as language


def read(file):
    file = Path(file).resolve()
    assert WORK in file.parents
    return json.loads(file.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(data):
    return sha(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False).encode())


def verify(manifests):
    protocol=read(WORK/"plans/protocol.json")
    assert protocol["run_id"]==RID
    assert Path(language.__file__).resolve()==RT/"description/utils/generate_episode_instructions.py"
    seen_keys, seen_seeds=set(),set()
    checked=[]
    for manifest in manifests:
        manifest=Path(manifest).resolve()
        info=read(manifest)
        assert info["run_id"]==RID and info["work"]==str(WORK)
        assert manifest.with_suffix(".sha256").read_text().split()[0]==sha(manifest.read_bytes())
        for row in info["rows"]:
            root=Path(row["record_dir"])
            source=read(row["scene_file"])
            config=read(root/"sim_config.json")
            camera=read(row["camera_file"])
            events=[json.loads(line) for line in (root/"sim_events.jsonl").read_text().splitlines()]
            assert all(e["key"]==row["key"] and e["run_id"]==RID for e in events)
            assert [e["event"] for e in events]==["candidate","expert_setup","expert_play","expert_end",
                                                "rollout_setup","rollout_ready","closed"]
            assert events[3]["plan_success"]
            assert all(row[k]==source[k] for k in ("run_id","key","seed","instruction","task","setting","step_limit"))
            assert row["instruction_type"]=="unseen" and row["split"]==info["split"]
            assert row["key"] not in seen_keys and row["seed"] not in seen_seeds
            seen_keys.add(row["key"])
            seen_seeds.add(row["seed"])
            settings=protocol["simulation"]["settings"][row["setting"]]
            for k in ("camera","embodiment","domain_randomization","data_type"):
                assert config[k]==settings[k]
            assert config["task_name"]==row["task"] and config["task_config"]=="demo_"+row["setting"]
            assert protocol["simulation"]["tasks"][row["task"]]==row["step_limit"]
            assert row["initial"]["camera_sha256"]==fingerprint(camera)
            assert row["initial"]["scene_sha256"]==fingerprint(source["scene"])
            assert row["noise"]["sha256"]==sha(Path(row["noise"]["path"]).read_bytes())
            random.seed(row["seed"])
            expected=language.generate_episode_descriptions(row["task"],[source["expert_info"]],100)[0]["unseen"]
            assert row["instruction"] in expected
            home=[0.,0.,0.,0.,0.,0.,1.]*2
            assert source["scene"]["qpos"]==home
            with np.load(row["initial_file"],allow_pickle=False) as obs:
                assert obs["instruction"].item()==row["instruction"] and np.array_equal(obs["state"],home)
                for k in ("state","head","left","right"):
                    assert sha(obs[k].tobytes())==row["initial"]["hashes"][k]
                for k in ("head","left","right"):
                    assert obs[k].shape==(240,320,3) and obs[k].dtype==np.uint8 and obs[k].std()>0
            checked.append(dict(key=row["key"],task=row["task"],pid=events[0]["pid"],setting=row["setting"],
                                start=events[0]["ts"],end=events[-1]["ts"],camera=row["initial"]["camera_sha256"],
                                head=row["initial"]["hashes"]["head"],qpos=row["initial"]["hashes"]["state"]))
    switches=[]
    for pid in sorted({e["pid"] for e in checked}):
        order=sorted((e for e in checked if e["pid"]==pid), key=lambda e:e["start"])
        for previous,current in zip(order,order[1:]):
            assert previous["end"]<=current["start"]
            if previous["task"]!=current["task"]:
                switches.append([previous["key"],current["key"]])
    return dict(run_id=RID,manifests=list(map(str,manifests)),verified=len(checked),
                tasks=len({e["task"] for e in checked}),distinct_proprio=len({e["qpos"] for e in checked}),
                distinct_head=len({e["head"] for e in checked}),settings=dict(Counter(e["setting"] for e in checked)),
                task_switches=switches,records=checked)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--manifest",nargs="+",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if (args.work.resolve()!=WORK or args.run_id!=RID or WORK not in args.output.resolve().parents):
        parser.error("Mismatched identity")
    report=verify(args.manifest)
    with args.output.open("x") as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in report.items() if k not in ("records","task_switches")}),
          "cross_task_resets",len(report["task_switches"]))
