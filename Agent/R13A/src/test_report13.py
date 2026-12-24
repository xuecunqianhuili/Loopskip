"""Small synthetic records for the ledger and report functions. No simulation, no launch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import ledger as ld
import report13 as rpt
import full_stats as perf


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")


def run():
    plan = ld.load(next((ld.OUT / "plans").glob("twin-B1-*.json")))
    rows = [x for x in plan if x["cell"] < 4 and x["trial"] < 2]
    bench = "twin"
    sig = "fixture"
    with (
        TemporaryDirectory(dir=ld.OUT / "tmp") as folder,
        patch.object(ld, "OUT", Path(folder)),
        patch.object(rpt, "OUT", Path(folder)),
        patch.object(perf, "OUT", Path(folder)),
        patch.dict(ld.TOTAL, twin=len(rows)),
        patch.object(rpt, "tasks", lambda b: {x["task"]: 1 for x in rows}),
        patch.object(
            rpt, "cells", lambda b: [(x["task"], x["condition"]) for x in rows]
        ),
    ):
        base = ld.OUT / "plans" / bench / sig
        root = ld.OUT / "results" / bench / sig
        ld.seal(base / "layout.json", rows)
        for r in ld.ROUTES:
            for row in rows:
                i, j = row["cell"], row["trial"]
                scene = dict(
                    scene_seed=100 + j,
                    instruction="demo",
                    initial_id=f"{i}.{j}",
                    initial_obs="fixture",
                )
                ld.seal(base / "full" / (ld.logid(i, j) + ".json"), scene)
                rec = dict(
                    trial=ld.trialkey(row, scene),
                    sig=sig,
                    kind="full",
                    route=r,
                    steps=1,
                    queries=1,
                    plans=[dict(executed=1)],
                    commands=[None],
                    termination="fixture",
                    episode_s=9,
                    planning_s=2,
                    success=(r == "C") == (row["condition"] == "clean"),
                )
                ld.seal(ld.rowfile(root, r, i, j), rec)
        expected = rpt.report(bench, sig)
        assert expected["clean"]["comparisons"]["C-A"]["net"] == 4
        assert expected["randomized"]["comparisons"]["C-A"]["net"] == -4
        assert expected["clean"]["comparisons"]["C-A"]["p_two_sided"] == 0.125
        assert expected["clean"]["overall"]["A"]["mean_success_s"] is None
        assert expected["clean"]["by_task"]["C"][rows[0]["task"]]["episodes"] == 2
        proof = ld.rowfile(root, "A", 0, 0)
        trace = (
            ld.OUT
            / "logs"
            / bench
            / sig
            / f"full-A-0-None-{proof.stat().st_mtime_ns - 1000000000}.gpu.jsonl"
        )
        trace.parent.mkdir(parents=True)
        trace.write_text(
            json.dumps(
                dict(uuid="GPU-X", process_mib={"10": 7, "20": 9}, free_MiB=90, util=60)
            )
            + "\n"
        )
        assert perf.finalize(bench, sig, "A")["gpu"]["GPU-X"]["group_peak_MiB"] == 16
        shadow = proof.with_name("extra.json")
        proof.rename(shadow)
        reject(lambda: rpt.report(bench, sig))
        reject(lambda: ld.result_keys(bench, root, rows, "A", partial=True))
        shadow.rename(proof)
        bad = ld.load(proof)
        bad["trial"]["scene_seed"] += 1
        proof.unlink()
        ld.seal(proof, bad)
        reject(lambda: rpt.report(bench, sig))
        proof.unlink()
        reject(lambda: rpt.report(bench, sig))
        assert (
            len(ld.result_keys(bench, root, rows, "A", partial=True)) == len(rows) - 1
        )
    print(
        "synthetic only: paired tests, by-task metrics, conditions, missing/extra/changed scenes, partial recovery, wall and GPU attribution passed"
    )


if __name__ == "__main__":
    run()
