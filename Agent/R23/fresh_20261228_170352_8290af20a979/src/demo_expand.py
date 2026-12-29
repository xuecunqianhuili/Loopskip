"""Resume an explicit, signed set of original trajectory downloads by cell."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import json
from pathlib import Path
import time
import traceback

import demos as d


def digest(p):
    return d._sha(Path(p).read_bytes())


def check(part,plan,cell,n):
    receipt=json.loads(part.read_text())
    if receipt["signature"]!=plan or receipt["run_id"]!=d.RUN:
        raise ValueError("Foreign cell checkpoint")
    rows=d.rows(receipt["rows"])
    if [r["rank"] for r in rows]!=list(range(n)):
        raise ValueError("Bad ranks")
    for r in rows:
        if ((r["task"],r["setting"])!=cell or
            digest(d._inside(r["path"]))!=r["hdf5"]["sha256"] or
            digest(d._inside(r["instruction_path"]))!=r["prompts"]["sha256"]):
            raise ValueError("Corrupt raw member")
    return rows


def run(a):
    if a.work.resolve()!=d.WORK or a.run_id!=d.RUN or not 1<=a.workers<=8 or not 2<=a.per_cell<=50:
        raise ValueError("Invalid run or worker selection")
    manifest=d._inside(a.manifest)
    root=manifest.with_suffix(".parts")
    root.mkdir(exist_ok=True,parents=True)
    proofs=[d.WORK/f"checks/{setting}_pair.json" for setting in ("clean","randomized")]
    for p in proofs:
        pair=json.loads(p.read_text())
        if pair["run_id"]!=d.RUN or not pair["valid"] or not pair["exact"]:
            raise ValueError("Missing exact native and harness engineering pair")
    pilot=d.WORK/"router/pilot/done.json"
    first=json.loads(pilot.read_text())
    if first["run_id"]!=d.RUN or first["updates"]!=1 or first["change_l2"]<=0:
        raise ValueError("Pilot update has not passed")
    cells=[(t,s) for t in d.TASKS for s in ("clean","randomized")]
    if len(cells)!=100:
        raise ValueError("Expected all official cells")
    cfg=dict(run_id=d.RUN,manifest=str(manifest),revision=d.REV,per_cell=a.per_cell,
             cells=[dict(task=t,setting=s,episodes=d._order(t,s)[:a.per_cell]) for t,s in cells],
             source={str(p):digest(p) for p in (Path(__file__),Path(d.__file__),d.WORK/"plans/protocol.json",
                                 d.WORK/"plans/sim_hf.json",d.WORK/"raw/pilot.jsonl",pilot,*proofs)})
    signature=d._sha(d._json_line(cfg))
    checkpoint=root/"plan.json"
    with (root/"lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if checkpoint.exists()!=a.resume:
            raise RuntimeError("Use --resume exactly when continuing the existing signed plan")
        d._write(checkpoint,d._json_line(dict(**cfg,signature=signature)))
        def cell_job(i):
            cell=cells[i]
            part=root/f"{i:03d}.json"
            if part.exists():
                return check(part,signature,cell,a.per_cell)
            for trial in range(3):
                try:
                    rows=d.fetch_cell(*cell,a.per_cell)
                    d._write(part,d._json_line(dict(run_id=d.RUN,signature=signature,rows=rows)))
                    return check(part,signature,cell,a.per_cell)
                except Exception:
                    with (root/f"{i:03d}.errors.jsonl").open("ab") as log:
                        log.write(d._json_line(dict(run_id=d.RUN,signature=signature,cell=cell,
                            attempt=trial,timestamp=time.time(),traceback=traceback.format_exc())))
                    if trial==2:
                        raise
                    time.sleep(5*(trial+1))
        output,failed={},[]
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            pending={pool.submit(cell_job,i):i for i in range(len(cells))}
            for future in as_completed(pending):
                i=pending[future]
                try:
                    output[i]=future.result()
                except Exception as exc:
                    failed.append(i)
                    print("CELL_FAILED",i,cells[i],repr(exc),flush=True)
                print("CELL_PROGRESS",len(output),len(failed),len(cells),flush=True)
        if failed:
            raise RuntimeError(f"Unresolved official archives: {failed}. Resume the same plan.")
        rows=d.rows([r for i in range(len(cells)) for r in output[i]])
        unique={r["trajectory"]:r for r in rows}
        for row in d.rows(d.WORK/"raw/pilot.jsonl"):
            if unique.get(row["trajectory"])!=row:
                raise RuntimeError("Pilot split drift")
        if len(rows)!=100*a.per_cell or len(unique)!=len(rows):
            raise ValueError("Unexpected trajectory count")
        d._write(manifest,b"".join(d._json_line(r) for r in rows))
        result=dict(run_id=d.RUN,signature=signature,manifest=str(manifest),sha256=digest(manifest),
                    trajectories=len(rows),cells=len(cells),by_split=dict(Counter(r["split"] for r in rows)),
                    transitions=sum(r["transitions"] for r in rows),
                    replans_24=sum((r["transitions"]+23)//24 for r in rows))
        d._write(manifest.with_suffix(".summary.json"),d._json_line(result))
        print("RAW_COMPLETE",json.dumps(result),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--work",required=True,type=Path)
    p.add_argument("--run-id",required=True)
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--per-cell",type=int,default=5)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
