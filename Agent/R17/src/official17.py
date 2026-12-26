"""One-way quarantine. Export only task schemas and official state hashes.
No observation, action, reward or episode label is deserialized or exported.
"""
import re, argparse
from concurrent.futures import ProcessPoolExecutor
from rootutil17 import (Path,BASE,OFFICIAL,SUITES,SCALE,make_env,metadata,schema,
                        fingerprint,sha,sig,filed,read,save,locked,json)
R16=BASE.parent/"R16"
REF=BASE.parent/"R10F/checks/eval_tasks.json"
STATE=re.compile(rb'"initial_state":\[([^\]]+)\],"initial_state_sha256":"([a-f0-9]+)"')
def stable_states():
    signed={p:h for h,p in (ln.split(maxsplit=1) for ln in (R16/"DONE").read_text().splitlines())}
    plan="plans/waves.json"
    assert filed(R16/plan)==signed[plan]
    waves=read(R16/plan)["protocol"]["waves"]
    assert len(waves)==500
    out={}
    for w,row in enumerate(waves):
        p=f"recordings/wave_{w:03}.json"
        data=(R16/p).read_bytes()
        assert signed[p]==sha(data)
        matches=STATE.findall(data)
        assert row["wave"]==w and len(matches)==len(row["slots"])==4
        for i,(slot,(x,h)) in enumerate(zip(row["slots"],matches)):
            assert slot["slot"]==i and 0<=slot["episode"]<50
            d=out.setdefault((slot["suite"],slot["task_id"]),{})
            assert slot["episode"] not in d
            d[slot["episode"]]=(json.loads(b"["+x+b"]"),h.decode())
    assert len(out)==40 and all(len(v)==50 for v in out.values())
    return out,signed[plan]
def one(args):
    import torch
    from libero.libero import get_libero_path
    suite,tid,states,task=args
    env,lang,bddl=make_env(suite,tid,False)
    try: sch=schema(env)
    finally:env.close()
    assert task['language']==lang and task['bddl_sha256']==bddl
    obj,_=metadata(suite,tid)
    path=Path(get_libero_path("init_states"))/obj.problem_folder/obj.init_states_file
    digest=filed(path)
    assert digest==task["init_sha256"] and task["count"]==50
    initial=torch.load(path,map_location="cpu",weights_only=False)
    assert len(initial)>=50
    rows=[]
    for i in range(50):
        x,h=states[i]
        st=fingerprint(x,sch)
        assert h==st["sha256"]
        rows.append(dict(raw=fingerprint(initial[i],sch),stable=st))
    print("official fingerprints",suite,tid,len(rows),flush=True)
    return dict(suite=suite,task_id=tid,bddl_sha256=bddl,init_sha256=digest,schema=sch,hashes=rows)
def main(workers):
    states,waves=stable_states()
    refs={(r['suite'],r['task']):r for r in read(REF)['tasks']}
    jobs=[(s,t,states[s,t],refs[s,t]) for t in range(10) for s in SUITES]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=list(pool.map(one,jobs))
    out=dict(status="PASS",count=sum(len(t['hashes']) for t in data),
             precision=1/SCALE,waves_sha256=waves,eval_tasks_sha256=filed(REF),
             code={f:filed(BASE/'src'/f) for f in ('official17.py','rootutil17.py')},tasks=data)
    assert out["count"]==2000
    out["signature"]=sig(out)
    save(OFFICIAL,out)
    print("official fingerprint-only export",out["count"],out["signature"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=4)
    with locked("official"):
        main(p.parse_args().workers)
