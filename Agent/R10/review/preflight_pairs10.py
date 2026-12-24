"""Read R09-C itself before R10 evaluation. No fake C6 records or formal G4 receipts."""
import csv,hashlib,importlib.util,json,os,tempfile,time
from pathlib import Path
from common import OUT, digest, read, save, canonical
import stats10,verify10

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    src=OUT.parent/'R09'
    origin=src/'src/verify09.py'
    handle=importlib.util.spec_from_file_location('reference_r09',origin)
    ref=importlib.util.module_from_spec(handle)
    handle.loader.exec_module(ref)
    prior=read(src/'checks/final_validation.json')
    assert prior['status']=='PASS'
    plan=read(OUT/'plans/waves.json')
    assert digest(OUT/'plans/waves.json')==digest(src/'plans/waves.json')==prior['provenance']['plans/waves.json']
    schedule=verify10.check_plan(plan)
    sig={k:plan[k] for k in ('protocol_sha256','topology_sha256')}
    weight=prior['weights']['C']
    assert weight==digest(src/'weights/C_ep3_merged.pt')
    print('C3 SHA',weight)
    start=time.monotonic()
    agreement={}; anchors={}; behavior=[]; info={}
    with tempfile.TemporaryDirectory(dir=OUT/'runtime',prefix='preflight_r09c_') as tmp:
        tree=Path(tmp)
        for seed in (42,43):
            key=f'C_{seed}'
            mapped=f'C3_{seed}'
            original=src/'results'/key
            sig1=dict(**sig,model_sha256=weight,noise_sha256=verify10.NOISE[seed])
            rows,diags,latency=ref.check_case(src,key,agreement,schedule,sig1,None,True)
            print(key,'R09 original replayed')
            p=tree/'results'/mapped
            p.mkdir(parents=True)
            with (original/'episodes.jsonl').open() as a, (p/'episodes.jsonl').open('w') as b:
                for line in a:
                    r=json.loads(line)
                    assert (r['case'],r['model'])==(key,'C')
                    r.update(case=mapped,model='C3')
                    b.write(json.dumps(r,separators=(',',':'))+'\n')
            src_sha=digest(original/'episodes.jsonl')
            assert src_sha==prior['episodes_sha256'][key]
            run=read(original/'run.json')
            run.update(case=mapped,model='C3',reused=True,episodes_sha256=digest(p/'episodes.jsonl'))
            save(p/'run.json',run)
            got,lat=stats10.collect(tree,mapped,seed,'C3',plan,anchors,behavior)
            assert got==rows and latency['wall_s']==lat['wall_s'] and latency['requests']==lat['requests']
            assert len(agreement)==len(anchors)==2000 and all(anchors[k][:2]==v for k,v in agreement.items())
            scores=sum(val[0] for val in got.values())
            assert scores=={42:1946,43:1935}[seed]
            counters={suite:sum(val[0] for k,val in got.items() if k[0]==suite) for suite in stats10.SUITES}
            print(key,scores,counters)
            info[mapped]=dict(episodes=len(got),score=scores,suites=counters,episodes_sha256=src_sha,
                mapped_episode_count=len(got),wave_count=500,checked_plan_commands=True,keys_sha256=canonical(sorted(got.items())))
    assert not tree.exists()
    save(OUT/'checks/stats_preflight_C3.json',dict(status='PASS',scope='R09-C historical replay only. This is not a fresh R10 gate.',
        source=digest(Path(__file__)),verifier_reference=digest(origin),current_stats=digest(OUT/'src/stats10.py'),cases=info,
        same_state_frame=True,keys=len(anchors),temporary_removed=True,wall_s=time.monotonic()-start,**sig))
    print('prior C3 verified',time.monotonic()-start)

if __name__=='__main__':main()
