"""CPU-only synthetic tests, isolated from real scores, gates and checkpoints."""
import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from common import OUT, read, save, digest, canonical
import stats10 as a
import verify10 as b
import report10 as report


def binary_hash(value,dtype='<f4'):
    return hashlib.sha256(np.asarray(value,dtype=dtype).tobytes()).hexdigest()


def compact(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,separators=(',',':')))


def synthetic_rows(c,spec,top,w):
    rows=[]
    wi=w['wave']
    for item in w['slots']:
        j=item['slot']
        key=b.ident(item)
        i=wi*4+j
        # Historical score guards apply only to the synthetic C3 fixtures. C6 exercises opposite directions.
        ok=(i*313+13*c)%2000 >= (54,65,40,75)[c]
        n=(10+j*6+i%4) if ok else b.LIMIT[item['suite']]
        nr=(n+7)//8
        cmds=[[.5*((h+c)%4),0,0,0,0,0,(-1)**(h//9)] for h in range(nr*8)]
        plans=[cmds[k:k+8] for k in range(0,nr*8,8)]
        state=[j,wi,42]
        frame=canonical(key) if wi else hashlib.sha256(bytes([j,j])).hexdigest()
        rows.append(dict(**spec,**item,**top[w['worker']],wave=wi,success=ok,steps=n,
            wall_s=5.,terminal='success' if ok else 'timeout',
            requests=nr,plans=plans,plan_sha256=[binary_hash(p) for p in plans],
            raw_plan_sha256=[canonical('raw')]*nr,commands=cmds[:n],action_sha256=binary_hash(cmds[:n]),
            request_ms=[.22*j+x for x in range(nr)],batch_ms=[.25+x for x in range(nr)],
            initial_state=state,initial_state_sha256=binary_hash(state,'<f8'),first_frame_sha256=frame,
            rgb_sha256=[frame]*nr))
    for row in rows:
        row['active_slots']=[[r['slot'] for r in rows if r['requests']>j] for j in range(row['requests'])]
    return rows


def create(root,old):
    plan=read(OUT/'plans/waves.json')
    p=plan['protocol']
    top,waves,repeat=p['topology'],p['waves'],p['repeat']
    static={k:v for k,v in plan.items() if k!='protocol'}
    config=read(OUT/'plans/eval10.json')
    paths=['checks/eval_tasks.json','src/stats10.py','src/verify10.py','src/report10.py','plans/waves.json']
    paths.extend('src/'+k+'.py' for k in p['code'])
    paths.extend(config['code'])
    for name in paths:
        dest=root/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(OUT/name,dest)
    (old/'plans').mkdir(parents=True)
    shutil.copyfile(root/'plans/waves.json',old/'plans/waves.json')
    weights={}
    model_paths={'C3':old/'weights/C_ep3_merged.pt','C6':root/'weights/C6_ep6_merged.pt'}
    for m,path in model_paths.items():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(('SYNTHETIC_'+m).encode())
        weights[m]=digest(path)
        check=old/'checkpoints/C/step_06510.pt' if m=='C3' else root/'checkpoints/step_13020.pt'
        check.parent.mkdir(exist_ok=True,parents=True)
        check.write_bytes(('SYNTHETIC_TRAIN_'+m).encode())
        record=dict(status='PASS',sha256=weights[m],step=6510 if m=='C3' else 13020,
                    online_distinct=True,bitwise=True,same_device=True,changed=24,checkpoint_sha256=digest(check))
        save(root/'checks'/('G1.json' if m=='C3' else 'merge_C6.json'),record)
        if m=='C3':save(old/'checks/merge_C.json',record)
    config.update(models={k:str(v) for k,v in model_paths.items()},C3_sha256=weights['C3'])
    save(root/'plans/eval10.json',config)
    adapter=config['adapter_sha256']
    images=np.arange(4,dtype=np.uint8).reshape(4,1)
    np.savez(root/'checks/b1_inputs.npz',agentview=images,wrist=images)
    b1=dict(gpu=0,uuid=top[0]['uuid'],observations_sha256=digest(root/'checks/b1_inputs.npz'),exclusive=False,
            process=7000,occupancy_samples=[dict(pids=[7000,77],exclusive=False)],status='PASS',seed=42,
            cuda_graph=False,units='ms',**static,models={})
    for m in weights:
        b1['models'][m]=dict(model_sha256=weights[m],warmup=20,iterations=100,
                            **{field+'_ms':(np.linspace(.2,.8,100)*(3 if field=='total' else 1)).tolist() for field in a.B1_FIELDS})
    save(root/'results/b1.json',b1)
    old_sha={}
    cases={}
    for c,case in enumerate(b.CASES):
        path=root/'results'/case
        m,sd=case.split('_')
        spec=dict(case=case,model=m,noise_seed=int(sd),env_seed=42,model_sha256=weights[m],
                  noise_sha256=b.NOISE[int(sd)],**static)
        save(path/'spec.json',spec)
        reused=case=='C3_42'
        previous='C_'+sd
        old_case=old/'results'/previous
        old_spec=dict(spec,case=previous,model='C')
        jobs={}
        for num,(stage,wis) in enumerate([('formal',range(500)),('repeatA',repeat[:4]),('repeatA',repeat[4:]),('repeatB',repeat)]):
            prior=reused and stage=='formal'
            folder=old if prior else root
            key=previous if prior else case
            at=str(1000+c*10+num)
            pid=2000+int(at)
            log=f'logs/eval/{key}/{stage}/{at}/execution.json'
            worker='src/worker09.py' if prior else 'src/worker10.py'
            commands=[p['version']['executable'],worker,key,stage,at,str(pid)]
            processes={str(g):dict(pid=5000+100*num+g,cmd=commands) for g in range(8)}
            planned={str(g):[i for i in wis if waves[i]['gpu']==g] for g in range(8)}
            save(folder/log,dict(case=key,stage=stage,attempt=at,manager=pid,elapsed=3600.+c,
                processes=processes,planned=planned,adapter_sha256=adapter))
            if stage=='formal':formal=log
            for wi in wis:
                worker_pid=processes[str(waves[wi]['gpu'])]['pid']
                jobs[stage,wi]=dict(signature=spec,worker_pid=worker_pid,topology=top[waves[wi]['worker']],
                     attempt=at,clients=[worker_pid+300+j for j in range(4)])
        restart=[]
        repeated=[]
        with (path/'episodes.jsonl').open('w') as out:
            for w in waves:
                wi=w['wave']
                rows=synthetic_rows(c,spec,top,w)
                for row in rows:print(json.dumps(row,separators=(',',':')),file=out)
                entry=dict(rows=rows,sha256=canonical(rows),execution=jobs['formal',wi],peak_GiB=11.)
                compact(root/f'recordings/{case}/wave_{wi:03d}.json',entry)
                if wi in repeat:
                    rec=dict(wave=wi,gpu=w['gpu'],files=[],attempts=[],workers=[],
                             sha256=canonical([{k:v for k,v in r.items() if k not in ('wall_s','request_ms','batch_ms')} for r in rows]))
                    for stage in ('repeatA','repeatB'):
                        job=jobs[stage,wi]
                        dest=root/f'checks/repeat/{case}/{stage}/wave_{wi:03d}.json'
                        compact(dest,dict(entry,execution=job))
                        rec['files'].append(digest(dest))
                        rec['attempts'].append(job['attempt'])
                        rec['workers'].append(job['worker_pid'])
                        if stage=='repeatA':
                            restart.append(dict(wave=wi,worker=job['worker_pid'],attempt=job['attempt'],
                                           manager=2000+int(job['attempt']),sha256=digest(dest)))
                    repeated.append(rec)
        summary=root/f'checks/repeat_{case}.json'
        save(summary,dict(status='PASS',spec=spec,differences=0,padding_gpus=list(range(8)),waves=repeated,excluded_from_formal=64))
        proof=root/f'checks/restart_{case}.json'
        save(proof,dict(status='PASS',case=case,stage='repeatA',preserved=restart[:4],resumed=restart[4:],
                recovered=4,new=4,overwritten=0,protocol_sha256=static['protocol_sha256'],full_repeats=2,
                excluded_from_formal=64,repeat_sha256=digest(summary)))
        run=dict(wall_s=3600.+c,full_elapsed_s=3620.+c,peak_GiB=11.,episodes=2000,waves=500,attempts=[formal],
                 episodes_per_hour=7200000/(3600.+c),episodes_sha256=digest(path/'episodes.jsonl'),**spec)
        if m=='C3':
            old_case.mkdir(parents=True)
            with (path/'episodes.jsonl').open() as x,(old_case/'episodes.jsonl').open('w') as y:
                for line in x:print(json.dumps(dict(json.loads(line),**old_spec)),file=y)
            old_sha[previous]=digest(old_case/'episodes.jsonl')
            save(old_case/'run.json',dict(run,**old_spec,episodes_sha256=old_sha[previous]))
            candidate=root/f'checks/candidate_{case}.json'
            reuse=root/f'checks/reuse_{case}.json'
            save(candidate,dict(status='PASS',source_case=previous,episode_count=2000,episode_sha256=old_sha[previous],
                                run_sha256=digest(old_case/'run.json')))
            save(reuse,dict(case=case,source_case=previous,spec=spec,reused=reused,candidate_sha256=digest(candidate),
                            repeat_sha256=digest(summary),compared_to_history=32,diagnostics=[] if reused else ['synthetic']))
            if reused:run.update(source_case=previous,episodes_sha256_source=old_sha[previous],reuse_evidence_sha256=digest(reuse))
        run.update(reused=reused)
        save(path/'run.json',run)
        cases[case]=dict(reused=reused,run_sha256=digest(path/'run.json'),restart_sha256=digest(proof),
                         repeat_sha256=digest(summary),episodes_sha256=run['episodes_sha256'])
    save(old/'checks/final_validation.json',dict(status='PASS',episodes_sha256=old_sha))
    for model in weights:
        save(root/f'checks/G4_{model}.json',dict(status='PASS',model=model,real_selfcheck_per_seed=64,excluded_from_formal=128,
             adapter_sha256=adapter,cases={k:v for k,v in cases.items() if k.startswith(model)},**static))
    save(root/'checks/G4.json',dict(status='PASS',models={k:digest(root/f'checks/G4_{k}.json') for k in weights},**static))
    save(root/'checks/engineering.json',dict(status='PASS',gpu_hours=11.,wall_s=4950.,train_step=13020))
    (root/'review').mkdir()
    (root/'runtime').mkdir()
    (root/'review/engineering.md').write_text('SYNTHETIC SELFTEST ONLY')


def run():
    started=time.monotonic()
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    rejected=[]
    def reject(label,call):
        try:call()
        except (AssertionError,ValueError,KeyError):
            rejected.append(label)
            return
        raise RuntimeError('adversarial synthetic fixture accepted '+label)
    with tempfile.TemporaryDirectory(dir=OUT/'runtime',prefix='analysis10_test_') as tmp:
        tree=Path(tmp)
        root=tree/'R10'
        old=tree/'R09'
        create(root,old)
        file=root/'results/C6_42/episodes.jsonl'
        header=file.parent/'run.json'
        original=file.read_text()
        lines=original.splitlines(keepends=True)
        def simulate(content):
            file.write_text(content)
            save(header,dict(read(header),episodes_sha256=digest(file)))
        base=tree/'base.pt'
        base.write_text('TEST_ONLY')
        with patch.object(b,'R09',old),patch.object(b,'BASE',base),patch.object(b,'BASE_SHA',digest(base)):
            row=json.loads(lines[0])
            row['initial_state'][0]+=1
            row['initial_state_sha256']=binary_hash(row['initial_state'],'<f8')
            for label,payload in [('missing',lines[1:]),('duplicate',lines+lines[:1]),('state',[json.dumps(row)+'\n']+lines[1:])]:
                simulate(''.join(payload))
                reject(label,lambda:a.generate(root,True))
            simulate(original)
            for pending in (True,False):
                a.generate(root,pending)
                b.verify(root,pending)
                final=report.publish(root,pending)
                assert final['status']==('PENDING_B1' if pending else 'PASS') and final['precise_b1_pending']
                text=(root/'RETURN.md').read_text()
                assert final['new_episodes']==6000 and 'SYNTHETIC SELFTEST' in text and ('首版报告' in text)==pending
                assert '95%' in text and 'C6−C3' in text and 'Long 2/4/6/8' in text and '10,000' in text
                assert '64 对轨迹' in text and '8 波 × 4 槽' in text and '保留 C3 作参照' in text and ('同卡共享' in text)!=pending
            assert len(list((root/'review').glob('RETURN_*.md')))==1
            cost=root/'results/b1.json'
            snapshot=read(cost)
            snapshot['exclusive']=True
            save(cost,snapshot)
            a.generate(root)
            reject('exclusive_conflict',lambda:b.verify(root))
            snapshot['occupancy_samples']=[dict(pids=[snapshot['process']],exclusive=True)]
            save(cost,snapshot)
            a.generate(root)
            b.verify(root)
            final=report.publish(root)
            assert final['exclusive_b1'] is True and not final['precise_b1_pending'] and '同卡独占' in (root/'RETURN.md').read_text()
            assert len(list((root/'review').glob('RETURN_*.md')))==2
            rec=root/'checks/restart_C3_42.json'
            saved=rec.read_bytes()
            forged=read(rec)
            forged['preserved'][0]['manager']=forged['resumed'][0]['manager']
            save(rec,forged)
            reject('restart',lambda:b.verify(root))
            rec.write_bytes(saved)
            row=json.loads(lines[0])
            row['commands'][0][0]=.25
            simulate(json.dumps(row)+'\n'+''.join(lines[1:]))
            reject('command',lambda:b.verify(root))
            simulate(original)
            with (root/'results/paired.csv').open() as f:
                metrics=list(csv.DictReader(f))
            metrics[0]['W']='999'
            reject('wins',lambda:b.compare_table(root,'paired',metrics,['noise_seed','comparison','scope']))
            metrics_path=root/'results/paired.csv'
            metrics_path.write_text(metrics_path.read_text()+'\n')
            reject('publish',lambda:report.publish(root))
            assert b.mcnemar(0,0)==1. and b.mcnemar(7,1)==.0703125
    assert not tree.exists()
    clean=dict(status='PASS',synthetic_only=True,source_sha256=digest(__file__),temporary_removed=True,
        files={k:digest(OUT/f'src/{k}.py') for k in ('stats10','verify10','report10')},rejected=rejected,
        pending_b1=True,shared_b1=True,exclusive_b1=True,historical_reuse=True,fresh_c3=True,elapsed_s=time.monotonic()-started)
    save(OUT/'checks/stats_selftest.json',clean)
    print('CPU-only synthetic integration and adversarial tests PASS',clean)


if __name__=='__main__':run()
