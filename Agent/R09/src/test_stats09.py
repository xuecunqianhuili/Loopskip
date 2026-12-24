"""Isolated CPU-only integration test. All fixtures are ephemeral under OUT/runtime."""
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from common import OUT, R05, BASE_SHA, OFFICIAL_STATS_SHA, COMMIT, read, save, digest, canonical
from protocol09 import build
import stats09 as a
import verify09 as b
import report09 as report


def binary_hash(value,dtype='<f4'):
    return hashlib.sha256(np.asarray(value,dtype=dtype).tobytes()).hexdigest()


def compact(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,separators=(',',':')))


def create(root):
    tasks = root/'checks/eval_tasks.json'
    tasks.parent.mkdir(exist_ok=True)
    shutil.copyfile(OUT/'checks/eval_tasks.json',tasks)
    top,waves,repeat=build([0,2,4,6])
    proto = dict(topology=top, waves=waves, repeat=repeat,H=8,E=8,K=4,N=5,d=.2,batch=4,env_seed=42,
                 gpu_graph=False,visual=30,action=150,action_dim=7,trials=50,amp='bf16',weights='fp32',
                 mujoco_offsamples=0,horizon_limits=b.LIMIT,settling=30,commit=COMMIT,normalization='min/max',
                 stats=OFFICIAL_STATS_SHA,tasks_sha256=digest(tasks),code={})
    static=dict(protocol_sha256=canonical(proto),topology_sha256=canonical(top))
    compact(root/'plans/waves.json',dict(protocol=proto,**static))
    weights = {'B0':BASE_SHA}
    for m in ('C','F'):
        p=root/f'weights/{m}_ep3_merged.pt'
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(('TEST_ONLY_'+m).encode())
        weights[m] = digest(p)
        save(root/f'checks/merge_{m}.json',dict(status='PASS',sha256=digest(p)))
    images = np.arange(4,dtype=np.uint8).reshape(4,1)
    np.savez(root/'checks/b1_inputs.npz',agentview=images,wrist=images)
    b1 = dict(gpu=0,uuid=top[0]['uuid'],observations_sha256=digest(root/'checks/b1_inputs.npz'),
              status='PASS',seed=42,cuda_graph=False,units='ms',**static,models={})
    for m in weights:
        b1['models'][m]=dict(model_sha256=weights[m],warmup=20,
                            **{field+'_ms':np.linspace(0.2,0.8,100).tolist() for field in a.B1_FIELDS})
    save(root/'results/b1.json',b1)
    for c,case in enumerate(b.CASES):
        path = root/'results'/case
        m,seed=case.split('_')
        spec=dict(case=case,model=m,noise_seed=int(seed),env_seed=42,model_sha256=weights[m],
                  noise_sha256=b.NOISE[int(seed)],**static)
        save(path/'spec.json',spec)

        save(root/f'checks/repeat_{case}.json',dict(status='PASS',spec=spec))
        with (path/'episodes.jsonl').open('w') as out:
            for w in waves:
                rows = []
                wi = w['wave']
                for item in w['slots']:
                    j = item['slot']
                    key = b.ident(item)
                    i = wi*4+j
                    status = ((i+c*7)%67 != 0 and (i+c*9)%257 != 2)
                    n = (10+j*6+i%4) if status else b.LIMIT[item['suite']]
                    nreq=(n+7)//8
                    cmds = [[0.5*((h+c)%4),0,0,0,0,0,(-1)**(h//9)] for h in range(nreq*8)]
                    plans=[cmds[k:k+8] for k in range(0,nreq*8,8)]
                    state = [j,wi,42]
                    frame = canonical(key) if wi else hashlib.sha256(bytes([j,j])).hexdigest()
                    r=dict(**spec, **item, **top[w['worker']], wave=wi, success=status,steps=n,
                           wall_s=5.,terminal='success' if status else 'timeout',
                           requests=nreq,plans=plans,plan_sha256=[binary_hash(p) for p in plans],
                           raw_plan_sha256=[canonical('raw')]*nreq,commands=cmds[:n],action_sha256=binary_hash(cmds[:n]),
                           request_ms=[.22*j+x for x in range(nreq)],batch_ms=[0.25+x for x in range(nreq)],
                           initial_state=state,initial_state_sha256=binary_hash(state,'<f8'),first_frame_sha256=frame,
                           rgb_sha256=[frame]*nreq)
                    rows.append(r)
                for row in rows:
                    row['active_slots']=[[r['slot'] for r in rows if r['requests']>j] for j in range(row['requests'])]
                    print(json.dumps(row,separators=(',',':')),file=out)
                execution=dict(signature=spec, worker_pid=w['gpu']+5000,topology=top[w['worker']])
                entry = dict(rows=rows,sha256=canonical(rows),execution=execution,peak_GiB=11.)
                compact(root/f'recordings/{case}/wave_{wi:03d}.json',entry)
                if wi in repeat:
                    for s in ('repeatA','repeatB'):
                        execution['worker_pid']+=100
                        execution['attempt']=s
                        execution['clients']=[execution['worker_pid']+5+j for j in range(4)]
                        compact(root/f'checks/repeat/{case}/{s}/wave_{wi:03d}.json',entry)

        attempt=f'logs/eval/{case}/formal/{1000+c}/execution.json'
        save(root/attempt,dict(case=case,stage='formal',elapsed=12000.+c))
        save(path/'run.json',dict(wall_s=12000.+c,peak_GiB=11.,episodes=2000,waves=500,attempts=[attempt],
                                  episodes_per_hour=7200000/(12000.+c),episodes_sha256=digest(path/'episodes.jsonl'),**spec))
    save(root/'checks/engineering.json',dict(status='PASS',gpu_hours={'C':10.,'F':11.}))
    (root/'review').mkdir()
    (root/'runtime').mkdir()
    (root/'review/engineering.md').write_text('SYNTHETIC SELFTEST')


def reject(call):
    try:
        call()
    except (AssertionError,ValueError,KeyError):
        return
    raise RuntimeError('adversarial fixture accepted')


def fixture_history(root, drift):
    audit=read(OUT/'checks/r08_eval_audit.json')
    save(root/'checks/r08_eval_audit.json',audit)
    plan=read(root/'plans/waves.json')
    details=[]
    old={}
    changes={}
    with (root/'results/B0_42/episodes.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            k=b.ident(r)
            orig={n:r[n] for n in b.HIST_FIELDS}
            orig.update(gpu=r['gpu'],slot=(r['slot']+1)%4)
            diff={}
            diagnosis=None
            if drift and not old:
                orig['action_sha256']=canonical('different action')
                diff['action_sha256']=dict(r08=orig['action_sha256'],r09=r['action_sha256'])
                diagnosis=dict(first_changed_event='command',initial_state_equal=True)
                changes[k[0]]=1
            details.append(dict(suite=k[0],task_id=k[1],episode=k[2],assignment_r08=[orig['gpu'],orig['slot']],
                                assignment_r09=[r['gpu'],r['slot']],differences=diff,diagnosis=diagnosis))
            old[k]=orig
    hist=dict(episodes=2000,status='PASS',historical=audit,current_protocol=plan['protocol_sha256'],
              mode='NEW_BASELINE' if drift else 'EXACT',details=details,
              changed_episodes=int(drift),changed_by_suite=changes,trajectory_diagnosis={'command':1} if drift else {},
              differences={'action_sha256':1} if drift else {},identical_protocol=False,
              assignment_changes=dict(changed_gpu=0,changed_slot=2000,changed_either=2000),
              rebase_checks=dict(schedule_changed=True,initial_states_equal=True,first_frames_equal=True,repeat_verified=True))
    save(root/'checks/history_42.json',hist)
    if drift:
        with patch.object(b,'historical_reference',return_value=(old,0)):
            reject(lambda:b.verify_history(root,plan))
        with patch.object(b,'historical_reference',return_value=(old,10047)):
            reject(lambda:b.verify_history(root,dict(plan,protocol_sha256=audit['r08_protocol'])))
            for key in ('initial_state_sha256','first_frame_sha256'):
                row=old[next(iter(old))]
                saved=row[key]
                row[key]=canonical('corruption')
                reject(lambda:b.verify_history(root,plan))
                row[key]=saved
            hist['rebase_checks']['repeat_verified']=False
            save(root/'checks/history_42.json',hist)
            reject(lambda:b.verify_history(root,plan))
            hist['rebase_checks']['repeat_verified']=True
            save(root/'checks/history_42.json',hist)
    return old


def run():
    with tempfile.TemporaryDirectory(dir=OUT/'runtime',prefix='statistics_fixture_') as tmp:
        root=Path(tmp)
        create(root)
        file=root/'results/B0_42/episodes.jsonl'
        original=file.read_text()
        lines=original.splitlines(keepends=True)
        gen = lambda:a.generate(root)
        file.write_text(''.join(lines[1:]))
        reject(gen)
        file.write_text(original+lines[0])
        reject(gen)
        r=json.loads(lines[0])
        r['initial_state'][0]+=1
        r['initial_state_sha256']=binary_hash(r['initial_state'],'<f8')
        file.write_text(json.dumps(r)+'\n'+''.join(lines[1:]))
        reject(gen)
        file.write_text(original)
        prior,mixed=b.historical_reference(read(OUT/'checks/r08_eval_audit.json'))
        print('R08 historical reference replay',len(prior),mixed)
        for pending in (True,False):
            a.generate(root,pending)
            lookup=fixture_history(root,drift=not pending)
            with patch.object(b,'historical_reference',return_value=(lookup,mixed)):
                b.verify(root,pending)
            summary=report.report(root,pending,read(root/'checks/stats_validation.json'),read(root/'checks/engineering.json'))
            assert 'SYNTHETIC SELFTEST' in summary and ('阶段报告' in summary)==pending
            assert '95%' in summary and 'F−C' in summary and 'Long 2/4/6/8' in summary
            assert '10,000' in summary
            assert ('可比字段一致' in summary)==pending and ('新基准' in summary)!=pending
        r=json.loads(lines[0])
        r['commands'][0][0]=0.25
        file.write_text(json.dumps(r)+'\n'+''.join(lines[1:]))
        reject(lambda:b.verify(root))
        file.write_text(original)
        import csv
        with (root/'results/paired.csv').open() as f:
            metrics=list(csv.DictReader(f))
        metrics[0]['W']='999'
        reject(lambda:b.compare_table(root,'paired',metrics,['noise_seed','comparison','scope']))
        assert b.mcnemar(0,0)==1. and b.mcnemar(7,1)==.0703125
        print('Adversarial tests PASS. No official result files written.')


if __name__=='__main__':
    run()
