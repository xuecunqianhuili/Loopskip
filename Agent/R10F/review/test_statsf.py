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
import statsf as a
import verifyf as b
import reportf as report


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
        # Historical score guards apply only to the the synthetic C3 fixtures. F5 exercises opposite directions.
        ok=(i*313+13*c)%2000 >= (60,54,65,60,42,57,51,65)[c] and not (c==5 and key[:2]==(a.SUITES[0],0))
        n=(10+j*6+i%4) if ok else b.LIMIT[item['suite']]
        nr=(n+7)//8
        cmds=[[.5*((h+c)%4),0,0,0,0,0,(-1)**(h//9)] for h in range(nr*8)]
        plans=[cmds[k:k+8] for k in range(0,nr*8,8)]
        state=[j,wi,42]
        frame=canonical(key) if wi else hashlib.sha256(bytes([j,j])).hexdigest()
        rows.append(dict(**spec,**item,**top[w['worker']],wave=wi,success=ok,steps=n,
            wall_s=8.,terminal='success' if ok else 'timeout',
            requests=nr,plans=plans,plan_sha256=[binary_hash(p) for p in plans],
            raw_plan_sha256=[canonical('raw')]*nr,commands=cmds[:n],action_sha256=binary_hash(cmds[:n]),
            request_ms=[1.+.22*j+x for x in range(nr)],batch_ms=[.25+x for x in range(nr)],
            initial_state=state,initial_state_sha256=binary_hash(state,'<f8'),first_frame_sha256=frame,
            rgb_sha256=[frame]*nr))
    for row in rows:
        row['active_slots']=[[r['slot'] for r in rows if r['requests']>j] for j in range(row['requests'])]
        ts=1000000000+wi*15000000000+j*1000
        starts=[ts+1000+j*90000000 for j in range(row['requests'])]
        ends=[a1+round(t*1.e6) for a1,t in zip(starts,row['request_ms'])]
        last=ends[-1]+1200000
        row.update(call_trace=[b.TRACE]*len(starts),start_ns=ts,end_ns=last,episode_s=(last-ts)/1.e9,
                   planning_s=sum(row['request_ms'])/1.e3,request_start_ns=starts,request_end_ns=ends)
    return rows


def create(root,old,ctrl):
    plan=read(OUT/'plans/waves.json')
    p=plan['protocol']
    top,waves,repeat=p['topology'],p['waves'],p['repeat']
    static={k:v for k,v in plan.items() if k!='protocol'}
    config=read(OUT/'plans/evalf.json')
    paths=['plans/design.json','checks/eval_tasks.json','src/statsf.py','src/verifyf.py','src/reportf.py','plans/waves.json']
    paths.extend('src/'+k+'.py' for k in p['code'])
    paths.extend(config['code'])
    for name in paths:
        dest=root/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(OUT/name,dest)
    (old/'plans').mkdir(parents=True)
    shutil.copyfile(root/'plans/waves.json',old/'plans/waves.json')
    weights={}
    model_paths={m:old/f'weights/{m[0]}_ep3_merged.pt' if m.endswith('3') else root/f'weights/{m}_ep5_merged.pt' for m in b.MODELS}
    (ctrl/'plans').mkdir(parents=True)
    shutil.copyfile(root/'plans/waves.json',ctrl/'plans/waves.json')
    for m,path in model_paths.items():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(('SYNTHETIC_'+m).encode())
        weights[m]=digest(path)
        check=old/f'checkpoints/{m[0]}/step_06510.pt' if m.endswith('3') else (ctrl if m=='C5' else root)/'checkpoints/step_10850.pt'
        check.parent.mkdir(exist_ok=True,parents=True)
        check.write_bytes(('SYNTHETIC_TRAIN_'+m).encode())
        mat=root/f'checks/deploy_{m}_matrices.json'
        step=6510 if m.endswith('3') else 10850
        save(path.with_suffix('.json'),dict(sha256=weights[m],step=step))
        save(mat,dict(tag=m,status='PASS',sha256=weights[m],step=step,base=b.BASE_SHA,checkpoint_sha256=digest(check),
            checkpoint=str(check),path=str(path),source_arm=m[0],online_distinct=True,stats_sha256=b.OFFICIAL_STATS_SHA,
            ema_tensors_compared=48,unchanged=973,independent_ema=str(check),independent_ema_sha256=digest(check),
            matrices={f'blocks.{i}.self_attn.{k}.weight':0 for i in range(3,9) for k in 'qkvo'}))
        record=dict(status='PASS',sha256=weights[m],step=step,online_distinct=True,bitwise=True,same_device=True,
                    changed=24,checkpoint_sha256=digest(check),matrix_audit=digest(mat),clean_native_state_verified=True,
                    denied_labels=True,K=4,N=5,horizon=8,E=8,d=.2,active=[4,3,1],batch=4,disabled_vs_removed_identical=True)
        save(root/f'checks/merge_{m}.json',record)
        if m.endswith('3'):
            save(old/f'checks/merge_{m[0]}.json',record)
        if m=='C5':
            save(root/'checks/C5_lineage.json',dict(status='PASS',checkpoint_sha256=digest(check),deployed=weights[m],
                 updates_checked=4340,valid=555426,source_sha256=digest(old/'checkpoints/C/step_06510.pt')))
    config.update(models={k:str(v) for k,v in model_paths.items()},C3_sha256=weights['C3'],F3_sha256=weights['F3'])
    save(root/'plans/evalf.json',config)
    adapter=config['adapter_sha256']
    images=np.arange(4,dtype=np.uint8).reshape(4,1)
    np.savez(root/'checks/b1_inputs.npz',agentview=images,wrist=images)
    b1=dict(gpu=0,uuid=top[0]['uuid'],observations_sha256=digest(root/'checks/b1_inputs.npz'),exclusive=False,
            process=7000,occupancy_samples=[],pairs=b.ABBA,blocks=[],sequence='F3_42 repeatA wave 0 slots 0..3 cyclic',status='PASS',seed=42,
            cuda_graph=False,units='ms',**static,models={})
    def monitor(label):
        b1['occupancy_samples'].append(dict(label=label,pids=[7000,77],exclusive=False,gpu_util=85,sm_MHz=1040,
            memory_MHz=1512,loadavg=[.3,1.,1.],n_cpu=8,cpu_ticks=[1000,100],involuntary_switches=40,cpu_psi=None))
    for i,pair in enumerate(b.ABBA):
        for m in pair[:2]:
            monitor('prewarm_'+m)
        for cycle in range(5):
            for j,m in enumerate(pair):
                first=cycle*20+10*(j>=2)
                monitor(f'pair_{i}_cycle_{cycle}_block_{j}')
                b1['blocks'].append(dict(model=m,pair=i,block=j,cycle=cycle,first_index=first,iterations=10,
                               slots=[v%4 for v in range(first,first+10)]))
        monitor('post_pair_'+str(i))
    for m in weights:
        b1['models'][m]=dict(model_sha256=weights[m],warmup=20,iterations=100,command_sha256=[canonical(m)]*100,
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
        reused=case in ('F3_42','C3_42','C3_43')
        previous=m[0]+'_'+sd
        old_case=old/'results'/previous
        old_spec=dict(spec,case=previous,model=m[0])
        jobs={}
        for num,(stage,wis) in enumerate([('formal',range(500)),('repeatA',repeat[:4]),('repeatA',repeat[4:]),('repeatB',repeat)]):
            prior=reused and stage=='formal'
            folder=old if prior else root
            key=previous if prior else case
            at=str(1000+c*10+num)
            pid=2000+int(at)
            log=f'logs/eval/{key}/{stage}/{at}/execution.json'
            worker='src/worker09.py' if prior else 'src/workerf.py'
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
                full=synthetic_rows(c,spec,top,w)
                for stage in (['formal','repeatA','repeatB'] if wi in repeat else ['formal']):
                    prior=reused and stage=='formal'
                    job=jobs[stage,wi]
                    key=previous if prior else case
                    gpu=w['gpu']
                    ev=(old if prior else root)/f"logs/eval/{key}/{stage}/{job['attempt']}/gpu{gpu}_events.jsonl"
                    with ev.open('a') as stream:
                        for j in range(max(r['requests'] for r in full)):
                            active=[r for r in full if r['requests']>j]
                            item=dict(pid=job['worker_pid'],phase='dispatched',wave=wi,plan=j,active=[r['slot'] for r in active],
                                      hashes=[r['plan_sha256'][j] for r in active])
                            if not prior:item.update(batch_ms=active[0]['batch_ms'][j],call_trace=b.TRACE)
                            print(json.dumps(item),file=stream)
                rows=[{k:v for k,v in r.items() if k not in (b.TIMING|{'call_trace'})-{'request_ms','batch_ms','wall_s'}} for r in full] if reused else full
                for row in rows:print(json.dumps(row,separators=(',',':')),file=out)
                entry=dict(rows=rows,sha256=canonical(rows),execution=jobs['formal',wi],peak_GiB=11.)
                compact(root/f'recordings/{case}/wave_{wi:03d}.json',entry)
                if wi in repeat:
                    rec=dict(wave=wi,gpu=w['gpu'],files=[],attempts=[],workers=[],
                             sha256=canonical([{k:v for k,v in r.items() if k not in b.TIMING} for r in full]))
                    for stage in ('repeatA','repeatB'):
                        job=jobs[stage,wi]
                        dest=root/f'checks/repeat/{case}/{stage}/wave_{wi:03d}.json'
                        compact(dest,dict(entry,rows=full,sha256=canonical(full),execution=job))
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
        if m.endswith('3'):
            old_case.mkdir(parents=True)
            with (path/'episodes.jsonl').open() as x,(old_case/'episodes.jsonl').open('w') as y:
                for line in x:print(json.dumps(dict(json.loads(line),**old_spec)),file=y)
            old_sha[previous]=digest(old_case/'episodes.jsonl')
            save(old_case/'run.json',dict(run,**old_spec,episodes_sha256=old_sha[previous]))
            candidate=root/f'checks/candidate_{case}.json'
            reuse=root/f'checks/reuse_{case}.json'
            with (path/'episodes.jsonl').open() as stream:
                pairs=[json.loads(line) for line in stream]
            save(candidate,dict(success=sum(r['success'] for r in pairs),
                                long_success=sum(r['success'] for r in pairs if r['suite']==a.SUITES[-1]),status='PASS',source_case=previous,episode_count=2000,episode_sha256=old_sha[previous],
                                run_sha256=digest(old_case/'run.json')))
            save(reuse,dict(case=case,source_case=previous,spec=spec,reused=reused,candidate_sha256=digest(candidate),
                            repeat_sha256=digest(summary),compared_to_history=32,diagnostics=[] if reused else ['synthetic']))
            if reused:run.update(source_case=previous,episodes_sha256_source=old_sha[previous],reuse_evidence_sha256=digest(reuse))
        run.update(reused=reused,net_execution_s=run['wall_s'],interruption_s=20.)
        save(path/'run.json',run)
        cases[case]=dict(selfcheck_execution_s=3.*(3600.+c),reused=reused,run_sha256=digest(path/'run.json'),restart_sha256=digest(proof),
                         repeat_sha256=digest(summary),episodes_sha256=run['episodes_sha256'])
    save(old/'checks/final_validation.json',dict(status='PASS',episodes_sha256=old_sha))
    for model in cases:
        save(root/f'checks/G4_{model}.json',dict(status='PASS',model=model.split('_')[0],real_selfcheck_per_seed=64,excluded_from_formal=64,
             adapter_sha256=adapter,cases={k:v for k,v in cases.items() if k.startswith(model)},**static))
    save(root/'checks/G4.json',dict(status='PASS',cases={k:digest(root/f'checks/G4_{k}.json') for k in cases},**static))
    save(root/'checks/engineering.json',dict(status='PASS',gpu_hours=11.,wall_s=4950.,train_step=10850,c5_wall_s=4670.,c5_gpu_hours=10.3,total_f5_gpu_hours=28.,total_c5_gpu_hours=26.))
    save(root/'checks/durations.json',dict(resource_wait_s=80.,train_interruption_s=2.,eval_interruption_s=120.,
        g3_s=40.,train_wall_s=4952.,train_execute_s=4950.))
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
    with tempfile.TemporaryDirectory(dir=OUT/'runtime',prefix='analysisf_test_') as tmp:
        tree=Path(tmp)
        root=tree/'R10F'
        ctrl=tree/'R10'
        old=tree/'R09'

        base=tree/'base.pt'
        base.write_text('TEST_ONLY')
        with patch.object(b,'R09',old),patch.object(b,'R10',ctrl),patch.object(b,'BASE',base),patch.object(b,'BASE_SHA',digest(base)):
            create(root,old,ctrl)
            from fixture_dynamicf import migrate,make_time_receipts
            migrate(root)
            make_time_receipts(root)
            import durationsf
            ledger=read(root/'checks/durations.json')
            reject('transfer duration',lambda:b.audit_durations(root,dict(ledger,transfer_s=88.)))
            reject('resource wait',lambda:b.audit_durations(root,dict(ledger,resource_wait_s=999.)))
            failure=b.audit_failures(root,ledger)[0]
            assert len(failure)==1 and failure[0]['discarded_batches']==1
            assert failure[0]['resolution']=='recovered' and failure[0]['accepted_worker']=='4.1'
            event=root/failure[0]['events']
            journal=event.read_bytes()
            with event.open('a') as stream:
                print(json.dumps(dict(phase='committed',wave=0,pid=887766)),file=stream)
            reject('duplicate wave commit',lambda:b.audit_failures(root,ledger))
            event.write_bytes(journal)
            receipt=root/'logs/eval/F5_42/formal/1045/execution.json'
            raw=receipt.read_bytes()
            save(receipt,dict(read(receipt),queue_sha256=canonical('bad')))
            reject('queue signature',lambda:durationsf.estimate(root))
            receipt.write_bytes(raw)
            file=root/'results/F5_42/episodes.jsonl'
            header=file.parent/'run.json'
            original=file.read_text()
            lines=original.splitlines(keepends=True)
            def simulate(content):
                file.write_text(content)
                save(header,dict(read(header),episodes_sha256=digest(file)))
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
                assert final['transport']['formal']['F5_42']['migrated']==1
                assert final['transport']['repeat_migrated']==1 and final['transport']['transfer_gpus']==[4]
                text=(root/'RETURN.md').read_text()
                assert '60 分钟' in text and '按完整波次调度物理卡' in text
                assert final['new_episodes']==10000 and 'SYNTHETIC SELFTEST' in text and ('首版报告' in text)==pending
                assert '95%' in text and 'F5−C3' in text and 'Long 2/4/6/8' in text and '10,000' in text
                assert '8 波 × 4 槽' in text and ('同卡共享' in text)!=pending
            assert len(list((root/'review').glob('RETURN_*.md')))==1
            cost=root/'results/b1.json'
            snapshot=read(cost)
            snapshot['exclusive']=True
            save(cost,snapshot)
            a.generate(root)
            reject('exclusive_conflict',lambda:b.verify(root))
            for o in snapshot['occupancy_samples']:o.update(pids=[snapshot['process']],exclusive=True)
            save(cost,snapshot)
            a.generate(root)
            b.verify(root)
            final=report.publish(root)
            assert final['exclusive_b1'] is True and not final['precise_b1_pending'] and '同卡独占' in (root/'RETURN.md').read_text()
            assert len(list((root/'review').glob('RETURN_*.md')))==2
            plan=read(root/'plans/waves.json')['protocol']
            cache=lambda:dict(executable=plan['version']['executable'],adapter_sha256=read(root/'plans/evalf.json')['adapter_sha256'])
            wave=read(root/'recordings/F5_42/wave_000.json')
            worker=wave['execution']
            worker['physical']['egl']=7
            reject('actual EGL',lambda:b.check_worker(root,'F5_42','formal',worker,0,cache()))
            worker['physical']['egl']=4
            worker['physical']['uuid']='wrong'
            reject('actual UUID',lambda:b.check_worker(root,'F5_42','formal',worker,0,cache()))
            reject('actual mismatch',lambda:b.layout(wave))
            gate=root/'checks/transfer_gpu4.json'
            stored=gate.read_bytes()
            bad=read(gate)
            bad['files']['62']=canonical('wrong')
            save(gate,bad)
            reject('cross-device receipt',lambda:b.check_transfer(root,4,cache()))
            gate.write_bytes(stored)
            rec=root/'checks/restart_C3_42.json'
            saved=rec.read_bytes()
            forged=read(rec)
            forged['preserved'][0]['manager']=forged['resumed'][0]['manager']
            save(rec,forged)
            reject('restart',lambda:b.verify(root))
            rec.write_bytes(saved)
            row=json.loads(lines[0])
            row['call_trace'][0]['action_order'][0][0]=27
            reject('call trace',lambda:b.check_timing(row,False))
            row=json.loads(lines[0])
            row['episode_s']+=1.
            reject('clock',lambda:b.check_timing(row,False))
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
        files={k:digest(OUT/f'src/{k}.py') for k in ('statsf','verifyf','reportf','durationsf')},rejected=rejected,
        pending_b1=True,shared_b1=True,exclusive_b1=True,historical_reuse=True,fresh_f3=True,migrated=True,fixture_sha256=digest(OUT/'review/fixture_dynamicf.py'),elapsed_s=time.monotonic()-started)
    save(OUT/'checks/stats_selftestf.json',clean)
    print('CPU-only synthetic integration and adversarial tests PASS',clean)


if __name__=='__main__':run()
