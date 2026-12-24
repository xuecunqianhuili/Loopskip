"""Independent R09 F and C read-only preflight. A verified reference alone does not authorize reuse."""
import csv, datetime, itertools, json, math, hashlib, os, struct, time
from collections import Counter
from fractions import Fraction
from common import OUT, SUITES, read, digest, canonical, save
R09=OUT.parent/'R09'
def main():
    tic=time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    stamp=read(R09/'checks/final_validation.json')
    assert stamp['status']=='PASS' and stamp['episodes']==12000
    plan=read(OUT/'plans/waves.json')
    assert digest(OUT/'plans/waves.json')==digest(R09/'plans/waves.json')==digest(OUT.parent/'R10/plans/waves.json')
    assert canonical(plan['protocol'])==stamp['protocol_sha256']==plan['protocol_sha256']=='98321d9714caf2ab5d127208f51ca2ae8b85e8538780508295b9f10c08b3b08c'
    assert canonical(plan['protocol']['topology'])==stamp['topology_sha256']==plan['topology_sha256']=='ecccd54c56fb2326f085967d6cef73f278a0070aa2c33166aa2b69541a908b2b'
    expected=set(itertools.product(SUITES,range(10),range(50)))
    positions={}
    for wave in plan['protocol']['waves']:
        for slot in wave['slots']:
            k=slot['suite'],slot['task_id'],slot['episode']
            assert k not in positions
            positions[k]=(wave['gpu'],wave['worker'],wave['wave'],slot['slot'])
    assert positions.keys()==expected
    files={};scores={};states={};data={};weights={};stability={};comparison={}
    for model in ('F','C'):
        sha=digest(R09/f'weights/{model}_ep3_merged.pt')
        assert sha==stamp['weights'][model]==read(R09/f'checks/merge_{model}.json')['sha256']
        weights[model+'3']=sha
        for seed in (42,43):
            case=model+'_'+str(seed); alias=model+'3_'+str(seed)
            d=R09/'results'/case
            files[alias]=digest(d/'episodes.jsonl')
            assert files[alias]==stamp['episodes_sha256'][case]==read(d/'run.json')['episodes_sha256']
            spec=read(d/'spec.json')
            assert spec['noise_seed']==seed and spec['env_seed']==42 and spec['case']==case and spec['model']==model
            assert spec['model_sha256']==sha and spec['protocol_sha256']==stamp['protocol_sha256'] and spec['topology_sha256']==stamp['topology_sha256']
            results={}; progress=0; requests=0; wins=Counter()
            with (d/'episodes.jsonl').open() as f:
                for line in f:
                    row=json.loads(line)
                    assert all(row[key]==v for key,v in spec.items())
                    k=(row['suite'],row['task_id'],row['episode'])
                    assert k not in results
                    progress+=1
                    assert (row['gpu'],row['worker'],row['wave'],row['slot'])==positions[k]
                    raw=struct.pack('<'+str(len(row['initial_state']))+'d',*row['initial_state'])
                    anchor=(hashlib.sha256(raw).hexdigest(),row['rgb_sha256'][0],row['uuid'],row['egl'],row['pci'])
                    assert states.setdefault(k,anchor)==anchor
                    assert anchor[:2]==(row['initial_state_sha256'],row['first_frame_sha256'])
                    assert type(row['success']) is bool and row['terminal']==('success' if row['success'] else 'timeout')
                    assert len(row['commands'])==row['steps'] and row['requests']==(row['steps']+7)//8==len(row['plans'])==len(row['request_ms'])
                    commands=[cmd for chunk in row['plans'] for cmd in chunk][:row['steps']]
                    assert commands==row['commands']
                    payload=b''.join(struct.pack('<7f',*c) for c in commands)
                    assert hashlib.sha256(payload).hexdigest()==row['action_sha256']
                    requests+=row['requests']
                    results[k]=int(row['success'])
                    wins[k[0]]+=int(row['success'])
            assert results.keys()==expected and progress==2000
            scores[alias]=dict(success=sum(results.values()),suites=dict(wins),requests=requests,n=progress)
            data[model,seed]=results
            print(alias,scores[alias],flush=True)
        pairs=Counter((data[model,42][k],data[model,43][k]) for k in expected)
        cells=[pairs[k] for k in ((1,1),(1,0),(0,1),(0,0))]
        stability[model+'3']=dict(cells=cells,flips=cells[1]+cells[2],flip_pct=(cells[1]+cells[2])/20)
    for seed in (42,43):
        d=Counter((data['F',seed][k],data['C',seed][k]) for k in expected)
        w,l=d[1,0],d[0,1]
        p=min(1.,float(Fraction(2*sum(math.comb(w+l,i) for i in range(min(w,l)+1)),2**(w+l))))
        comparison[str(seed)]=dict(W=w,L=l,both_success=d[1,1],both_failure=d[0,0],net=w-l,p=p)
    assert stability['F3']['cells']==[1910,30,30,30] and stability['C3']['cells']==[1913,33,22,32]
    assert [(comparison[str(seed)]['W'],comparison[str(seed)]['L']) for seed in [42,43]]==[(25,31),(32,27)]
    assert [(scores[k]['success'],scores[k]['suites'][SUITES[-1]]) for k in ('F3_42','F3_43','C3_42','C3_43')]==[(1940,467),(1940,469),(1946,472),(1935,466)]
    print(stability,comparison,flush=True)
    save(OUT/'checks/stats_historyf.json',dict(status='PASS',scope='historical only, reuse requires independent real G4',
        seeds=[42,43],noise_stability=stability,comparison=comparison,scores=scores,weights=weights,episodes_sha256=files,
        episodes=8000,unique_keys=len(states),protocol_sha256=stamp['protocol_sha256'],topology_sha256=stamp['topology_sha256'],
        code_sha256=digest(__file__),elapsed_s=time.monotonic()-tic,beijing=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()))
if __name__=='__main__':main()
