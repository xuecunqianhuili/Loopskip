"""Read only JSON and CSV. Check individual formal waves before comparing any outcomes."""
from section2 import *
import math,re,numpy as np
FOLDERS={'P':'R14B','B':'R14C','S':'R16','R':'R17'}
PATHS=[[]]+[list(x) for x in itertools.combinations(range(1,7),3)]
SLOTS=[[list(range(3))+[b+2 for b in u]+list(range(21,30)),list(range(3))+[b+2 for b in range(1,7) if b not in u]+list(range(9,30))] for u in PATHS]
MASK=[''.join(map(str,u)) or 'P42' for u in PATHS]
FINGER=['env_seed','noise_seed','noise_sha256','slot','wave','first_frame_sha256','protocol_sha256','topology_sha256','model_sha256']
HASHES=['rgb_sha256','input_sha256','proprio_sha256','plan_sha256','raw_plan_sha256','normalized_sha256']
def rawsha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def classify(row):
    p,b,r=row['P'],row['B'],row['R']
    return ('A' if r else '00_fail') if p==b==0 else ('11_success' if r else 'D') if p==b else str(p)+str(b)
def first(u,v):
    return next((i for i,(a,b) in enumerate(itertools.zip_longest(u,v)) if a!=b),'NA')
def checked_wave(path,m,w,plan,spec,digest):
    data=path.read_bytes();assert hashlib.sha256(data).hexdigest()==digest,path
    x=json.loads(data);rows=x['rows']
    assert x['execution']['stage']=='formal' and x['execution']['signature']==spec and len(rows)==4
    assert canon(rows)==x['sha256'],path
    assert {z['slot'] for z in rows}==set(range(4))
    out={}
    for z in rows:
        k=basekey(z);q=z['requests'];n=z['steps'];s=z['slot']
        assert all(z[a]==b for a,b in spec.items()) and z['wave']==w
        assert all(z[j]==v for j,v in plan[s].items()),(m,k,w,s)
        assert k not in out and type(z['success'])==bool and z['terminal']==('success' if z['success'] else 'timeout')
        cap=700 if k[0]=='libero_10' else 400
        assert 0<n<=cap and (n==cap or z['success']) and (n+7)//8==q==len(z['call_trace'])==len(z['active_slots'])
        assert all(len(z[h])==q and all(re.fullmatch('[0-9a-f]{64}',t) for t in z[h]) for h in HASHES)
        assert z['rgb_sha256'][0]==z['first_frame_sha256'] and rawsha(np.asarray(z['initial_state'],'<f8'))==k[-1]
        commands=np.asarray(z['commands'],'<f4');plans=np.asarray(z['plans'],'<f4')
        assert commands.shape==(n,7) and plans.shape==(q,8,7) and np.isfinite(plans).all()
        assert rawsha(commands)==z['action_sha256'] and commands.tobytes()==plans.reshape(-1,7)[:n].tobytes()
        assert [rawsha(b) for b in plans]==z['plan_sha256']
        masks=[]
        for j,t in enumerate(z['call_trace']):
            active=sorted(zz['slot'] for zz in rows if j<zz['requests'])
            assert z['active_slots'][j]==active and s in active
            u=[v-2 for v in t['steps_slots'][0] if 3<=v<=8];idx=PATHS.index(u)
            assert t['steps_slots']==SLOTS[idx]
            if m in 'PB':assert idx==int(m=='B') and t['Kv']==4 and t['H']==t['E']==8 and t['batch']==4
            else:
                assert t['logical_calls']==42 and t['U']==u and t['last_depth']==len(t['steps_slots'][1])
                union=[sorted(set().union(*(zz['call_trace'][j]['steps_slots'][d] for zz in rows if zz['slot'] in active))) for d in range(2)]
                assert union==t['batch_slots'] and 42<=t['physical_calls']==sum(map(len,union))<=48
            if m=='R':
                assert all(math.isfinite(t[f]) for f in ('score','gate','gap')) and t['gap']>=0
                assert 1<=t['proposal']<=20 and t['accepted']==(t['gate']>0)==bool(idx)
                assert idx==(t['proposal'] if t['accepted'] else 0)
            masks.append(MASK[idx])
        z['_masks']=masks;out[k]=z
    return out

def main(verify):
    expected=prelim();index={tuple(z[k] for k in KEY):z for z in expected}
    hist=J(BASE/'checks/history.json');run=J(BASE/'plans/run.json')
    waveplan=J(BASE/'plans/waves.json')
    waves={r['wave']:{s['slot']:s for s in r['slots']} for r in waveplan['protocol']['waves']}
    assert len(waves)==500 and all(len(s)==4 for s in waves.values())
    ins={(x['suite'],int(x['task_id'])):x['instruction'] for x in C(BASE/'results/per_task_time.csv')}
    assert len(ins)==40 and all(ins.values())
    files={};dirs={};digests={};specs={};depl={}
    for m,runid in FOLDERS.items():
        b=Path('..',runid);name=METHODS[m]
        dirs[m]=b/'recordings'/(name if m in 'PB' else '')
        if m in 'PB':
            rel='results/'+name+'/spec.json';paths=[rel,'plans/frozen.json','plans/frozen.sha256']
            assert sha(b/paths[1])==(b/paths[2]).read_text().split()[0]
            frozen=J(b/paths[1]);assert frozen['signatures'][name]==J(b/rel)['signature_sha256']
            assert frozen['step']==10850 and J('../R14B/plans/frozen.json')['sha256']==J(b/rel)['model_sha256']
        else:
            rel='plans/eval.json';paths=[rel,'plans/deployment.json','weights/router.pt','plans/waves.json','checks/waves_audit.json','RETURN.md']
            if m=='R':paths+=['src/history17.py','src/report17.py','src/audit_pairs17.py','src/audit_waves17.py','plans/run.json','checks/acceptance.json','results/episodes.csv','results/requests.csv','results/per_task_time.csv','results/pairs_by_episode.csv','checks/history.json','checks/disjoint.json']
            signed=done(b)
            for f in paths:assert sha(b/f)==signed[f],f
            paths.append('DONE')
            depl[m]=J(b/'plans/deployment.json')
            assert depl[m]['paths']==PATHS and depl[m]['router_sha256']==signed['weights/router.pt']==J(b/rel)['router_sha256']
            assert not J(b/rel)['smoke'] and not J(b/'checks/waves_audit.json')['smoke']
        specs[m]=sp=J(b/rel)
        assert sp['case']==name and sp['signature_sha256']==canon({k:v for k,v in sp.items() if k!='signature_sha256'})
        assert sp['env_seed']==sp['noise_seed']==42 and sp['N']==2 and sp['d']==.5 and sp['action_blocks']==42 and sp['model']=='F5'
        assert all(sp[k]==waveplan[k] for k in ('protocol_sha256','topology_sha256'))
        if m!='R':
            assert canon(sp)==hist[name]['spec']
            digests[m]=hist[name]['raw'];paths.append('../R17/review/'+name+'.json')
        else:
            digests[m]=J(b/'checks/waves_audit.json')['per_wave_sha256'];assert sp==run['spec']['inference']
        if m=='S':assert digests[m]==J(b/'checks/waves_audit.json')['per_wave_sha256']
        assert set(digests[m])=={f'wave_{w:03d}.json' for w in range(500)}
        for f in paths:files[os.path.relpath(b/f)]=sha(b/f)
    assert depl['R']['predecessor']==depl['S']['signature'] and depl['S']['selector_sha256']==depl['R']['selector_sha256']
    seen={m:set() for m in METHODS};out=[];refs=[];checks=Counter()
    stats={m:Counter() for m in METHODS}
    for w in range(500):
        f=f'wave_{w:03d}.json'
        joint={}
        for m in METHODS:
            path=dirs[m]/f
            joint[m]=checked_wave(path,m,w,waves[w],specs[m],digests[m][f])
            for k,z in joint[m].items():
                assert k not in seen[m] and k in index,(m,w,k)
                seen[m].add(k);stats[m].update(episodes=1,success=int(z['success']),long=int(z['success'] and k[0]=='libero_10'),requests=z['requests'],splits=z['requests']-z['_masks'].count('P42'),steps=z['steps'])
        assert all(set(joint[m])==set(joint['R']) for m in METHODS),(w,[list(v) for v in joint.values()])
        for k,r in joint['R'].items():
            by={m:joint[m][k] for m in METHODS}
            for a in FINGER:assert len({zz[a] for zz in by.values()})==1,(k,a)
            for a in HASHES[:3]:assert len({zz[a][0] for zz in by.values()})==1,(k,a)
            row=dict(zip(KEY,k),**{m:int(z['success']) for m,z in by.items()})
            assert row==index[k],k
            group=classify(row);seq=r['_masks']
            row.update(group=group,requests=r['requests'],masks=' '.join(seq),steps=r['steps'],wave=w,slot=r['slot'],instruction=ins[k[:2]],terminal=r['terminal'],first_input_sha256=r['input_sha256'][0],first_proprio_sha256=r['proprio_sha256'][0],**{a:r[a] for a in FINGER if a not in ('slot','wave')})
            for m,name in METHODS.items():
                row['source_'+name]=str(dirs[m]/f);row['requests_'+name]=by[m]['requests'];row['steps_'+name]=by[m]['steps'];row['action_sha256_'+name]=by[m]['action_sha256']
            out.append(row)
            for m,name in [('P','P42'),('B','BS2-42')]:
                z=by[m];mask='P42' if m=='P' else '123'
                delta=next((i for i,u in enumerate(seq) if u!=mask),'NA')
                same=delta=='NA';checks[name+'_identical_masks']+=int(same)
                if same or group in ('A','D'):
                    cf=dict(zip(KEY,k),group=group,ref=name,R=row['R'],ref_success=row[m],same_masks=int(same),first_mask_difference=delta)
                    for a in HASHES:cf['first_'+a.removesuffix('_sha256')+'_difference']=first(r[a],z[a])
                    cf['first_command_step_difference']=first(r['commands'],z['commands'])
                    cf['same_terminal']=int(r['terminal']==z['terminal'] and r['steps']==z['steps'])
                    cf['same_path_outcome_conflict']=int(same and row[m]!=row['R'])
                    checks[name+'_conflicts']+=cf['same_path_outcome_conflict']
                    checks[name+'_identical_masks_and_commands']+=int(same and r['action_sha256']==z['action_sha256'])
                    if same or (group in ('A','D') and cf['first_plan_difference']!='NA'):
                        checks[name+'_unexpected_early_plan_diff']+=int(cf['first_plan_difference']!='NA' and (same or cf['first_plan_difference']<delta))
                    refs.append(cf)
        if (w+1)%100==0: print('raw four-way waves',w+1,flush=True)
    assert all(x==set(index) for x in seen.values())
    assert [(s['success'],s['long']) for s in stats.values()]==[(1938,476),(1941,474),(1941,476),(1944,476)]
    assert (stats['R']['requests'],stats['R']['splits'])==(40451,8489)
    out.sort(key=lambda z:tuple(z[a] for a in KEY))
    decompose([{a:z[a] for a in KEY+list(METHODS)} for z in out],True)
    dump(OUT/'episodes.csv',out,verify);dump(OUT/'first_differences.csv',refs,verify)
    audit=dict(task='R18A',formal=True,matched=len(out),wave_count=500,stats=stats,identical_paths=checks,unmatched=[],files=files,
        folders={m:str(d) for m,d in dirs.items()},per_wave_sha256=digests,specs=specs,run_sha256=run['signature'],deployment=depl['R']['signature'],
        selector_sha256=depl['R']['selector_sha256'],labels=METHODS,shared=FINGER+[a+'[0]' for a in HASHES[:3]],
        mapping={'init_state':'episode (0..49)','stabilized_state_hash':'initial_state_sha256, SHA256(FP64 little endian initial_state after 30 idle steps)','masks':'time order, (steps_slots[0] intersect [3..8]) minus 2 per slot, checked against U and 1..20 proposal_id when accepted','slot':'original fixed B4 index, one formal row only','R':'R17 success','S':'R16 success','P':'R14B P42 success','B':'R14C BS2-42 success','Long':'libero_10','source':'file relative to R18A, rows matched by full key and slot','adjacent':'../R17/src/report17.py 158,183,190,257-258 unequal neighboring executed U within each episode','first_differences':'0-based request or control (command) indices, NA=no difference, unequal lengths count at first missing index'})
    dump('checks/sources.json',audit,verify)
    print('source verification PASS',stats,dict(checks),flush=True)
if __name__=='__main__':main('--verify' in sys.argv)
