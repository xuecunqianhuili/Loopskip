"""Read-only reconstruction of mother control streams, raw observations and physics hashes.

Run in Agent/R20 after sourcing env.sh. No test scenes are opened.
"""
import base64,hashlib,itertools,json,sys
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parents[1]
C=D/'collection'
parts={'left':'left_arm','right':'right_arm','left_gripper':'left_hand',
       'right_gripper':'right_hand','torso':'waist'}
def sha(b):return hashlib.sha256(b).hexdigest()
def sig(obj):return sha(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def read(p):
    doc=json.loads(p.read_bytes())
    if sig(doc['data'])!=doc['sha256']:raise ValueError('signature '+str(p))
    return doc['data']
def check(ok,what):
    if not ok:raise ValueError(what)
def verify(p):
    d=read(p)
    check(d['stage']=='mother' and d['split'] in ('engineering','train','dev'),'scope')
    t=read(C/'traces'/(d['sim_trace']+'.json'))
    check(sig(t)==d['sim_trace'] and t['poses']['0']['initial_id']==d['initial']['initial_id'],'replay trace')
    check(t['steps']==d['steps']==len(d['commands'])==720 and d['queries']==len(d['plans'])==60,'horizon')
    f=C/'archive'/(d['archive']+'.npz')
    check(sha(f.read_bytes())==d['archive'],'mother hash')
    with np.load(f,allow_pickle=False) as z:
        states=json.loads(z['rebuild'].tobytes())
        cmd={k[4:]:z[k] for k in z if k.startswith('cmd/')}
        obs={k[4:]:z[k] for k in z if k.startswith('obs/')}
    check(len(states)==60 and len(cmd)==5 and len(obs)==7,'coverage')
    control_slices=d['initial']['control_slices']
    check(sorted(k for i,j in control_slices.values() for k in range(i,j))==list(range(29)),'slices')
    prior=False
    for i,(plan,b) in enumerate(zip(d['plans'],states,strict=True)):
        w=plan['witness'];begin=12*i
        fields={k:[v[i].dtype.str,list(v[i].shape),sha(v[i].tobytes())] for k,v in obs.items()}
        check(sig(fields)==plan['raw_sha256'],'observation')
        check(t['plans'][i]==fields['video.ego_view'][-1],'camera')
        check(sha(base64.b64decode(b['integration_f64']))==w['phys'],'MuJoCo state')
        recent=t['controls'][max(0,begin-12):begin]
        check(w['recent']==sig(recent) and b['recent_rewards']==[x['reward_hex'] for x in recent],'recent controls')
        check(w['remaining']==720-begin and w['clock'][0]==begin and w['prefix_success']==prior,'witness')
        check(plan['noise']==d['plans'][0]['noise'] and plan['route']==0 and not plan['replay'],'P42')
        commands=np.zeros((12,29),np.float64)
        for part,(lo,hi) in control_slices.items():
            name='action.'+parts[part]
            a=cmd[name][i]
            check(a.shape==(1,12,hi-lo) and a.dtype==np.float32 and np.isfinite(a).all() and
                  sha(a.tobytes())==plan['action'][name]['sha256'],'action')
            commands[:,lo:hi]=a[0]
        actual=[sha(a.tobytes()) for a in commands]
        steps=t['controls'][begin:begin+12]
        check(actual==d['commands'][begin:begin+12]==[x['command'] for x in steps],'command')
        prior|=any(float.fromhex(v['reward_hex'])>0 for v in steps)
    check(prior==t['success']==d['success'],'cumulative success')
    return d

def compare(p,m,stage,j):
    branch=read(p)
    a=m['anchors'][j]
    check(branch['stage']==stage and branch['anchor']==a and branch['root_key']==m['root_key'] and
          branch['prefix_success']==m['plans'][a]['witness']['prefix_success'],'anchor')
    check(branch['steps']==720 and branch['queries']==60-a and len(branch['plans'])==60,'budget')
    for i,plan in enumerate(branch['plans']):
        if i<=a or stage=='null':
            check(all(plan[k]==m['plans'][i][k] for k in ('raw_sha256','noise','image','state','witness')),'prefix parity')
        check(plan['replay']==(i<a),'replay mask')
        route=0 if i!=a or stage=='null' else 1 if stage=='123' else plan['u']
        check(plan['route']==route,'intervention')
    n=720 if stage=='null' else 12*a
    check(m['commands'][:n]==branch['commands'][:n] and branch['verified_controls']==n,'replay command')
    tr0=read(C/'traces'/(m['sim_trace']+'.json'));tr=read(C/'traces'/(branch['sim_trace']+'.json'))
    check(tr0['controls'][:n]==tr['controls'][:n],'replay trace mismatch')
    check(branch['success']==any(float.fromhex(v['reward_hex'])>0 for v in tr['controls']),'branch cumulative success')
    if branch['prefix_success']:check(m['success'] and branch['success'],'lost prefix success')

def main():
    engineering='--engineering' in sys.argv
    partial='--partial' in sys.argv
    base=C/'engineering' if engineering else C
    trials=sorted((base/'mother').glob('*.json'))
    if not partial:check(len(trials)==(1 if engineering else 1536),'missing mother')
    total=0
    for i,p in enumerate(trials):
        data=verify(p)
        for kind,j in itertools.product(('null','u','123'),range(3)):
            q=base/kind/(p.stem+f'-{j}.json')
            if not q.exists():continue
            compare(q,data,kind,j)
            total+=1
        if (i+1)%48==0:print('verified',i+1,total,flush=True)
    if not partial and engineering:check(total==3,'missing engineering nulls')
    print('PARTIAL' if partial else 'PASS',len(trials),'mother archives',len(trials)*60,'boundaries',total,'branches')
if __name__=='__main__':main()
