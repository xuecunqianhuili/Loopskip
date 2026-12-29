"""Read-only verification of the number of real robotwin examples reaching the deployed LoRA."""
from pathlib import Path
import hashlib,json,numpy as np
assert __debug__
d=Path(__file__).resolve().parents[1]
def load(s):return json.loads((d/s).read_text())
def digest(path):return hashlib.sha256((d/path).read_bytes()).hexdigest()
schedule=load('plans/schedule.json')
idx=load('plans/index.json')
length=np.array(idx['lengths'],dtype=np.int64)
assert len(length)==27500 and (length>0).all() and idx['revision']==schedule['revision']
for fn,expected in schedule['sha256'].items():assert digest('plans/'+fn)==expected
key=schedule['sha256']['windows.npy']
w=np.load(d/'plans/windows.npy',mmap_mode='r')
assert w.shape==(10850,128)
ep=w['episode'].astype(np.int64)
t=w['t'].astype(np.int64)
assert np.all((0<=ep)&(ep<len(length))) and np.all((0<=t)&(t<length[ep]))
assert np.array_equal(w['future'],t+24<length[ep])
anchors=(np.cumsum(length)-length)[ep]+t
assert np.array_equal(anchors.ravel(),np.load(d/'plans/anchors.npy'))
n=future=i=0
with (d/'logs/updates.jsonl').open() as f:
    for i,line in enumerate(f,1):
        u=json.loads(line)
        assert u['global_step']==i and u['batch_plan']==key and u['n']==128 and u['positions']==128*i
        n+=u['n']
        future+=u['n_future']
assert future==w['future'].sum() and n==w.size and i==10850
end=load('checks/update_10850.json')
merge=load('checks/merge.json')
assert end['checkpoint']['sha256']==merge['checkpoint'] and merge['status']=='PASS' and merge['step']==i
s=load('run/eval_F.json')['sig']
manifest=load('plans/eval/'+s+'/manifest.json')['data']
assert manifest['model']['checkpoint_sha256']==merge['sha256']
fact=dict(batch=w.shape[1],covered_episodes=len(np.unique(ep)),deployed_sha256=merge['sha256'],epochs=n/int(length.sum()),future=future,positions=n,schedule=key,total_windows=int(length.sum()),training_checkpoint=merge['checkpoint'],training_step=i,unique=len(np.unique(anchors)))
assert fact==load('checks/coverage_10850_audit.json')
print(json.dumps(fact,indent=1))
