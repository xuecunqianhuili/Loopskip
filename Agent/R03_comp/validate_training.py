"""Only read saved training tensors, without model inference or dataset resampling."""
import json,torch,collections,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
tr=R/'training'
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
s=read(tr/'split.json')
m=read(tr/'metrics.json')
a,b=map(set,[s['train_episodes'],s['valid_episodes']])
assert len(a)==1560 and len(b)==152 and not a&b and a|b==set(range(1712))
assert b==set(read(Path(s['origin']))['validation_episodes'])
assert len(s['anchors'])==len(set(s['anchors']))==s['train_windows']+s['valid_windows']
c={k:collections.Counter() for k in ('train','valid')}
pairs={k:collections.Counter() for k in c}
idx=0
hashes=[]
for file in sorted((tr/'features').glob('*.pt')):
    f=torch.load(file,weights_only=True,map_location='cpu')
    hashes.append(f'{digest(file)}  {file.relative_to(R)}')
    n=len(f['idx'])
    assert f['idx'].tolist()==s['anchors'][idx:idx+n]
    act=f['full']&(f['paths'][:,1]!=6)
    assert torch.equal(act,f['active']) and f['z'].shape==(n,32,7)
    assert f['orig'].shape==f['ref'].shape==(n,10,512)
    assert f['orig'].isfinite().all() and f['ref'].isfinite().all()
    assert not torch.any(f['ref'][~act]!=0)
    ok=act[:,None]&f['valid']
    assert torch.all(f['target'][:,:,6][ok].abs()==1)
    w=((f['at']-f['target']).square().mean(-1)<(f['aj']-f['target']).square().mean(-1))&ok
    for x in c:
        mask=(torch.arange(idx,idx+n)<s['train_windows'])==(x=='train')
        c[x].update(dict(windows=int(mask.sum()),eligible_windows=int(act[mask].sum()),
                          positions=int(f['valid'][mask].sum()),eligible_positions=int(ok[mask].sum()),teacher_preferred=int(w[mask].sum())))
        pairs[x].update('/'.join(map(str,p)) for p in f['paths'][mask].tolist())
    idx+=n
assert idx==len(s['anchors'])
for k,count in c.items():
    assert all(m[k][key]==v for key,v in count.items()) and pairs[k]==m[k]['paths']
bundle=torch.load(tr/'adapter.pt',map_location='cpu',weights_only=True)
assert bundle['epoch']==m['epochs']==12 and bundle['updates']==m['updates']==1212
assert digest(tr/'adapter.pt')==m['sha256']==read(R/'plans/comp.json')['adapter_sha256']
assert sum(v.numel() for k,v in bundle['state_dict'].items() if k!='scale')==m['parameters']
(tr/'features.sha256').write_text('\n'.join(hashes)+'\n')
print('Verified',len(hashes),c)
