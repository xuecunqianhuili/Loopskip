"""Export FP32 EMA adapters into independent blocks. Compare the actual two-matmul path too."""
import torch
from common import *
from model06 import load_model,counts,export
from step0 import compare,strict,sample,errors
from devices import now,require
from metrics06 import divergence,loopstats

def restore(tag,device='cuda'):
    is_second=tag=='P2'
    stage='P2' if is_second else 'P1'
    source=base() if is_second else 'P0'
    epoch=3 if tag=='ep3' else 6
    f=STORE/f'{stage}_ep{epoch}_ema.pt'
    sha=digest(f)
    assert sha==read(f.with_suffix('.json'))['sha256']
    ck=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    validate(ck)
    assert ck['stage']==stage and ck['step']==PER_EPOCH*epoch
    assert ck['source']==read(C/f'{source}_export.json')['sha256']
    net=load_model(source,device).adapters(stage).eval()
    assert set(ck['ema'])==set(net.params())
    with torch.no_grad():
        for n,p in net.params().items(): p.copy_(ck['ema'][n])
    return net,dict(ema_path=str(f),ema_sha256=sha,step=ck['step'],base_sha256=ck['source'],source_model=source)

@torch.no_grad()
def merge(tag):
    assert os.getenv('TMUX')
    require(int(os.environ['R06_GPU']));strict()
    assert read(C/'step0_parity.json')['status']=='PASS'
    if tag=='P2': assert read(C/'p2_gate.json')['status']=='PASS'
    k=2 if tag=='P2' else 1
    b,z=sample('cuda')
    net,source=restore(tag)
    note=dict(utc=now(),fp32=True,tf32=False,k=k,counts=counts(net),source=source,
              input='two fixed cached clean LIBERO observations, windows 0 and 1')
    if k==2:
        ref=load_model(base(),'cuda')
        locked=compare(ref,b,z,1)
        note['locked_before']=errors(locked,compare(net,b,z,1))
        assert max(note['locked_before'].values())==0
        note['stats']=loopstats(net)
        note['second_copy_bytes']=sum(p.numel()*p.element_size() for p in net.blocks_16_21_r2.parameters() if not p.requires_grad)
        del ref
    else: note['divergence']=divergence(net)
    # Unmerged, factorized path is exercised separately from temporary effective-weight evaluation.
    factored=compare(net,b,z,k)
    for m in net.loras().values(): m.materialize=True
    temporary=compare(net,b,z,k)
    net.merge()
    merged=compare(net,b,z,k)
    note['factorized_vs_merged']=errors(factored,merged)
    note['temporary_vs_merged']=errors(temporary,merged)
    if k==2:
        note['locked_after']=errors(locked,compare(net,b,z,1))
        assert max(note['locked_after'].values())==0
    path=C/f'merge_{tag}.json'
    save(path,note);print(note)
    assert max(note['temporary_vs_merged'].values())<1e-5
    assert max(note['factorized_vs_merged'].values())<1e-5
    manifest=export(net,tag,**source,kind='merged_ema',merge_pass=False)
    del net
    checked=load_model(tag,'cuda')
    note['serialization']=errors(merged,compare(checked,b,z,k))
    assert max(note['serialization'].values())==0
    if k==2:
        note['k1_reloaded']=errors(locked,compare(checked,b,z,1))
        assert max(note['k1_reloaded'].values())==0
    manifest.update(merge_pass=True)
    note.update(status='PASS',export=manifest)
    save(C/f'{tag}_export.json',manifest)
    save(path,note)
    print(now(),tag,'exported',manifest)

if __name__=='__main__':
    assert sys.argv[1] in ('ep3','ep6','P2')
    merge(sys.argv[1])
