"""Read-only GR1 demo verifier. --record seals the optional CPU engineering receipt."""
import ast, av, json, hashlib, sys
from collections import defaultdict,Counter
import numpy as np
import pyarrow.parquet as pq
import torch
import demo as d
from loopedwam.data.windows import Windows
from loopedwam.data.text import DEFAULT_PROMPT
from loopedwam.data.normalizer import load_normalizers,MODES
from loopedwam.data.robocasa_gr1 import GR1_SELECT,GR1_GROUPS,GR1_FOLDERS
from experiments.robocasa_gr1.policy_server import GR1Policy
import policy13

def load_func(path,name):
    node=next(f for f in ast.parse(path.read_bytes()).body if isinstance(f,ast.FunctionDef) and f.name==name)
    env=dict(av=av,np=np,torch=torch)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env[name]

def verification():
    torch.set_num_threads(1)
    ds=d.dataset()
    assert MODES['robocasa_gr1']=='min/max'
    norms=load_normalizers(d.E/'dataset_stats.json',MODES['robocasa_gr1'])
    sequential=load_func(d.OFF/'scripts/precompute_latents.py','decode_all')
    vector=load_func(d.OFF/'scripts/prepare_data.py','vectors')
    assert d.groups==GR1_GROUPS and d.template==DEFAULT_PROMPT
    assert d.digest(d.META)=='7218deefff7de5626bf296414f37bfdfa1c48ec000982c229a4cc7bc433fce93'
    info=d.data(d.META)
    splits={r['episode']:r for r in map(json.loads,d.SPLIT.read_bytes().splitlines())}
    assert len({r['trajectory_sha256'] for r in splits.values()})==len(splits)==24000
    rows=d.rows()
    assert set(splits)==set(r['episode'] for r in rows)==set(range(24000))
    assert len(rows)==len(set((r['episode'],r['t']) for r in rows))==33960
    buckets=defaultdict(list)
    paths=Counter()
    for i,r in enumerate(rows):
        e,t=r['episode'],r['t']
        s=splits[e]
        assert r['id']==i and r['split']==('train' if i<30600 else 'dev')
        assert r['task']==s['task']==e//1000 and r['split']==s['split'] and r['fold']==s['fold']
        assert t%12==0 and 0<=t<=s['length']-12 and s['length']==int(ds.lengths[e])
        key=d.sha(d.js([d.rev,d.tasks[r['task']],e%1000,t]))
        assert key==r['key_sha256']
        expect=d.labels['sample'](key.encode()) if r['split']=='train' else list(range(21))
        assert r['paths']==expect and len(set(expect))==len(expect)
        if i<30600: paths.update(expect)
        buckets[(r['task'],r['split'])].append(r)
    result=[]
    for task,folder in enumerate(GR1_FOLDERS):
        modal=d.data(d.reader['ROOT']/folder/'meta/modality.json')
        for kind in ['action','state']:
            indices=[i for g,width in GR1_GROUPS for i in range(modal[kind][g]['start'],modal[kind][g]['end'])]
            assert indices==list(GR1_SELECT)
        for split in ('train','dev'):
            group=buckets[task,split]
            assert len(group)==(1275 if split=='train' else 140)
            folds={r['episode']:r['fold'] for r in group}
            assert Counter(folds.values())==({0:300,1:300,2:300} if split=='train' else {-1:100})
            r=min(group,key=lambda x:ds.lengths[x['episode']]-x['t']) if split=='dev' else group[0]
            e,t=r['episode'],r['t']
            p,v=ds.paths(e)
            x=d.read(r)
            tab=pq.read_table(p,columns=['observation.state','action','timestamp'],use_threads=False)
            act=vector(tab,'action',np.float64)[:,GR1_SELECT].astype(np.float32)
            st=vector(tab,'observation.state',np.float64)[:,GR1_SELECT].astype(np.float32)
            frame=sequential(v,t)[t]
            assert np.array_equal(x['image'],frame.permute(1,2,0).numpy())
            assert np.array_equal(x['state'],st[t]) and np.array_equal(x['action'],act[t:t+12])
            assert np.max(abs(tab['timestamp'].to_numpy()[t:t+12]-np.arange(t,t+12)/20))<.002
            # Exercise the exact Windows.fields target math without importing any cached features.
            win=object.__new__(Windows)
            win.benchmark='robocasa_gr1'
            win.states=torch.from_numpy(st)
            win.actions=torch.from_numpy(act)
            win.ep_start=np.zeros(len(st),np.int64); win.ep_end=np.full(len(st),len(st),np.int64)
            win.prompt_id=np.full(len(st),x['prompt_id']); win.prompts=ds.prompts
            win.normalizer=norms
            win.text=lambda p:(p,None)
            ref=win.fields(t)
            assert ref['context']==x['prompt'] and not ref['action_is_pad'][:12].any()
            norm_act=norms['action'].forward(torch.from_numpy(x['action']))
            assert torch.equal(norm_act,ref['action'][:12])
            o,phrase=d.obs(r)
            prepared,state=policy13.prepare('gr1',o,phrase,'cpu')
            assert torch.equal(norms['state'].forward(torch.from_numpy(state)),ref['proprio'])
            phys=norms['action'].backward(ref['action']).numpy()
            err=float(np.max(abs(phys[:12]-x['action'])))
            assert err<1e-5
            # Inject the denormalized reference solely to check both command packers.
            def pack(im,proprio,instruction):
                assert torch.equal(im,prepared) and im.dtype==torch.bfloat16
                assert np.array_equal(proprio,state)
                assert DEFAULT_PROMPT.format(task=instruction)==x['prompt']
                return phys
            commands=GR1Policy(pack).predict_action(o,n_action_steps=12)
            other=policy13.package('gr1',phys)
            assert commands.keys()==other.keys()
            assert all(commands[k].tobytes()==other[k].tobytes() for k in commands)
            assert np.array_equal(np.concatenate([commands['action.'+g][0] for g,w in GR1_GROUPS],-1),phys[:12])
            result.append(dict(id=r['id'],task=task,split=split,episode=e,t=t,unpadded_prefix=12,
                normalized_action_sha256=d.sha(norm_act.numpy()),roundtrip_max_absolute_error=err,
                rgb_sha256=d.sha(x['image']),bf16_sha256=d.sha(prepared.contiguous().view(torch.uint8).numpy()),
                packed_command_sha256=d.sha(phys[:12])))
    return dict(status='PASS',mode='CPU data verification, no model predictions',plan=info['plan_sha256'],
                source=d.digest(__file__),candidates_train=dict(sorted(paths.items())),fold_windows=sorted(Counter(r['fold'] for r in rows).items()),
                max_roundtrip_error=max(r['roundtrip_max_absolute_error'] for r in result),checks=result)
def receipts():
    summary=d.data(d.R/'checks/demo_data.json')
    assert summary['status']=='PASS' and d.digest(d.META)==summary['demo_sha256']
    assert summary['plan_sha256']==d.digest(d.PLAN)
    assert summary['source']==d.digest(d.R/'src/demo_audit.py') and summary['reader']==d.digest(d.R/'src/demo.py')
    rows=d.rows()
    seen=set()
    for idx,h in enumerate(summary['task_receipt_sha256']):
        p=d.R/f'checks/demo_task_{idx:02}.json'
        assert d.digest(p)==h
        doc=d.data(p)
        assert doc['plan_sha256']==summary['plan_sha256'] and doc['task']==idx
        for entry in doc['rows']:
            for item in entry['windows']:
                i=item['id']
                assert i not in seen
                seen.add(i)
                r=rows[i]
                assert r['episode']==entry['episode'] and r['task']==idx and r['t']==item['t']
                x=d.read(r)
                assert d.sha(x['image'])==item['rgb'] and d.sha(x['state'])==item['state'] and d.sha(x['action'])==item['action']
    assert seen==set(range(33960))
    print('PASS raw receipts',len(seen))
if __name__=='__main__':
    check=verification()
    f=d.R/'checks/demo_alignment.json'
    if '--record' in sys.argv: d.seal(f,d.js(check))
    else: assert d.js(check)==f.read_bytes()
    print('PASS alignment',len(check['checks']),check['fold_windows'],check['max_roundtrip_error'])
    if '--all' in sys.argv: receipts()
