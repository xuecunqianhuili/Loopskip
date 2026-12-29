"""CPU only. No scores. No Policy object and no CUDA context."""
from types import SimpleNamespace
import contextlib
import copy
import io
import tempfile
from unittest.mock import patch

import cv2
import numpy as np
import torch

import bench19 as b
import episodes19 as e
import policy13 as policy
from exclusive19 import Contention,Exclusive


def check_layout(domain):
    # Read layout only, without using it as proof of availability of actual timing frames.
    layout=b.read(b.A/'handoff'/f'{domain}.protocol.json')['layout']
    p=b.Path(layout['path'])
    assert b.sha(p)==layout['sha256']
    rows=e.signed(p)
    retained=[r for r in rows if r['trial']<(1 if domain=='robotwin' else 5)]
    assert len(retained)==b.COUNT[domain]
    assert len({(r['condition'],r['task']) for r in retained})==(100 if domain=='robotwin' else 24)
    return retained


def adapter(domain,obs,text):
    from tempfile import TemporaryDirectory
    src='twin' if domain=='robotwin' else 'gr1'
    h=b.raw_inputs(domain,obs)
    im,state=policy.prepare(src,obs,text,torch.device('cpu'))
    assert im.shape==((3,384,320) if src=='twin' else (3,256,256))
    assert state.shape==(b.DIM[domain],)
    with TemporaryDirectory(dir=b.D/'runtime/tmp') as scratch:
        root=b.Path(scratch)
        path=root/'input.npz'
        scene=root/'scene.json'
        scene.write_bytes(b'isolated unit test')
        with patch.object(e,'inputs_path',return_value=path),patch.object(e,'scene_path',return_value=scene):
            e.archive(domain,dict(cell=0,trial=0),obs)
            e.archive(domain,dict(cell=0,trial=0),obs)
            recovered={}
            with np.load(path,allow_pickle=False) as z:
                for name in z:
                    v=recovered
                    *dirs,last=name.split('/')
                    for a in dirs:v=v.setdefault(a,{})
                    v[last]=z[name]
            assert e.raw(src,recovered)==e.raw(src,obs)
            assert b.raw_inputs(domain,recovered)==h
            im2,state2=policy.prepare(src,recovered,text,torch.device('cpu'))
            assert torch.equal(im,im2) and np.array_equal(state,state2)
    return dict(sensors=h,image=list(im.shape),state=list(state.shape))


def frames():
    tests=[]
    for p in sorted((b.A.parent/'R13A/checks/twin_initial').rglob('input.npz')):
        legacy=b.read(p.with_suffix('.json'))
        with np.load(p,allow_pickle=False) as f:
            obs=dict(observation={k:dict(rgb=f[k]) for k in ('head_camera','left_camera','right_camera')},
                     joint_action=dict(vector=f['state']))
        out=adapter('robotwin',obs,legacy['instruction'])
        for k,h in out['sensors'].items():
            saved=legacy['obs']['joint_action']['vector'] if k=='joints' else legacy['obs']['observation'][k]['rgb']
            assert saved['sha256']==h['sha256'] and saved['shape']==h['shape']
        tests.append(dict(domain='robotwin',fixture='R13A engineering only',path=str(p),**out))
    assert len(tests)==2
    # Shapes and dtypes from the GR1 scene bank, historical diagnostic pixels, dummy state.
    p=sorted((b.A.parent/'R13A/checks/render').rglob('frames.npy'))[0]
    rgb=np.load(p,mmap_mode='r',allow_pickle=False)[0]
    assert rgb.shape==(800,1280,3)
    scaled=cv2.resize(rgb[310:770,110:1130],(720,480),cv2.INTER_AREA)
    frame=cv2.resize(np.pad(scaled,((120,120),(0,0),(0,0))),(256,256),cv2.INTER_AREA)
    bank=b.Path(b.read(b.A/'handoff/robocasa_gr1.protocol.json')['scene_bank'])
    entry=e.signed(next(bank.glob('*.json')))
    fields=entry['fields']
    obs={k:np.zeros(shape,dtype=dtype) for k,(dtype,shape,_) in fields.items()}
    obs['video.ego_view'][0,-1]=frame
    obs[policy.TEXT][0]=entry['instruction']
    out=adapter('robocasa_gr1',obs,entry['instruction'])
    tests.append(dict(domain='robocasa_gr1',fixture='R13A diagnostic pixels and zero state with signed GR1 field layout',path=str(p),**out))
    return tests


def dry_pairs():
    for n in (20,100,120):b.check_orders(n)
    class Mock:
        def sample(self,c,x,replay):
            out=dict(case=c,start_ns=11,stop_ns=15,ms=4e-6,noise_sha256='fixture',
                     args_sha256='fixture',output='output',command='command')
            if replay:out['modules_ms']={'fixture':1e-6}
            return out
    watch=SimpleNamespace(uid='CPU MOCK',check=lambda:None)
    n=100
    with tempfile.TemporaryDirectory(dir=b.D/'runtime/tmp') as temp,contextlib.redirect_stdout(io.StringIO()):
        dst=b.Path(temp)
        args=(Mock(),[{}]*n,[dict(index=j) for j in range(n)],watch,dst)
        plain=b.phase(*args,False)
        replay=b.phase(*args,True)
        groups,records=b.combine(plain,replay,n)
        assert len(records)==4*n
        assert b.timing('robotwin',groups,dst)['status']=='COMPLETE'
        replay[0]['samples'][0]['command']='mismatch'
        try:b.combine(plain,replay,n)
        except ValueError:pass
        else:raise AssertionError('missed output drift')
        for kind in ('G','C','C+G'):
            guard=Exclusive('synthetic',dst)
            guard.sample(lambda:dict(source='fixture',jobs=[dict(pid=-42,kind=kind)]))
            try:guard.check()
            except Contention:pass
            else:raise AssertionError('missed foreign process')


if __name__=='__main__':
    assert not torch.cuda.is_initialized()
    counts={k:len(check_layout(k)) for k in ('robotwin','robocasa_gr1')}
    report=frames()
    dry_pairs()
    assert not torch.cuda.is_initialized()
    b.write(b.D/'checks/cpu.json',dict(status='CPU_ONLY',test_source=b.sha(__file__),
        code=b.sha(b.D/'bench19.py'),layouts=counts,field_fixtures=report,
        passed=['archive and re-read','policy input preprocessing','interleaving','warm-up exclusion',
                'paired statistics interface','command drift rejection','compute and graphics ownership rejection']))
    print('CPU PASS',counts,'field fixtures',len(report))
