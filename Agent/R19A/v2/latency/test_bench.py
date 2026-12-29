"""CPU only. No scores. No Policy object and no CUDA context."""
from types import SimpleNamespace
import contextlib
import fcntl
import json
import os
import subprocess
import sys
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
    layout=b.read(b.A/domain/'protocol.json')['layout']
    p=b.Path(layout['path'])
    assert b.sha(p)==layout['sha256']
    rows=e.signed(p)
    import stats19
    stats19._check_shape(domain,[dict(mode=r['condition'],task=r['task']) for r in rows])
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
    for p in sorted((b.A.parents[1]/'R13A/checks/twin_initial').rglob('input.npz')):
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
    p=sorted((b.A.parents[1]/'R13A/checks/render').rglob('frames.npy'))[0]
    rgb=np.load(p,mmap_mode='r',allow_pickle=False)[0]
    assert rgb.shape==(800,1280,3)
    scaled=cv2.resize(rgb[310:770,110:1130],(720,480),cv2.INTER_AREA)
    frame=cv2.resize(np.pad(scaled,((120,120),(0,0),(0,0))),(256,256),cv2.INTER_AREA)
    bank=b.Path(b.read(b.A/'robocasa_gr1/protocol.json')['scene_bank'])
    entry=e.signed(next(bank.glob('*.json')))
    fields=entry['fields']
    obs={k:np.zeros(shape,dtype=dtype) for k,(dtype,shape,_) in fields.items()}
    obs['video.ego_view'][0,-1]=frame
    obs[policy.TEXT][0]=entry['instruction']
    out=adapter('robocasa_gr1',obs,entry['instruction'])
    tests.append(dict(domain='robocasa_gr1',fixture='R13A diagnostic pixels and zero state with signed GR1 field layout',path=str(p),**out))
    return tests


class Mock:
    count=0
    def sample(self,c,x,replay):
        n=self.count
        self.count+=1
        out=dict(case=c,start_ns=11,stop_ns=15,ms=4e-6,noise_sha256='fixture',placement=self.mode,
                 t5=b.t5_record(n,n+1),
                 args_sha256='fixture',output='output',command='command')
        if replay:out['modules_ms']={'fixture':1e-6,'t5':2e-6}
        return out


def dry_pairs():
    for n in (20,100,120):b.check_orders(n)
    watch=SimpleNamespace(uid='CPU MOCK',check=lambda:None)
    for domain,n in b.COUNT.items():
        check_mock(domain,n,Mock,watch)


def check_mock(domain,n,Mock,watch):
    with tempfile.TemporaryDirectory(dir=b.D/'runtime/tmp') as temp,contextlib.redirect_stdout(io.StringIO()):
        dst=b.Path(temp)
        ids=[dict(index=j,input_id='fixture'+str(j),task='task'+str(j%50 if n==100 else j//5),
                  mode=('clean' if j<50 else 'randomized') if n==100 else 'tabletop') for j in range(n)]
        b.write(dst/'inputs.json',ids)
        runner=Mock()
        runner.mode='resident_v1' if domain=='robocasa_gr1' else 'layer-wise'
        args=(runner,[{}]*n,ids,watch,dst)
        plain=b.phase(*args,False)
        replay=b.phase(*args,True)
        groups,records=b.combine(plain,replay,n)
        assert len(records)==4*n
        b.write(dst/'raw.jsonl',''.join(json.dumps(r)+'\n' for r in records))
        assert b.timing(domain,groups,dst)['status']=='COMPLETE'
        assert b.audit_phases(dst,ids,watch.uid,runner.mode)==2*4*(n+b.WARM)
        replay[0]['samples'][0]['command']='mismatch'
        try:b.combine(plain,replay,n)
        except ValueError:pass
        else:raise AssertionError('missed output drift')
        stale=ids.copy()
        stale[0]=dict(stale[0],task='other')
        try:b.audit_phases(dst,stale,watch.uid,runner.mode)
        except ValueError:pass
        else:raise AssertionError('wrong task in timing archive')
        # Warm-up must also encode fresh T5 prompts, even for the same instruction.
        path=dst/'plain.jsonl'
        lines=path.read_text().splitlines()
        start=json.loads(lines[0])
        start['samples'][0]['placement']='layer-wise' if runner.mode=='resident_v1' else 'resident_v1'
        lines[0]=json.dumps(start)
        path.write_text('\n'.join(lines)+'\n')
        reject(lambda:b.audit_phases(dst,ids,watch.uid,runner.mode),'mixed warm-up placement')
        start['samples'][0]['placement']=runner.mode
        start['samples'][0]['t5']['after']=0
        lines[0]=json.dumps(start)
        path.write_text('\n'.join(lines)+'\n')
        try:b.audit_phases(dst,ids,watch.uid,runner.mode)
        except ValueError:pass
        else:raise AssertionError('missing T5 call in warm-up')
        for kind in ('G','C','C+G'):
            guard=Exclusive('synthetic',dst)
            guard.sample(lambda:dict(source='fixture',jobs=[dict(pid=-42,kind=kind)]))
            try:guard.check()
            except Contention:pass
            else:raise AssertionError('missed foreign process')


def fresh_t5():
    from request19 import RequestText
    class Text:
        def __init__(self):
            self.memo={}
            self.cache_dir=None
            self.calls=0
        def __call__(self,prompt):
            if prompt not in self.memo:
                self.calls+=1
                self.memo[prompt]=('encoded','mask')
            return self.memo[prompt]
    text=Text()
    proxy=RequestText(text)
    timestamps=[]
    engine=SimpleNamespace(net=SimpleNamespace(parent=SimpleNamespace(encode_image=lambda _:None)))
    runner=b.Runner.__new__(b.Runner)
    runner.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None))
    runner.engine=engine
    runner.text=proxy
    runner.mode='layer-wise'
    engine.text=proxy
    engine.ep=SimpleNamespace(t5='layer-wise',base=SimpleNamespace(text=proxy))
    runner.noise={'sha256':'noise'}
    runner.describe=lambda value:{'sha256':value}
    runner.command=lambda cmd:cmd
    keys=['first_frame_latents','proprio','context','context_mask','noise']
    engine.graphs={'P42':SimpleNamespace(inputs={k:k for k in keys},output='out')}
    x=dict(input_id='fixture',text='repeat',obs={})
    def predict(case,obs,prompt,timed):
        assert timed
        timestamps.append('request')
        for _ in range(engine.expected):proxy(prompt)
        if engine.dirty:text.memo[prompt]='retained'
        return 'command',{}
    engine.predict=predict
    engine.expected=1
    engine.dirty=False
    def tick():
        timestamps.append('timer')
        return len(timestamps)
    with patch.object(b,'clock',tick):
        for i in range(2):
            sample=runner.sample('P42',x,False)
            assert sample['t5']==b.t5_record(i,i+1) and sample['placement']=='layer-wise'
        assert timestamps==['timer','request','timer']*2 and text.calls==2 and not text.memo
        engine.ep.t5='resident'
        reject(lambda:runner.sample('P42',x,False),'engine changed mid-run')
        runner.mode='resident_v1'
        sample=runner.sample('P42',x,False)
        assert sample['placement']=='resident_v1' and sample['t5']==b.t5_record(2,3)
        assert timestamps==['timer','request','timer']*3 and text.calls==3 and not text.memo
        engine.ep.base.text=text
        reject(lambda:runner.sample('P42',x,False),'request proxy replaced')
        engine.ep.base.text=proxy
    marks=[]
    with b.module_timing(engine.net.parent,proxy,SimpleNamespace(mark=marks.append)):
        proxy('repeat')
        engine.net.parent.encode_image(0)
    assert marks==['before_t5','t5','before_vae','vae'] and text.calls==4 and not text.memo
    for n,dirty in [(0,False),(2,False),(1,True),(1,False)]:
        engine.expected=n
        engine.dirty=dirty
        # The final test starts with the previous deliberately leaked entry.
        try:runner.sample('P42',x,False)
        except ValueError:pass
        else:raise AssertionError('T5 duplication, cache hit or leak passed')


def lock_check():
    with tempfile.TemporaryDirectory(dir=b.D/'runtime/tmp') as temp:
        v2=b.Path(temp)/'v2'
        folder=v2.parent/'control/gpu_locks'
        folder.mkdir(parents=True)
        with (folder/'GPU-TEST.lock').open('a') as fd,patch.object(b,'A',v2),patch.dict(os.environ,R19A_LEASE='fixture'):
            try:b.require_lease('GPU-TEST')
            except ValueError:pass
            else:raise AssertionError('unlocked FD passed')
            fcntl.flock(fd.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            check='import bench19 as b,sys; b.A=b.Path(sys.argv[1]); b.require_lease("GPU-TEST")'
            subprocess.run([sys.executable,'-B','-c',check,str(v2)],cwd=b.D,pass_fds=(fd.fileno(),),check=True)


def reject(fn,what):
    try:fn()
    except ValueError:return
    raise AssertionError('missed '+what)


def mock_archive(folder,d,uid,choice,pins):
    """Exercise real sealing and CPU read-back with synthetic clocks and occupancy."""
    n=b.COUNT[d]
    ids=[dict(index=j,input_id='mock'+str(j)) for j in range(n)]
    b.write(folder/'inputs.json',ids)
    watch=SimpleNamespace(uid=uid,check=lambda:None)
    runner=Mock()
    runner.mode=choice['mode']
    args=(runner,[{}]*n,ids,watch,folder)
    with contextlib.redirect_stdout(io.StringIO()):
        groups,raw=b.combine(b.phase(*args,False),b.phase(*args,True),n)
    occ=[dict(uuid=uid,source=s,jobs=[dict(pid=-42)]) for s in ('NVML','nvidia-smi XML')]
    for file,rows in [('occupancy',occ),('timing_groups',groups),('raw',raw)]:
        b.write(folder/(file+'.jsonl'),''.join(json.dumps(x)+'\n' for x in rows))
    meta=dict(t5_placement=choice,hardware=dict(uuid=uid),pid=-42,t5_calls=runner.count,
              backend='mock-backend',noise=dict(sha256='fixture'))
    b.seal(folder,d,pins,uid,meta)
    def verify():
        with patch.object(b,'inputs',return_value=([],ids)),contextlib.redirect_stdout(io.StringIO()):
            b.verify(d,folder)
    verify()
    return verify


def source_check(domain):
    # An isolated protocol and gate bind to the real request implementation hash.
    with tempfile.TemporaryDirectory(dir=b.D/'runtime/tmp') as temp:
        root=b.Path(temp)
        d=domain
        uid='GPU-SYNTHETIC'
        for name in ['src/paths19.py','src/episodes19.py','src/request19.py','src/service19.py',
                     'src/placement19.py','src/resident19.py','analysis19/stats19.py']:
            b.write(root/name,(b.A/name).read_text())
        protocol=root/d/'protocol.json'
        spec=dict(status='READY',H=32,E=b.PREFIX[d],N=2,B=1)
        if d=='robotwin':
            manifest=root/'manifest.jsonl'
            b.write(manifest,'fixture\n')
            spec.update(split='dev200_v1',denominator=200,manifest=str(manifest),manifest_sha256=b.sha(manifest))
        b.write(protocol,spec)
        checks=root/'checks'/d
        gate=dict(domain=d,status='PASS',weight=b.model(d),device=dict(uuid=uid),tests=[dict(id='001',test='fixture')],
                  backend=b.sig('mock-backend'),noise='fixture',
                  code={'service19.py':b.sha(root/'src/service19.py')},protocol_sha256=b.sha(protocol))
        b.write(checks/'gate.json',gate)
        b.write(checks/'gates'/(uid+'.json'),gate)
        receipt=checks/'request_gates'/(uid+'.json')
        impl=root/'src/request19.py'
        req=dict(domain=d,uuid=uid,status='PASS',reference=b.sig(gate),actual=b.sig(gate),
                 entry=b.sha(impl),tests=b.sig(gate['tests']))
        b.write(receipt,dict(data=req,sha256=b.sig(req)))
        with patch.object(b,'A',root),patch.object(b.placement19,'A',root):
            b.placement19.approved.cache_clear()
            original=b.placement(d,uid)
            assert original['mode']=='layer-wise' and original['receipt'] is None
            pins=b.source(d,uid,original)
            assert pins[str(impl)]==b.sha(impl) and pins[str(receipt)]==b.sha(receipt)
            original_verify=mock_archive(root/'staged',d,uid,original,pins)
            first_sha=b.sha(root/'staged/acceptance.json')
            path=b.placement19.receipt(d,uid)
            def publish(time):
                doc=dict(binding=b.placement19.binding(d,uid),status='PASS',memo=False,
                         input_replay={'001':b.sig('fixture')},t5_bytes=11361820672,
                         staged_s=[1.0]*4,resident_s=[time]*4)
                b.write(path,dict(data=doc,sha256=b.sig(doc)))
                b.placement19.approved.cache_clear()
            for value in (1.0,1.5):
                publish(value)
                slower=b.placement(d,uid)
                assert slower['mode']=='layer-wise' and slower['receipt']['sha256']==b.sha(path)
                assert str(path) in b.source(d,uid,slower)
            publish(0.2)
            assert pins==b.source(d,uid,original)  # Later approval cannot reinterpret old B1.
            original_verify()
            assert b.sha(root/'staged/acceptance.json')==first_sha
            reject(lambda:b.source(d,uid,slower),'replacement of slower receipt')
            fast=b.placement(d,uid)
            assert fast['mode']=='resident_v1' and fast['engine']=='resident19.Engine'
            assert b.placement(d,'GPU-OTHER')['mode']=='layer-wise'
            assert fast['receipt']['approved']==b.placement19.approved(d,uid)
            pin=b.source(d,uid,fast)
            assert pin[str(path)]==b.sha(path) and pin[str(root/'src/resident19.py')]==fast['engine_sha256']
            assert pin[str(b.R13/'src/policy13.py')]==b.sha(b.R13/'src/policy13.py')
            resident_verify=mock_archive(root/'resident',d,uid,fast,pin)
            reject(lambda:b.source(d,uid,dict(fast,mode='layer-wise')),'recorded mode mismatch')
            reject(lambda:b.source(d,uid,dict(fast,uuid='GPU-OTHER')),'recorded UUID mismatch')
            # An approved() cache entry cannot mask code or receipt drift.
            code=root/'src/resident19.py'
            text=code.read_text()
            b.write(code,'# source changed')
            reject(lambda:b.source(d,uid,fast),'resident source drift')
            b.write(code,text)
            old=b.read(path)
            b.write(path,dict(old,sha256='wrong'))
            reject(resident_verify,'tampered receipt')
            b.write(path,old)
            assert b.source(d,uid,fast)==pin
            resident_verify()
            accepted=root/'resident/acceptance.json'
            doc=b.read(accepted)
            doc.pop('signature_sha256')
            doc['metadata']['t5_placement']['receipt']['resident_mean_s']=0.01
            b.write(accepted,dict(doc,signature_sha256=b.sig(doc)))
            reject(resident_verify,'forged placement metadata')
            b.placement19.approved.cache_clear()
            b.write(impl,'# changed fixture')
            try:b.source(d,uid)
            except ValueError:pass
            else:raise AssertionError('missing request implementation hash check')


if __name__=='__main__':
    assert not torch.cuda.is_initialized()
    counts={k:len(check_layout(k)) for k in b.COUNT}
    lock_check()
    fresh_t5()
    with patch.dict(sys.modules,request19=SimpleNamespace(Engine='staged'),resident19=SimpleNamespace(Engine='resident')):
        assert b.engine_class('layer-wise')=='staged' and b.engine_class('resident_v1')=='resident'
        reject(lambda:b.engine_class('unsupported'),'unknown T5 mode')
    for domain in b.COUNT:source_check(domain)
    report=frames()
    dry_pairs()
    assert not torch.cuda.is_initialized()
    b.write(b.D/'checks/cpu.json',dict(status='CPU_ONLY',test_source=b.sha(__file__),
        code=b.sha(b.D/'bench19.py'),request_source=b.sha(b.A/'src/request19.py'),layouts=counts,field_fixtures=report,
        passed=['archive and re-read','policy input preprocessing','interleaving','warm-up exclusion',
                'paired statistics interface','phase archive revalidation','inherited lease verification','command drift rejection',
                'compute and graphics ownership rejection','RequestText repeated prompt with a synthetic encoder',
                'one T5 call per timed request','empty memo at both boundaries','missing, duplicated and leaked T5 rejection',
                'request gate source drift rejection','per-UUID faster resident engine and layer-wise fallback',
                'both domains seal and verify after late receipt','changed resident evidence or source rejected',
                'one placement across both passes and warm-ups','engine mode and proxy drift rejected']))
    print('CPU PASS',counts,'field fixtures',len(report))
