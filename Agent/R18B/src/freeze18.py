"""No fit. One post-Gate intervention with a pinned package and paired timing plan."""
import difflib,sys
from evalproto import D,canonical,digest,read,atomic,make,PATHS,LOGICAL,Path
from audit18 import BASE,WEIGHT,DEPLOY

def freeze(ro=False):
    def commit(path,data,raw=False):
        p=Path(path)
        if ro:assert (p.read_bytes() if raw else read(p))==data,path
        else:atomic(p,data,raw)
    releases={}
    for name in ['base','model','eval']:
        f=Path('plans')/(name+'.release')
        for path,h in read(f).items():assert h==digest(path),path
        releases[name]=digest(f)
    s=read('checks/model_step0.json')
    assert s['status']=='PASS' and all(digest(k)==v for k,v in s['source'].items())
    assert s['unit']['strict_positive'] and len(s['unit']['nonfinite_errors'])==3
    assert read('checks/assets.json')['status']==read('checks/history18.json')['status']=='PASS'
    plan=read('plans/b1.json');assert canonical(plan['spec'])==plan['signature']
    assert len(plan['spec']['inputs'])==120
    previous=read(BASE/'plans/deployment.json')
    assert digest(BASE/'plans/deployment.json')==DEPLOY
    assert digest('weights/router.pt')==previous['router_sha256']==WEIGHT
    assert {k:v['sha256'] for k,v in s['unchanged'].items()}==previous['tensor_sha256']
    assert PATHS[1]==(1,2,3) and previous['paths']==list(map(list,PATHS))
    sources=[D/'src'/p for p in ('dynamic18.py','eval18.py','evalproto.py','check18.py','step18.py','latency18.py','fleet18.py','restart18.py','freeze18.py')]
    sources+=[BASE/'src'/p for p in ('dynamic17.py','model_step0.py')]
    sources+=[D.parent/'R16/src'/p for p in ('dynamic16.py','model16.py')]
    sources+=[D.parent/'R14C/src'/p for p in ('step0c.py','paths14b.py','benchio.py','benchprofile.py')]
    sources+=[D.parent/'R15/src'/p for p in ('labels_features.py','dynamic15.py')]
    sources+=[D/p for p in ['env.sh','plans/b1.json','plans/waves.json','checks/model_step0.json','checks/assets.json','checks/history18.json','weights/router.json']]
    diff=[]
    for a,b in [('dynamic17.py','dynamic18.py'),('eval17.py','eval18.py'),('evalproto.py','evalproto.py'),('fleet17.py','fleet18.py')]:
        x=BASE/'src'/a;y=D/'src'/b
        diff.extend(difflib.unified_diff(x.read_text().splitlines(True),y.read_text().splitlines(True),fromfile=str(x),tofile=str(y)))
    commit('review/r17_to_r18b.diff',''.join(diff).encode(),True)
    proto=dict(previous['protocol'],case='R18B',rule='Original R17 proposal and gate (strict >0), then accept -> PATHS.index((1,2,3)), reject -> 0')
    d={k:previous[k] for k in ['array_sha256','pair','paths','pairs','tensor_sha256','gate_sha256','selector_sha256','threshold','numerical_stack','router_sha256']}
    d.update(task='R18B',trainable=[],protocol=proto,predecessor=previous['signature'],r17_deployment_sha256=DEPLOY,
        override=dict(location='dynamic18.Dynamic.heads after super().heads, before D2H',accepted_id=1,rejected_id=0,accepted_blocks=[1,2,3],same_input_only='r17_same_input'),
        source={str(p):digest(p) for p in sources},diff=digest('review/r17_to_r18b.diff'),evaluation=dict(primary='R17 - R18B',auxiliary=['R18B - BS2-42','R18B - P42'],n=2000,batch=4,bootstrap=20000,seed=42,repeat=2,repeat_excluded=64))
    d.update(signature=canonical(d))
    commit('plans/deployment.json',d)
    m=make();commit('plans/eval.json',m)
    spec=dict(task='R18B',model=d['signature'],deployment=digest('plans/deployment.json'),inference=m,releases=releases)
    commit('plans/run.json',dict(spec=spec,signature=canonical(spec)))
    print('frozen',canonical(spec),'inference',m['signature_sha256'],'deployment',d['signature'])
if __name__=='__main__':freeze('--verify' in sys.argv)
