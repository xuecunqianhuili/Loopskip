"""One-time publication. Only native curves enter the ranking and the randomized deck."""
from pathlib import Path
import sys,io,numpy as np,torch,math,shutil
from evalproto import D,digest,canonical,read,atomic,now,COMMIT,harness
from bundle import BASE,spec,R17,R21
from budget21 import allocation
from reviewb import receipt,axes,summary
from evalb import signature
from learn import scores,xdata,calibration_data,predict,get_data
def rank():
    decision=read(D/'plans/finalists.json')
    assert decision['signature']==canonical(decision['spec'])
    plan=decision['spec']
    assert plan['protocol']==read('plans/protocol.json')['signature']
    cases=plan['cases']
    assert 1<=len(cases)<=2
    blocks=axes(cases)
    assert blocks and all([k,j] in plan['blocks'] for k,j in blocks) and len(blocks)==len(plan['blocks'])
    result=receipt(cases,blocks,plan.get('timing'))
    return dict(result,finalists=digest('plans/finalists.json'),ranker=digest('src/reviewb.py'))
def freeze():
    assert not any((D/'recordings').glob('*/wave_*.json')) or (D/'plans/deployment.json').exists()
    choice=rank()
    atomic(D/'checks/selection.json',choice)
    name=choice['order'][0]
    assert name not in ('R17','R21')
    v=next(z for z in choice['candidates'] if z['case']==name)
    assert v['dynamic'] and v['episodes_vary']>0
    model=spec(name)
    assert all(digest(p)==s for p,s in model['source'].items())
    n=[v[k] for k in ['n39','n42','n45']]
    assert sum(n)==v['requests']
    path=D/'weights/router.pt'
    # The deployed affine maps are copied byte-for-byte. Ship a self-contained copy of the frozen selector and Gate.
    atomic(path,(D/model['path']).read_bytes(),raw=True)
    assert digest(path)==model['router_sha256']
    atomic(D/'weights/parent.pt',(R17/'weights/router.pt').read_bytes(),raw=True)
    assert digest(D/'weights/parent.pt')==BASE
    sources={k:digest(D/k) for k in ('src/freeze.py','src/evalb.py','src/paths21.py','src/dynamicb.py','src/checkb.py','src/simb.py','src/timeb.py','src/reviewb.py','src/evalproto.py','src/learn.py',
            'weights/parent.pt','checks/selection.json','checks/data.json','plans/dev.json','plans/independent.json',
            'plans/protocol.json','plans/finalists.json','../R17/weights/router.pt','../R17/src/dynamic17.py','../R16/src/model16.py','../R16/src/dynamic16.py',
            '../R15/src/labels_features.py','../R14C/src/paths14b.py','../R10F/src/adapter/eval_libero.py','../R10F/src/protocol09.py','../R10F/src/inference.py')}
    pkg=dict(name='R21B',winner=name,candidate=model['signature'],method=model['method'],path='weights/router.pt',router_sha256=digest(path),
        protocol=model['protocol'],source={**model['source'],**sources},parent=BASE,eta=model['eta'],dev_mean=v['mean'],dev_counts=n,counts=list(allocation(n)),calibration=model['calibration'],
        shuffle='Original 21042 key derivation. Independent per-episode PCG64 permutation of 10000 tickets, sequential draw. Only replace tier.',
        dev_blocks=choice['blocks'],harness=[COMMIT,harness()])
    release=dict(pkg,signature=canonical(pkg))
    atomic(D/'weights/router.json',release)
    atomic(D/'plans/deployment.json',release)
    for k in ['Adaptive','Shuffle']:assert spec(k)==release
    print('FROZEN',name,release['signature'],release['counts'],release['dev_mean'])
def check(readonly=False):
    release=spec('Adaptive')
    assert spec('Shuffle')==release==read(D/'weights/router.json')
    assert all(digest(k)==v for k,v in release['source'].items())
    name=release['winner'];assert spec(name)['signature']==release['candidate']
    assert read('checks/selection.json')['order'][0]==name
    assert release['router_sha256']==spec(name)['router_sha256']
    v=torch.load(D/release['path'],map_location='cpu',weights_only=True)
    targets=[get_data()[0],calibration_data()];pred=np.load(D/f'checkpoints/pred_{name}.npz',allow_pickle=False)
    detail=[]
    for block,key,choice in zip(targets,['scores','dev_scores'],['choices','dev_choice']):
        f=xdata(block,v['input'])
        if 'select' in v:f=f[:,v['select'].numpy()]
        q=scores(v['layers'],f)
        c=predict(*q.T,np.float32(release['eta']))
        assert np.isfinite(q).all() and np.array_equal(q,pred[key])
        assert np.array_equal(c,pred[choice])
        detail.append(dict(n=len(q),mismatches=0,tiers=[int((c==b).sum()) for b in (39,42,45)]))
    evidence=dict(status='PASS',winner=name,signature=release['signature'],router_sha256=digest('weights/router.pt'),parent=digest('weights/parent.pt'),
      training_and_screen=detail[0],discovery_inputs=detail[1],numerical_replay='CPU FP32 clean reload on native inputs. Exact GPU path proof repeated in fresh processes before the first official score.')
    run=dict(deployment=release['signature'],inference={k:signature(k,'formal') for k in ['Adaptive','Shuffle']},evidence=canonical(evidence),
       protocol=release['protocol'])
    if readonly:assert read('checks/reload.json')==evidence and read('plans/run.json')==dict(spec=run,signature=canonical(run))
    else:
        atomic(D/'checks/reload.json',evidence)
        atomic(D/'plans/run.json',dict(spec=run,signature=canonical(run)))
    print('CLEAN PASS',evidence)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:check('--readonly' in sys.argv)
