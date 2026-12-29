"""Independent check of the published C3 fit by an augmented least-squares decomposition."""
import sys,numpy as np,torch
from evalproto import read,atomic,D,digest,canonical
def solve():
    lock=read('plans/protocol.json');published=read('plans/deployment.json')
    assert published['winner']=='C3'
    raw=D.parent/'R21/results/labels.npz'
    assert digest(raw)==lock['spec']['archive']['results/labels.npz']
    parent=torch.load('weights/parent.pt',map_location='cpu',weights_only=True)
    assert digest('weights/parent.pt')==published['parent']
    model=torch.load('weights/router.pt',map_location='cpu',weights_only=True)
    assert digest('weights/router.pt')==published['router_sha256']
    def X(d):
        u=np.asarray(d['u'],int)
        assert np.all((u>=1)&(u<=20))
        return np.column_stack([d['h'],parent['X'][u-1].numpy(),d['score'],d['gap'],d['g'],np.abs(d['g'])]).astype(float)
    with np.load(raw,allow_pickle=False)as z:
        d={k:z[k][z['split']=='train']for k in z.files}
    x=X(d);n,m=x.shape
    assert (n,m)==(5760,74) and len(set(d['root_key']))==1920
    a=np.where(d['g']>0,d['R_B'],d['R_A'])
    y=np.column_stack([a==0,(a==1)&(d['R_F']==0),(a==1)&(d['R_S']==0)]).astype(float)
    assert list(y.sum(0))==[204,43,35]
    rate=float(d['R_S'][a==0].mean())
    stats=read('checks/train_C3.json')['train']
    mean=x.mean(0);scale=x.std(0).clip(1e-6)
    np.testing.assert_allclose(mean,stats['mu'],atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(scale,stats['scale'],atol=1e-10,rtol=1e-10)
    Z=(x-mean)/scale
    lhs=np.vstack([np.c_[np.ones(n),Z],np.c_[np.zeros(m),np.eye(m)*np.sqrt(n)]])
    sol=np.linalg.lstsq(lhs,np.vstack([y,np.zeros((m,3))]),rcond=None)[0]
    beta=sol[1:]/scale[:,None]
    w=beta.T;b=sol[0]-mean@beta
    other=np.array([[0,-1,0],[0,0,0],[rate,0,-1]])
    (u,v,r),(j,k,f)=model['layers']
    assert r=='relu' and f=='linear' and not k.count_nonzero() and rate==stats['p_rescue_given_failure']
    diff=[float(np.max(abs(ref.astype('f')-test.numpy()))) for ref,test in [(w,u),(b,v),(other,j)]]
    assert max(diff)<1e-7
    evidence=[]
    with np.load('checkpoints/calibration.npz',allow_pickle=False)as v:cal={k:v[k]for k in v.files}
    assert len(set(cal['root_key']))==480 and len(cal['root_key'])==9449
    pred=np.load('checkpoints/pred_C3.npz',allow_pickle=False)
    lookup=dict(zip(pred['branch_key'],pred['choices']))
    assert len(lookup)==7200 and len(set(d['branch_key']))==5760
    for xx,expected in [(x,np.array([lookup[b] for b in d['branch_key']])), (X(cal),pred['dev_choice'])]:
        first=np.maximum(0,xx.astype('f')@w.astype('f').T+b.astype('f'))
        score=first@other.astype('f').T
        eta=np.float32(published['eta'])
        tiers=np.array([42,39,45])[np.argmax(np.c_[score[:,1],score[:,0]+eta,score[:,2]-eta],axis=1)]
        assert np.array_equal(tiers,expected)
        evidence.append(dict(n=len(xx),choices=[int(sum(tiers==k))for k in (39,42,45)],differences=0))
    assert evidence[-1]['choices']==published['calibration']['dev_counts']
    return dict(status='PASS',reference='augmented least squares with unpenalized bias',label_digest=digest(raw),
          published=published['signature'],parameters=sum(a.numel()+b.numel() for a,b,_ in model['layers']),events=y.sum(0).tolist(),
          probability=rate,fp32_max_errors=diff,train_and_calibration=evidence)
if __name__=='__main__':
    out=solve();p=D/'checks/fit_independent.json'
    if '--readonly' not in sys.argv:atomic(p,out)
    assert read(p)==out
    print(out)
