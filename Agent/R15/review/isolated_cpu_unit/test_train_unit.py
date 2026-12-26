from train import *
import tempfile
setup(torch.device('cpu'))
for n in [1,4,256,3372,20000]:
    validate_route(Decision(),torch.randn(n,7))
print('ties',tie_tests(torch.device('cpu')))
with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as folder:
    base=Path(folder)
    data={}
    truth=ROOT.parent/'R12A'/'plans'
    for split,n,m in [('train',5,5),('dev',4,21)]:
        e=np.random.rand(n,m)
        with np.load(truth/'batches.npz') as batch, np.load(truth/'ground_truth.npz') as gt:
            key=gt['key'][batch[split].ravel()[:n]]
        data[split]=dict(x=np.random.randn(n,7176).astype('float32'),u=np.tile(np.arange(m),(n,1)),E=e,E6=e,Eg=np.zeros_like(e),y=(e[:,:1]-e)/(e[:,:1]+e+1e-6),task=np.zeros(n),key=key)
    source=dict(files_sha256='unit')
    mean,std=fit_stats(data['train']['x'])
    for binary in (False,True):
        cfg=config(torch.device('cpu'),binary,True)
        t=Trainer(data,source,cfg,mean,std,base)
        train(t)
        select(t)
        select(t)
        print('done',binary)
