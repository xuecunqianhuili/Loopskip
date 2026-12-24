import torch,os,sys
from common import *
from devices import now,require
from model06 import *
from data06 import Frames,transfer
from loopedwam.models.elastic import load_elastic
from loopedwam.data.normalizer import load_normalizers

def strict():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42)

def sample(device):
    data=Frames()
    b=transfer(data[0,[0,1]],data.context(device),device)
    b['latents']=b['latents'].float()
    z=torch.randn((1,32,7),generator=torch.Generator().manual_seed(42)).expand(2,-1,-1).contiguous().to(device)
    return b,z

def compare(net,b,z,k=1,n=5):
    cond=net.prefill(b,k)
    v=net.velocity(z,z.new_full((len(z),),1000),cond,k,d=1/n)
    y=net.rollout(z,cond,k,n)
    return (v,y,load_normalizers(STATS,'min/max')['action'].backward(y))

def errors(a,b):
    return dict(zip(('velocity','ode_n5','physical'),[(x-y).abs().max().item() for x,y in zip(a,b,strict=True)]))

@torch.no_grad()
def main():
    assert read(C/'gate0.json')['status']=='PASS'
    require(int(os.environ['R06_GPU']))
    strict()
    b,z=sample('cuda')
    official,_=load_elastic(OFFICIAL_MODEL,VAE,device='cpu')
    net=R06(official)
    assert len(list(net.parameters()))==len({p.untyped_storage().data_ptr() for p in net.parameters()})
    for side,source in [(net.video,official.parent.video_expert),(net.action,official.student_action)]:
        for i,idx in enumerate(read(C/'gate0.json')['virtual_schedule']):
            assert all(torch.equal(p,q) and p.data_ptr()!=q.data_ptr() for p,q in zip(side.blocks[i].parameters(),source.blocks[idx].parameters(),strict=True))
    official=official.to('cuda').eval()
    ims=torch.load(C/'bench_images.pt',weights_only=True)[:2].cuda()
    b['latents']=official.parent.encode_image(ims)
    data=dict(first_frame_latents=b['latents'],proprio=b['proprio'][:,None],context=b['context'],context_mask=b['mask'])
    ctx,m,keys,values,mask=official.prefill(data)
    assert mask.all()
    q=official.conditioning(official.student_action,ctx,m)
    v=official.velocity(z,z.new_ones(len(z)),q,(keys,values,mask),loops=4,d=.2,native_timestep=z.new_full((len(z),),1000.))
    y=official.rollout(data,(4,)*5,z)
    ref=v,y,load_normalizers(STATS,'min/max')['action'].backward(y)
    torch.manual_seed(42)
    net=net.adapters('P1').cuda().eval()
    count=counts(net)
    assert all(not x.B.count_nonzero() for x in net.loras().values())
    before=compare(net,b,z)
    print('official vs unmerged',errors(ref,before),count)
    net.merge()
    merged=compare(net,b,z)
    record=dict(utc=now(),observations=[0,1],fp32=True,TF32=False,dropout=False,independent_blocks=[30,30],
                base_and_adapters=count,without_adapters=counts(net),vae=read(C/'gate0.json')['vae'],
                unmerged_vs_official=errors(before,ref),merged_vs_official=errors(merged,ref),merge=errors(merged,before))
    print('merged',record)
    for name in ('unmerged_vs_official','merged_vs_official','merge'):
        assert max(record[name].values())<1e-5
    if not FILES['P0'].exists(): export(net,'P0',step=0,kind='physical_clone')
    loaded=load_model('P0','cuda')
    record['reload']=errors(compare(loaded,b,z),ref)
    assert max(record['reload'].values())<1e-5
    record.update(status='NUMERIC_PASS',closed_loop='PENDING',peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    save(C/'step0_parity.json',record)
    print('PASS',record)
if __name__=='__main__': main()
