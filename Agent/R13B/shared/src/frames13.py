"""One-frame, not temporal, VAE targets and fixed global batches. No learned module sees the target."""
from storage13 import *
from pack13 import promptmap,windows,packet_positions,raw_key,readpacket,packet_file,spec,gate_batches,calib_ids
from text13 import features
from loopedwam.models.donors import load_wan21_vae
from loopedwam.data.normalizer import MODES,load_normalizers
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
BENC=4
REGIONS=([(0,32,0,40),(32,48,0,20),(32,48,20,40)] if TWIN else [(6,26,0,32)])
@lru_cache(1)
def key():
    return sig(dict(prep=raw_key(),regions=REGIONS,batch=BENC,source=sha(__file__),backend=str(torch.__version__)))
def saved(k):return D/'cache/visual'/key()/f'{k:06}.pt'
def vae(dev):
    with torch.random.fork_rng(devices=[]):return load_wan21_vae(WAN/'Wan2.1_VAE.pth',device=dev,dtype=torch.bfloat16)
def pool(x):
    # Deterministic spatial pooling. No joint pooling across the split wrist cameras.
    assert x.ndim==5 and tuple(x.shape[1:])==((16,1,48,40) if TWIN else (16,1,32,32))
    return torch.stack([torch.nn.functional.adaptive_avg_pool2d(x[:,:,0,a:b,c:d].float(),(4,4)) for a,b,c,d in REGIONS],1)
@torch.no_grad()
def encode(v,pixels,dev):
    require(pixels.shape[0]>0,'no frames')
    y=[]
    for i in range(0,len(pixels),BENC):
        x=torch.from_numpy(pixels[i:i+BENC]).permute(0,3,1,2)
        if TWIN:
            x=x.to(device=dev,dtype=torch.bfloat16)*(2./255.)-1.
        else:
            x=(x.float()/255*2-1).to(device=dev,dtype=torch.bfloat16)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=v.model.encode(x.contiguous()[:,:,None],v.scale)
            v.model.clear_cache()
        y.append(z.float())
    z=torch.cat(y)
    require(torch.isfinite(z).all(),'bad independent VAE frame')
    return z
def release():
    if (R/'release').exists():raise InterruptedError('preparation interrupted by available VRAM')
def wait_packet(k):
    while not packet_file(k).with_suffix('.json').exists():
        release()
        time.sleep(2)
    return readpacket(k)
def raw_cache(k):
    p=saved(k)
    if p.with_suffix('.ok').exists():
        data=checked(p)
        assert data['signature']==key() and torch.equal(data['positions'],torch.from_numpy(packet_positions(k)))
        return data
    return wait_packet(k)
@torch.no_grad()
def vision(v,dev,k,data=None,again=False):
    if data is None:data=raw_cache(k)
    if 'signature' in data:
        if not again:return data
        data=wait_packet(k)
    pos=data['position']
    current=encode(v,data['image'],dev)
    z=pool(current)
    # The future input is a separately encoded 1-frame clip, never a temporal slice or repeated tail.
    future=pool(encode(v,data['future'],dev))
    active=windows()[pos]['future'].copy()
    diff=torch.zeros_like(z)
    diff[torch.tensor(active,device=dev)]=future-z[torch.tensor(active,device=dev)]
    obj=dict(signature=key(),positions=torch.from_numpy(pos),diff=diff.cpu(),
          raw_hash=read(packet_file(k).with_suffix('.json'))['sha256'],
          control_key=sig([BENCH,key(),k,pos.tolist(),REGIONS]))
    if k>=0:
        obj.update(first_frame_latents=current.cpu(),state=torch.from_numpy(data['state']),
                   action_raw=torch.from_numpy(data['action']),prompt_id=data['prompt_id'])
    if not again:publish(saved(k),obj,verify=False)
    return obj
def precompute(rms=True):
    t=time.monotonic();dev=configure();v=vae(dev)
    n=(spec()['rms']+GB-1)//GB
    order=[-i-1 for i in range(n)] if rms else gate_batches()
    sums=torch.zeros(16,dtype=torch.float32);count=0;sample=None
    with ThreadPoolExecutor(max_workers=1) as io:
        nxt=io.submit(raw_cache,order[0])
        for j,k in enumerate(order):
            release()
            raw=nxt.result()
            if j+1<len(order):nxt=io.submit(raw_cache,order[j+1])
            rec=vision(v,dev,k,raw)
            if j==0:
                b=vision(v,dev,k,again=True)
                require(hashstate(rec)==hashstate(b),'VAE replay failed')
                sample=dict(delta=tensor_hash(b['diff']),shape=list(b['diff'].shape),V=V,Cv=16,regions=REGIONS,
                            independent_one_frame=True,repeat_equal=True,cache_key=key(),raw=rec['raw_hash'],example=packet_positions(k)[:2].tolist())
                write(C/('rms_reencode.json' if rms else 'current_reencode.json'),sample,True)
            if rms:
                assert windows()[packet_positions(k)]['future'].all()
                y=rec['diff'].float()
                sums.add_(y.square().sum((0,1,3,4)))
                count+=len(y)*y.shape[1]*16
            report=dict(bench=BENCH,stage='rms' if rms else 'gate_inputs',completed=j+1,total=len(order),
                        beijing=stamp(),elapsed_s=time.monotonic()-t,**gpu_meta())
            write(R/('rms.json' if rms else 'gate_frames.json'),report)
            if not j%5:print(report)
    if rms:
        s=(sums/count).sqrt().clamp_min(1e-4)
        require(torch.isfinite(s).all() and count==spec()['rms']*V*16,'s')
        write(C/'scale.json',dict(s=s.tolist(),per_channel_count=count,method='FP32 RMS of paired delta across pairs, views and 4x4',plan=sha(P/'rms.npy'),signature=key(),frozen=True),True)
    else:write(C/'gate_inputs.json',dict(records=gate_batches(),signature=key(),ok=True),True)
@lru_cache(1)
def normalizers():return load_normalizers(WEIGHTS/'dataset_stats.json',MODES[BENCH])
def noise(seeds):
    return torch.stack([torch.randn((32,DIM),generator=torch.Generator().manual_seed(int(i)),dtype=torch.float32) for i in seeds])
def prepare_cpu(k,sl=None,rank=0):
    rec=None if rank else raw_cache(k)
    sl=sl if sl is not None else slice(None)
    pos=packet_positions(k)[sl]
    ids=promptmap()[pos]
    if rec is not None:require(np.array_equal(ids,rec['prompt_id'][sl]),'prompt mismatch')
    text=features(ids)
    arr=windows()[pos]
    items=dict(noise=noise(arr['main_seed']),aux_noise=noise(arr['aux_seed']),context=text[0],context_mask=text[1],
               action_is_pad=torch.arange(32)[None]>=torch.tensor(arr['valid'].copy())[:,None],
               choice=torch.tensor(arr['choice'].copy(),dtype=torch.long),sc=torch.tensor(arr['sc'].copy()),
               u=torch.tensor(arr['u'].copy()),future_mask=torch.tensor(arr['future'].copy()))
    return rec,items
def materialize(v,dev,k,prepared,sl=None,pin=True):
    raw,items=prepared
    rec=vision(v,dev,k,raw)
    s=read(C/'scale.json')
    require(s['signature']==key(),'scale belongs to different VAE')
    sl=sl if sl is not None else slice(None)
    require(np.array_equal(promptmap()[packet_positions(k)[sl]],rec['prompt_id'][sl]),'visual prompt mismatch')
    diff=rec['diff'][sl]/torch.tensor(s['s'],dtype=torch.float32)[None,None,:,None,None]
    flags=items['future_mask']
    assert not diff[~flags].count_nonzero()
    norm=normalizers()
    items=dict(items,proprio=norm['state'].forward(rec['state'][sl]),action=norm['action'].forward(rec['action_raw'][sl]),
               first_frame_latents=rec['first_frame_latents'][sl],delta=diff,action_raw=rec['action_raw'][sl])
    if pin:items={name:t.pin_memory() for name,t in items.items()}
    return {name:t.to(dev,non_blocking=pin) for name,t in items.items()}
def reverify(v,dev):
    k=gate_batches()[0]
    x=vision(v,dev,k)
    y=vision(v,dev,k,again=True)
    require(hashstate(x)==hashstate(y),'reencode mismatch')
    return hashstate(y)
if __name__=='__main__':
    with locked(R/'vae.lock',False):precompute(sys.argv[1]=='rms')
