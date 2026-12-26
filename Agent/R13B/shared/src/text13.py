"""Exact native T5 arithmetic with deterministic packed text storage keyed by the training plan."""
from storage13 import *
from functools import lru_cache
from loopedwam.models.wan_video_text_encoder import HuggingfaceTokenizer,WanTextEncoder

@lru_cache(1)
def textdir():
    identity=dict(plan=sha(P/'text.json'),source=sha(__file__),torch=str(torch.__version__),chunk=16)
    return D/'cache/text'/sig(identity)
def textfile(k):return textdir()/f'{k:06}.pt'
def required():
    m=read(P/'text.json')
    return (m['gate']+127)//128,(m['size']+127)//128
def generated(n):return all(textfile(k).with_suffix('.ok').is_file() for k in range(n))
@torch.no_grad()
def compute(stop=None,resident=False):
    dev=configure()
    gate,total=required()
    limit=min(total,stop or total)
    start=next((i for i in range(limit) if not textfile(i).with_suffix('.ok').exists()),limit)
    if start==limit:return
    t0=time.monotonic()
    meta=read(P/'text.json')
    require(sha(P/'text_order.npy')==meta['order'] and sha(P/'index.json')==meta['index'],'text map')
    order=np.load(P/'text_order.npy')
    prompts=read(P/'index.json')['prompts']
    tokenizer=HuggingfaceTokenizer(str(WAN/'google/umt5-xxl'),seq_len=128,clean='whitespace')
    with torch.device('meta'):net=WanTextEncoder()
    state=loadpt(WAN/'models_t5_umt5-xxl-enc-bf16.pth')
    net.load_state_dict(state,strict=True,assign=True)
    net.requires_grad_(False).eval()
    require(not net.shared_pos and all(x.dtype==torch.bfloat16 for x in net.parameters()),'unexpected T5')
    # Token lookup is an exact gather of native BF16 rows from the read-only mmap.
    if resident:net.blocks.to(dev);net.norm.to(dev)
    print('text writer',BENCH,dev,start,limit,resident,stamp())
    for k in range(start,limit):
        f=textfile(k)
        if f.with_suffix('.ok').exists():continue
        indices=order[k*128:(k+1)*128]
        words=[prompts[i] for i in indices]
        ids,mask=tokenizer(words,return_mask=True,add_special_tokens=True)
        x=net.dropout(net.token_embedding(ids)).to(dev)
        m=mask.bool().to(dev)
        for mod in [*net.blocks,net.norm]:
            if not resident:
                cpu=mod.state_dict();mod.to(dev)
            for a in range(0,len(x),16):
                sl=slice(a,a+16)
                y=mod(x[sl],m[sl],pos_bias=None) if mod is not net.norm else mod(x[sl])
                x[sl].copy_(y)
            if not resident:mod.load_state_dict(cpu,strict=True,assign=True)
        x=net.dropout(x)
        require(torch.isfinite(x).all().item() and m.any(dim=1).all().item(),'nonfinite text')
        starts=mask.sum(1).cumsum(0).cpu()
        payload=dict(id=indices.copy(),words=sig(words),plan=meta['order'],mask=mask.bool(),ends=starts,packed=x[m].cpu().contiguous())
        if k==0:
            # Check the streamed encoder against the official forward (with the same on-device blocks).
            handles=[]
            if not resident:
                def hooks(layer):
                    src=layer.state_dict()
                    def before(mod,args):mod.to(dev)
                    def after(mod,args,out):mod.load_state_dict(src,strict=True,assign=True)
                    handles.extend([layer.register_forward_pre_hook(before),layer.register_forward_hook(after)])
                for layer in [*net.blocks,net.norm]:hooks(layer)
            def move_embedding(mod,args,out):return out.to(dev)
            handles.append(net.token_embedding.register_forward_hook(move_embedding))
            ref=net(ids[:16],m[:16])
            for handle in handles:handle.remove()
            require(torch.equal(x[:16].view(torch.int16),ref.view(torch.int16)),'native text changed')
            write(C/'text_reference.json',dict(byte_equal=True,context=tensor_hash(ref),words=words[:2],plan=meta['order'],shape=list(ref.shape)),True)
        publish(f,payload,verify=False)
        seconds=time.monotonic()-t0
        report=dict(written=k+1,total=total,gate=gate,per_s=(k+1-start)*128/seconds,wall_s=seconds,beijing=stamp(),**gpu_meta())
        write(R/'text.json',report)
        if k%10==0 or k+1 in (gate,limit):print('text',report)
        if (R/'release').exists():return

@lru_cache(1)
def offsets():return np.load(P/'text_offsets.npy')
@lru_cache(maxsize=None)
def block(k):
    f=textfile(int(k))
    while not f.with_suffix('.ok').exists():
        if (R/'release').exists():raise InterruptedError('released before text data')
        time.sleep(2)
    return checked(f)
def features(ids):
    context=torch.zeros(len(ids),128,4096,dtype=torch.bfloat16)
    mask=torch.empty(len(ids),128,dtype=torch.bool)
    for j,offset in enumerate(offsets()[ids]):
        require(offset>=0,'unplanned text')
        k,i=divmod(int(offset),128)
        data=block(k);a=int(data['ends'][i-1]) if i else 0;b=int(data['ends'][i])
        mask[j]=data['mask'][i]
        context[j,mask[j]]=data['packed'][a:b]
    return context,mask
if __name__=='__main__':
    with locked(R/'text.lock',False):compute(int(sys.argv[1]),'resident' in sys.argv)
