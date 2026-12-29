from common20 import *
import textserver19 as t
import secrets,threading
def configure(idx):
    t.CONTROL=D/'state/text'/str(idx)
    t.CONTROL.mkdir(mode=0o700,exist_ok=True)
    t.write=put
def live():
    records=[]
    for f in (D/'state/text').glob('*/text_ready.json'):
        try:
            s=read(f)
            if s['entry']==t.SOURCE and s['protocol20']==sha('plans/protocol.json') and t._birth(s['pid'])==s['birth'] and Path(s['socket']).stat().st_ino==s['inode'] and not (f.parent/'stop_text').exists():records.append(s)
        except (OSError,ValueError,KeyError):pass
    return records
def main(idx):
    import torch,policy13 as p
    from loopedwam.data.text import PromptEncoder,DEFAULT_PROMPT
    from graphtext19 import GraphPrompt
    configure(idx)
    uid=DEV[idx]['uuid']
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uid,'T5 identity')
    device=torch.device('cuda:0')
    enc=PromptEncoder(WAN,device,None)
    p.load_streaming_t5(enc,device,resident=True)
    prompts=[DEFAULT_PROMPT.format(task=x) for x in ['unlocked_waist move the cup','unlocked_waist close the drawer']]
    graph=GraphPrompt(enc,prompts[0]);proof=[]
    for prompt in prompts*2:
        a=t._encode(enc,prompt)[0];b=t._encode(graph,prompt)[0]
        check(a==b,'T5 graph drift');proof.append(hashlib.sha256(a).hexdigest())
    meta=dict(uuid=uid,idx=idx,protocol20=sha('plans/protocol.json'),proof=proof,peak=torch.cuda.max_memory_reserved()//2**20)
    put('checks/t5-%d.json'%idx,meta)
    t._serve(graph,meta,secrets.token_hex(16))
def text(prompt):
    import torch
    items=live()
    check(items,'no text service')
    which=(os.getpid()+time.monotonic_ns())%len(items)
    for s in items[which:]+items[:which]:
        try:buf,proof=t._transfer(s,prompt.encode(),90);break
        except (OSError,EOFError):continue
    else:raise ConnectionError('T5 disconnected')
    pair=(torch.frombuffer(buf,dtype=torch.bfloat16,count=128*4096).reshape(128,4096),torch.frombuffer(buf,dtype=torch.bool,offset=t.CONTEXT_BYTES))
    return pair,proof
if __name__=='__main__':
    k=int(sys.argv[1])
    with lock('text-'+str(k)) as ok:
        if ok:main(k)
