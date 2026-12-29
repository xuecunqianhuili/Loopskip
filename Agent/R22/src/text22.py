"""Private R22 B1 text service. Every call uses a fresh graph replay or native layer staging."""
from common22 import *
import textserver19 as t
import render22,secrets

def live():
    records=[]
    for f in (D/'state/text').glob('*/text_ready.json'):
        try:
            s=read(f)
            if (s['entry']==t.SOURCE and s['r22']==ident() and t._birth(s['pid'])==s['birth']
                and Path(s['socket']).resolve().parent==f.parent and Path(s['socket']).stat().st_ino==s['inode']
                and not (f.parent/('stop_text.'+s['instance'])).exists()):
                records.append(s)
        except (OSError,ValueError,KeyError):pass
    return records

def main(i,resident):
    import torch,policy13 as p
    from loopedwam.data.text import PromptEncoder,DEFAULT_PROMPT
    from graphtext19 import GraphPrompt
    phase_check()
    check(render22.passed(DEV[i]),'not admitted for GR1')
    t.CONTROL=D/'state/text'/str(i)
    t.CONTROL.mkdir(mode=0o700,parents=True,exist_ok=True)
    t.write=put
    uid=DEV[i]['uuid']
    check(torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==uid,'T5 UUID')
    device=torch.device('cuda:0')
    enc=PromptEncoder(WAN,device,None)
    p.load_streaming_t5(enc,device,resident=resident)
    prompts=[DEFAULT_PROMPT.format(task=x) for x in ['unlocked_waist move the cup','unlocked_waist close the drawer']]
    service=GraphPrompt(enc,prompts[0]) if resident else enc
    proof=[]
    for prompt in prompts*2:
        a=t._encode(enc,prompt)[0]
        b=t._encode(service,prompt)[0]
        check(a==b,'T5 drift')
        proof.append(hashlib.sha256(a).hexdigest())
    check(proof==read(OLD/'checks/t5-2.json')['proof'],'T5 differs from R20')
    meta=dict(uuid=uid,idx=i,r22=ident(),proof=proof,peak=torch.cuda.max_memory_reserved()//2**20,
              resident=resident,token=os.environ['R22_TOKEN'])
    put('checks/text/'+meta['token']+'.json',meta,True)
    t._serve(service,meta,secrets.token_hex(16))

def text(prompt):
    import torch
    items=live()
    check(items,'no R22 text service')
    server=items[time.monotonic_ns()%len(items)]
    buf,proof=t._transfer(server,prompt.encode(),90)
    return (torch.frombuffer(buf,dtype=torch.bfloat16,count=128*4096).reshape(128,4096),
            torch.frombuffer(buf,dtype=torch.bool,offset=t.CONTEXT_BYTES)),proof

if __name__=='__main__':
    i=int(sys.argv[1])
    with lock('gpu-'+DEV[i]['uuid']) as ok:
        check(ok,'device acquired by another R22 process')
        main(i,sys.argv[2]=='resident')
