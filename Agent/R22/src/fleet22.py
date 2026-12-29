"""Resident B1 server with bounded parallel native simulator children, one request per graph."""
import threading,traceback
from common22 import *
import sim22 as s
import sim20 as r
import journal22 as journal
import render22
import text22

def admission(dev,phase,token):
    import torch,model22
    phase_check()
    check(render22.passed(dev),'missing rendering gate')
    if phase!='collect':
        from release22 import verify
        verify(formal=phase=='formal')
    obs,text,scene=s.probe(dev)
    eng=model22.Engine(None if phase=='collect' else D/'weights/heads.pt',encode_fn=text22.text,compact=True)
    proof=eng.prepare(obs,text,scene)
    check(proof['R20_engineering'] and proof['status']=='PASS' and len(proof['paths'])==61,'engineering reference')
    for i in range(61):
        pk=proof['paths'][str(i)]
        check([x[0] for path in pk['reads'] for x in path]==sum(s.slots(i),[]),'physical admission')
    proof_file='checks/model-'+('collect' if phase=='collect' else 'deploy')+'.json'
    put(proof_file,proof,True)
    gate=dict(status='PASS',collection=ident(),uuid=dev['uuid'],device=dev['id'],pid=os.getpid(),
              birth=birth(os.getpid()),phase=phase,proof=sha(proof_file),scene=sig(scene),token=token,
              render=sha(render22.receipt(dev)),peak_mib=torch.cuda.max_memory_reserved()//2**20)
    if phase!='collect':
        old=read('checks/model-collect.json')
        check({k:v for k,v in old.items() if k!='dispatch'}==
              {k:v for k,v in proof.items() if k!='dispatch'},'frozen model changed')
        gate['deployment']=sha('plans/deployment.json')
    path='checks/admissions/'+token+'.json'
    put(path,gate,True)
    att=dict(collection=ident(),admission=sha(path),token=token)
    if phase!='collect':att.update(deployment=gate['deployment'])
    return eng,att

def stopped(token):
    return Path('state/STOP').exists() or Path('state/drain-'+token).exists()

def work(eng,dev,phase,anchors,att,item):
    check(item['pid']==os.getpid() and item['token']==att['token'] and item['collection']==ident(),'dispatch signature')
    mode=item['mode']
    j=item['j']
    split=item['split']
    rows=[r.roots(item['cell'],split)[i] for i in item['indices']]
    if phase=='collect':
        check(mode in s.FORK and split in ('train','dev'),'collection only')
        if mode in ('F','S'):
            p=read('checks/preflight.json')
            check(p['status']=='PASS' and p['collection']==ident() and
                  fingerprint(p['receipts'])==p['receipts'],'preflight required')
            att=dict(att,preflight=sha('checks/preflight.json'))
    elif phase=='reload':
        check(split=='engineering' and mode=='Adaptive' and item['cell']==1 and item['indices']==[0],'isolated run')
    else:
        check(phase=='formal' and split=='official' and mode==os.environ['R22_EXPLICIT_EVAL'] and
              mode in s.ONLINE and read('checks/ready.json')['status']=='READY_FOR_EVAL','formal disabled')
    with contextlib.ExitStack() as stack:
        for row in rows:
            p=s.file_for(mode,row,j)
            check(stack.enter_context(lock('claim/'+mode+'-'+p.stem)) and not p.exists(),'existing key '+str(p))
        counts=eng.budget.counts if eng.budget is not None else None
        renderer=DEV[item['renderer']]
        check(render22.passed(renderer),'rendering signature')
        att=dict(att,model_device=dev,renderer=renderer,render_receipt=sha(render22.receipt(renderer)))
        s.run(renderer,rows,mode,j,eng.predict,att,anchors,counts,lambda:stopped(att['token']))

def worker(i,phase):
    dev=DEV[i]
    token=os.environ['R22_TOKEN']
    check(phase in ('collect','reload','formal'),'worker phase')
    eng,att=admission(dev,phase,token)
    anchors=journal.index() if phase=='collect' else {}
    if phase=='collect' and Path('checks/preflight.json').exists():journal.preflight(anchors)
    ready=Path('state/'+token+'.ready')
    pool={}
    idle=time.time()
    def lane(file,item):
        try:work(eng,dev,phase,anchors,att,item)
        except Exception:
            error=traceback.format_exc()
            print(error,flush=True)
            log('logs/issues.jsonl',error=error,job=item)
            put('state/issue-'+token+'.json',dict(error=error,job=item,when=time.time()))
            Path('state/drain-'+token).touch()
        finally:file.unlink(missing_ok=True)
    put(ready,dict(pid=os.getpid(),birth=birth(os.getpid()),**att))
    try:
        while True:
            pool={k:t for k,t in pool.items() if t.is_alive()}
            if not stopped(token):
                for file in Path('state/dispatch').glob(token+'-*.json'):
                    if file in pool:continue
                    item=read(file)
                    t=threading.Thread(target=lane,args=(file,item))
                    pool[file]=t
                    t.start()
            if pool:idle=time.time()
            elif stopped(token) or time.time()-idle>180:break
            time.sleep(.75)
    finally:
        ready.unlink(missing_ok=True)
        for t in pool.values():t.join()

if __name__=='__main__':
    i=int(sys.argv[1])
    with lock('gpu-'+DEV[i]['uuid']) as ok:
        check(ok,'R22 GPU claim')
        worker(i,sys.argv[2])
