from common24 import *
import text24,render24,sim24,episode24,threading,traceback
def worker(i):
    import engine24,torch
    dev=DEV[i]
    check(render24.passed(dev) and torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==dev['uuid'],'render gate or binding')
    check(read('checks/assets.json')['signature']==ident(),'assets')
    token=os.environ['R24_TOKEN']
    obs,text,scene=sim24.probe(dev)
    eng=engine24.Engine(encode_fn=text24.text)
    proof=eng.prepare(obs,text,scene)
    check(proof['status']=='PASS' and {k:v['slots'] for k,v in proof['paths'].items()}==read('plans/protocol.json')['slots'],'GPU slot proof')
    p='checks/proofs/'+token+'.json'
    put(p,proof,True)
    gate='checks/admissions/'+token+'.json'
    g=dict(status='PASS',signature=ident(),token=token,device=i,uuid=dev['uuid'],pid=os.getpid(),birth=birth(os.getpid()),
           proof=sha(p),render=sha(render24.receipt(dev)),peak_mib=torch.cuda.max_memory_reserved()//2**20,
           code=fingerprint(['src/'+n+'24.py' for n in ['engine','service','sim','paths','bridge','episode','model','text']]),
           torch=str(torch.__version__),cuda=torch.version.cuda,started=now())
    put(gate,g,True)
    att=dict(signature=ident(),admission=sha(gate),token=token,model_device=dev,producer_pid=g['pid'],birth=g['birth'])
    ready=Path('state/'+token+'.ready')
    put(ready,att)
    def stopped():return Path('state/drain-'+token).exists()
    def run_one(file,item):
        try:
            check(item['pid']==os.getpid() and item['token']==token and item['signature']==ident(),'stale dispatch')
            mode=item['route']
            if item['split']=='official':
                check(mode in ('S','F','D') and read('checks/ready.json')['signature']==ident(),'formal disabled')
            else:check(item['split']=='engineering' and mode=='P' and item['indices']==[0] and item['cell']==0,'engineering only')
            renderer=DEV[item['renderer']]
            check(render24.passed(renderer),'renderer')
            with contextlib.ExitStack() as stack:
                for idx in item['indices']:
                    k=sim24.r.key(sim24.r.roots(item['cell'],item['split'])[idx])
                    check(stack.enter_context(lock('claim/'+mode+'-'+k)) and not episode24.receipt(mode,k).exists(),'duplicate claim')
                episode24.run(item,eng,dict(att,renderer=renderer,render_receipt=sha(render24.receipt(renderer))),
                              lambda:stopped() or Path('state/stop-'+item['attempt']).exists())
        except Exception as ex:
            error=traceback.format_exc()
            print(error,flush=True)
            issue=dict(error=error,job=item,when=time.time(),infrastructure=isinstance(ex,(EOFError,TimeoutError,ConnectionError,BrokenPipeError)))
            log('logs/issues.jsonl',**issue)
            put('state/issues/'+item['attempt']+'.json',issue)
        finally:
            file.unlink(missing_ok=True)
    pool={}
    try:
        while True:
            pool={k:v for k,v in pool.items() if v.is_alive() or k.exists()}
            if not stopped():
                for file in Path('state/dispatch').glob(token+'-*.json'):
                    if file in pool:continue
                    item=read(file)
                    t=threading.Thread(target=run_one,args=(file,item))
                    pool[file]=t
                    t.start()
            elif not pool:break
            time.sleep(.25)
    finally:
        ready.unlink(missing_ok=True)
        for t in pool.values():t.join()
if __name__=='__main__':
    i=int(sys.argv[1])
    with lock('model-'+DEV[i]['uuid']) as ok:
        check(ok,'model in use')
        worker(i)
