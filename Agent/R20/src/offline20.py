from common20 import *
from concurrent.futures import ThreadPoolExecutor
import numpy as np,demo
def signature(phase):
    files=['plans/protocol.json','plans/demo.json','checks/demo_forward.json','src/model20.py','src/text20.py','src/offline20.py','src/demo.py']
    if phase=='fill':files+=['plans/missing_pairs.jsonl','plans/oof.npz','checks/propose.json']
    b={p:sha(p) for p in files}
    put('plans/labels-'+phase+'.json',b,True)
    return sig(b)
def jobs(phase):
    if phase=='fill':
        rows=[dict(demo.rows_cached[int(r['key'])],paths=[r['u']]) for r in map(json.loads,Path('plans/missing_pairs.jsonl').read_bytes().splitlines())]
    else:rows=demo.rows(phase)
    count={'train':32,'dev':12,'fill':32}[phase]
    for j in range(0,len(rows),count):
        yield Path('labels')/phase/('%05d.npz'%j),rows[j:j+count]
def npz(f,**data):put(f,lambda h:np.savez(h,**data),True)
def one(row,eng):
    d=demo.read(row)
    o={'video.ego_view':d['image'][None],'annotation.human.coarse_action':d['text']}
    j=0
    for k,n in demo.groups:o['state.'+k]=d['state'][None,j:j+n];j+=n
    pair,proof=eng.encode(d['text'])
    return o,d,pair,proof
def label(rows,eng,pool,phase):
    import torch,paths19
    x=[];es=[];z=[];tx=[];t5=[];dur=[]
    fut=pool.submit(one,rows[0],eng)
    for i,row in enumerate(rows):
        begin=time.monotonic()
        obs,d,pair,proof=fut.result()
        if i+1<len(rows):fut=pool.submit(one,rows[i+1],eng)
        target=eng.base.normalizer['action'].forward(torch.from_numpy(d['action']))
        check(target.shape==(12,29),'target')
        with torch.inference_mode(),torch.cuda.stream(eng.stream):
            eng.load(obs,d['text'],pair)
            out=torch.stack([eng.graphs[u].run()[-1][0] for u in row['paths']]).cpu()
            check(out.shape==(len(row['paths']),32,29) and torch.isfinite(out).all(),'candidate')
            xx=eng.x[0].cpu().numpy()
            check(xx.shape==(7197,) and np.isfinite(xx).all(),'feature')
            x.append(xx)
            err=(out[:,:12,:]-target).abs().mean((1,2))
            es.append(err.numpy());z.append(hashlib.sha256(out.numpy().tobytes()).hexdigest())
            if i==0 and phase!='fill':
                # Independently reconstruct the actual command prefix through R19A GR1 packaging.
                from model20 import cmd
                for a in range(2):
                    _,commands=cmd(eng.base,out[a:a+1])
                    raw=np.concatenate([commands['action.'+k][0] for k,n in demo.groups],axis=1)
                    back=(torch.from_numpy(raw)*eng.base.normalizer['action'].scale+eng.base.normalizer['action'].offset)
                    check(torch.allclose(back,out[a,:12],rtol=1e-5,atol=2e-5),'coordinate conversion')
                    check(abs((back-target).abs().mean().item()-err[a].item())<2e-5,'prefix error')
        tx.append(proof['output_sha256']);t5.append(proof['encode_s']);dur.append(time.monotonic()-begin)
    return dict(x=np.stack(x),E=np.stack(es),pred_sha=z,text_sha=tx,text_s=t5,wall_s=dur,
        key=[str(r['id']) for r in rows],task=[r['task'] for r in rows],ep=[r['episode'] for r in rows],
        fold=[r['fold'] for r in rows],u=np.array([r['paths'] for r in rows],np.int64))
def run(phase):
    from model20 import Engine
    import torch
    demo.rows_cached=demo.rows()
    phases=['fill'] if phase=='fill' else ['train','dev']
    eng=Engine();proof=eng.prepare(*demo.obs(0))
    check(proof==read('checks/demo_forward.json'),'GR1 replay changed')
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    put('checks/offline-'+uid+'.json',dict(proof=sig(proof),peak=torch.cuda.max_memory_reserved()//2**20))
    with ThreadPoolExecutor(1) as pool:
        for kind in phases:
            s=signature(kind)
            for path,rows in jobs(kind):
                if path.is_file():continue
                if Path('state/STOP').exists() or Path('state/drain-'+os.environ['R20_JOB']).exists():return
                with lock(kind+path.stem) as own:
                    if not own or path.is_file():continue
                    start=time.time();data=label(rows,eng,pool,kind)
                    npz(path,signature=s,device=uid,**data)
                    log('logs/labels.jsonl',dict(file=str(path),n=len(rows),candidates=data['u'].size,start=start,end=time.time(),text_s=sum(data['text_s']),uid=uid,pid=os.getpid(),sha=sha(path),peak=torch.cuda.max_memory_reserved()//2**20))
                    print(now(),path,len(rows),round(time.time()-start,3))
def merge(kind):
    demo.rows_cached=demo.rows()
    s=signature(kind)
    data=[];proof={}
    for path,rows in jobs(kind):
        with np.load(path,allow_pickle=False) as f:
            check(f['signature'].item()==s and f['key'].tolist()==[str(r['id']) for r in rows] and f['u'].tolist()==[r['paths'] for r in rows],'signed chunk')
            check(np.isfinite(f['E']).all() and np.isfinite(f['x']).all(),'finite labels')
            data.append({k:f[k] for k in ('key','u','E','task','fold','ep','x')})
        proof[str(path)]=sha(path)
    a={k:np.concatenate([d[k] for d in data]) for k in data[0]} if data else {}
    if kind=='fill':
        a={k:a[k].reshape(-1) if a else np.array([],dtype=t) for k,t in [('key','U12'),('u',np.int64),('E',np.float32)]}
    out='labels/'+kind+'.npz'
    npz(out,**a)
    put('checks/labels-'+kind+'.json',dict(count=len(a['key']),candidates=a['u'].size,sha=sha(out),source=s,chunks=proof),True)
if __name__=='__main__':
    if sys.argv[1]=='merge':merge(sys.argv[2])
    else:run(sys.argv[1])
