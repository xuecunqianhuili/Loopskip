"""Complete waves only. Never consume G3 measurements for the formal counts."""
import os,time,fcntl
from pathlib import Path
import waves
from journal import Journal,same_outcome,encode,hashobj
from runner import permit
from guard import read,atomic
from policy import pad
from paths import need
def evaluate(job,policy,workers,plan,ids,info):
    sig=job['signature'];stage=job['stage'];slot=job['worker']
    spec=policy.x
    def wave(w,j):
        permit()
        part=plan[4*w:4*w+4]
        need(len(part)==4 and all(r['worker']==slot for r in part),'worker')
        rows,batches=waves.run_wave(spec,part,workers,policy,pad,permit,sig,j.partial)
        permit()
        return rows,batches
    info['ready']=time.time()
    if stage in ('pass1','pass2'):
        path=Path(job['trial'])/('recovery-'+str(slot))
        first=stage=='pass1'
        evidence=[]
        with Journal(path,sig,plan).exclusive() as j:
            prior=j.recover()
            need(list(prior)==([] if first else [ids[0]]),'real restart cursor')
            for k,w in enumerate(ids):
                rows,batches=wave(w,j)
                if (first and k==0) or (not first and k>0):j.commit(w,rows,batches)
                evidence.extend(map(same_outcome,rows))
            final=j.recover()
            need(set(final)==set(ids[:1] if first else ids),'recovery regression')
        info.update(evidence=evidence,prior=prior,recovered=final)
        return
    need(stage=='formal','stage')
    j=Journal('checkpoints/'+spec['id'],sig,plan)
    fd=job['lockfd']
    need(os.path.samestat(os.fstat(fd),os.stat(j.root/'config.lock')),'wrong lock')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    need(read(j.root/'signature.json')==sig,'signature')
    j.lock=os.fdopen(os.dup(fd),'a+')
    info.update(commits={},active=0.)
    for w in job['todo']:
        start=time.time()
        rows,batches=wave(w,j)
        if spec['id']!='A4':
            ref=Path('checkpoints/A4')/f'wave-{w:04d}.json'
            if ref.exists():
                controls=read(ref)['body']['results']
                for r,c in zip(rows,controls,strict=True):
                    need(all(r[k]==c[k] for k in ('stabilized_state_hash','first_frame_hash')),('A4 pairing',w,r['slot']))
        digest=j.commit(w,rows,batches)
        finish=time.time()
        info['commits'][w]=digest
        info['active']+=finish-start
        atomic(j.root/f'clock-{w:04d}.json',dict(wave=w,worker=slot,started=start,ended=finish,hash=digest))
        import torch
        atomic(Path(job['output']).with_name('memory-'+str(slot)+'.json'),dict(peak_bytes=torch.cuda.max_memory_allocated(),ready=info['ready']))
        print('committed',spec['id'],w,round(finish-start,2),flush=True)
    j.lock.close()
