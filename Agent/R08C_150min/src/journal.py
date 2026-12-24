"""One verified four-slot wave per immutable file. Hold configuration lock for the entire transaction."""
import hashlib,json,os,fcntl,signal,uuid,math
from pathlib import Path
from paths import need
from contextlib import contextmanager
def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'),ensure_ascii=False).encode()
def hashobj(x):
    return hashlib.sha256(encode(x)).hexdigest()
def syncdir(p):
    fd=os.open(p,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def locked_asset(p,data):
    """Install if absent, demand identical bytes if present."""
    p=Path(p)
    if not p.exists():
        tmp=p.with_name('.'+p.name+'.'+uuid.uuid4().hex)
        with tmp.open('xb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        need(tmp.read_bytes()==data,'temporary bytes')
        os.link(tmp,p);syncdir(p.parent)
        tmp.unlink();syncdir(p.parent)
    need(p.read_bytes()==data,('frozen asset changed',p))
def unique(obj):
    d=dict(obj);need(len(d)==len(obj),'duplicate JSON key')
    return d
def decode(b):
    return json.loads(b,object_pairs_hook=unique)
def validate_slots(wave,rows,plan):
    need(type(wave) is int and 0<=wave<len(plan)//4 and len(rows)==4,'wave')
    for j,r in enumerate(rows):
        for field,v in plan[4*wave+j].items():
            need(r[field]==v and type(v)==type(r[field]),(field,wave,j))
        need(type(r['success'])==bool,'invalid success')
        for field in ('stabilized_state_hash','first_frame_hash','actions_hash'):
            need(len(r[field])==64 and all(x in '0123456789abcdef' for x in r[field]),field)
        cap=700 if r['suite']=='long' else 400
        n=r['steps'];q=r['requests']
        need(type(n) is int and type(q) is int and 0<n<=cap and (n+9)//10==q,'budget')
        need(r['terminal']==('success' if r['success'] else 'timeout') and (r['success'] or n==cap),'terminal')
        need(len(r['planning_hashes'])==q and all(len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in r['planning_hashes']),'requests')
        need(r['batches']==[4]*q,'B4')
def validate_batches(rows,batches):
    need(len(batches)==max(r['requests'] for r in rows),'batch count')
    for j,b in enumerate(batches):
        mask=[j<r['requests'] for r in rows]
        need(b['size']==4 and b['active']==mask and b['padding']==4-sum(mask),'mask')
        need(len(b['requests_ms'])==4 and math.isfinite(b['latency_ms']) and b['latency_ms']>=0,'batch timing')
        for active,ms in zip(mask,b['requests_ms']):
            need((active and ms is not None and math.isfinite(ms) and ms>=0) or (not active and ms is None),'placeholder')
def same_outcome(r):
    return {k:r[k] for k in ('suite','task_id','init_state','wave','slot','stabilized_state_hash','first_frame_hash','planning_hashes','actions_hash','terminal','steps','success','requests','batches','first_action_hash','command_hashes','noise_seed','noise_hash') if k in r}
def dispatch(active,real,pad,fn):
    need(len(active)==len(real)==4 and any(active) and all(type(m) is bool for m in active),'invalid mask')
    for i in range(4):need(active[i]==(real[i] is not None),'missing active request')
    batch=[real[i] if a else pad(i) for i,a in enumerate(active)]
    result=fn(batch)
    need(len(result)==4,'wrong output shape')
    return [result[i] if a else None for i,a in enumerate(active)]
class Journal:
    def __init__(self,root,signature,plan):
        self.root=Path(root)
        need(self.root.resolve().is_relative_to(Path.cwd()) and not self.root.is_symlink(),'root')
        self.root.mkdir(parents=True,exist_ok=True)
        need(all(signature.get(k) for k in ['id','config','protocol','topology','weights','code','plan']),'signature')
        self.signature=signature.copy();self.plan=plan;self.lock=None
    @contextmanager
    def exclusive(self):
        with (self.root/'config.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.lock=lock
            try:
                locked_asset(self.root/'signature.json',encode(self.signature))
                yield self
            finally:self.lock=None
    def record(self,w,rows,batches):
        validate_slots(w,rows,self.plan);validate_batches(rows,batches)
        for r in rows:
            need(r['protocol_hash']==self.signature['protocol'] and r['id']==self.signature['id'],'configuration')
        body=dict(wave=w,signature=self.signature,results=rows,slot_hashes=list(map(hashobj,rows)),batches=batches)
        return dict(body=body,sha256=hashobj(body))
    def checked(self,w,p):
        b=p.read_bytes();data=decode(b)
        want=self.record(w,data['body']['results'],data['body']['batches'])
        need(encode(want)==b,('invalid commit',p))
        return want
    def recover(self):
        need(self.lock,'lock')
        out={}
        for p in sorted(self.root.glob('wave-*.json')):
            w=int(p.stem.split('-')[1])
            need(p.name==f'wave-{w:04d}.json' and w not in out and not p.is_symlink(),'wave filename')
            out[w]=self.checked(w,p)['sha256']
        return out
    def partial(self,w,slot,row=None):
        need(self.lock and 0<=slot<4 and 0<=w<len(self.plan)//4,'slot')
        p=self.root/f'seen-{w:04d}-{slot}.json'
        if row is not None:
            need(row['wave']==w and row['slot']==slot,'seen')
            locked_asset(p,encode(same_outcome(row)))
        return decode(p.read_bytes()) if p.exists() else None
    def commit(self,w,rows,batches,fault=lambda _:None):
        need(self.lock,'lock')
        p=self.root/f'wave-{w:04d}.json'
        need(not p.exists() and not p.is_symlink(),'already committed')
        obj=self.record(w,rows,batches)
        for i,r in enumerate(rows):
            old=self.partial(w,i)
            if old is not None:need(same_outcome(r)==old,('changed on replay',w,i))
        tmp=self.root/('.pending-'+uuid.uuid4().hex)
        with tmp.open('xb') as f:
            f.write(encode(obj));f.flush();fault('written');os.fsync(f.fileno())
        self.checked(w,tmp);fault('before')
        # link is an atomic no-replace install on this filesystem.
        os.link(tmp,p);syncdir(self.root);fault('after')
        tmp.unlink();syncdir(self.root)
        return obj['sha256']
