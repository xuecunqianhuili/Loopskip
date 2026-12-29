"""Idempotent inventory and claims. Formal rows cannot be requested by the default worker."""
from common22 import *
from collections import defaultdict,Counter
import journal22 as journal
import sim22 as s
import sim20 as r

def anchor_job(a,mode):
    return (mode,a['task'],a['split'],a['j'],a['index'])

def assigned(job):
    return [(job['mode'],job['cell'],job['split'],job['j'],i) for i in job['indices']]

def key(job):
    m,c,sp,j,i=job
    return r.key(r.roots(c,sp)[i])+('-'+str(j) if j>=0 else '')

def receipt(job):
    m,c,sp,j,i=job
    return s.file_for(m,r.roots(c,sp)[i],j)

class Ledger:
    def __init__(self,formal=None,pulse=None):
        self.formal=formal
        self.a=journal.index()
        self.done={}
        self.counters=Counter({k:0 for k in ('F','S','null','U')})
        self.by_split=Counter()
        self.signed_delta=defaultdict(Counter)
        self.delta_roots=defaultdict(set)
        self.completed={}
        self.official_done={}
        self.pre=[anchor_job(self.a[k],m) for m in ('null','U') for k in read('plans/preflight.json')['checks']]
        self.work=[anchor_job(self.a[j['key']],j['branch']) for j in
                   map(json.loads,Path('collection/queue.jsonl').read_bytes().splitlines())]
        self.cold=[('Adaptive',1,'engineering',-1,0)]
        self.test=[]
        if formal:
            from release22 import verify
            check(formal in s.ONLINE,'formal method')
            verify(True)
            self.test=[(formal,c,'official',-1,i) for c in range(24) for i in range(50)]
        self.files={receipt(j):j for j in self.pre+self.work+self.cold+self.test}
        self.dirs={p.parent for p in self.files}
        check(len(self.files)==len(self.work)+7+len(self.test),'repeated keys')
        if Path('checks/preflight.json').exists():journal.preflight(self.a)
        self.scan(pulse)
    def scan(self,pulse=None):
        for folder in self.dirs:
            for p in folder.glob('*.json'):
                if pulse:pulse()
                st=p.stat()
                stamp=(st.st_ino,st.st_size,st.st_mtime_ns)
                if self.done.get(p)==stamp:continue
                check(p not in self.done and p in self.files,'unexpected key or replaced receipt '+str(p))
                j=self.files[p]
                m,c,sp,idx,i=j
                if sp in ('train','dev'):
                    d=journal.validate(self.a[p.stem],m,quick=m in ('F','S'))
                else:
                    d=signed(p)
                    check(d['mode']==m and d['collection']==ident() and d['deployment']==sha('plans/deployment.json'),'deployment drift')
                    tr=signed(s.tracefile(d['sim_trace']))
                    check(sig(tr)==d['sim_trace'],'trace identity')
                    s.check_trace(d,tr,r.roots(c,sp)[i])
                self.done[p]=stamp
                if sp=='official':
                    self.official_done[j]=d['finished']
                if sp!='engineering':self.counters[m]+=1
                if m in ('F','S'):
                    self.by_split[sp]+=1
                    self.completed[j]=d['finished']
                    for ref in ('A','R42'):
                        group=(sp,m,ref)
                        delta=int(d['success'])-self.a[p.stem][ref]
                        self.signed_delta[group][delta]+=1
                        if delta:self.delta_roots[group].add(d['root'])
        if len(self.done)==0:return
        check(all(p.exists() for p in self.done),'committed key disappeared')
    def progress(self):
        # Descriptive counters only. Scheduling and fitting never inspect these deltas.
        def stats(sp,m,ref):
            x=self.signed_delta[sp,m,ref]
            return dict(measured=sum(x.values()),positive=x[1],negative=x[-1],zero=x[0],
                        nonzero_roots=len(self.delta_roots[sp,m,ref]))
        return {sp:{m+'_minus_'+ref:stats(sp,m,ref) for m in ('F','S') for ref in ('A','R42')}
                for sp in ('train','dev')}
    def stage(self):
        if self.formal:
            return ('formal',self.test) if any(receipt(j) not in self.done for j in self.test) else ('formal_done',[])
        if any(receipt(j) not in self.done for j in self.pre):return 'preflight',self.pre
        if not Path('checks/preflight.json').exists():
            files=[str(receipt(j).relative_to(D)) for j in self.pre]
            for j in self.pre:journal.validate(self.a[key(j)],j[0])
            put('checks/preflight.json',dict(collection=ident(),status='PASS',receipts=fingerprint(files)),True)
            journal.preflight(self.a)
        if len(self.completed)<len(self.work):return 'collect',self.work
        if not Path('checks/records.json').exists():return 'pack',[]
        if not Path('checks/budget_reload.json').exists():return 'fit',[]
        if not Path('plans/deployment.json').exists():return 'seal',[]
        if receipt(self.cold[0]) not in self.done:return 'reload',self.cold
        if not Path('checks/ready.json').exists():return 'certify',[]
        from release22 import verify
        verify(True)
        return 'READY_FOR_EVAL',[]
    def candidates(self,work,busy):
        groups=defaultdict(list)
        for j in work:
            if j not in busy and receipt(j) not in self.done:groups[j[:-1]].append(j[-1])
        out=[]
        for (mode,cell,split,j),indices in groups.items():
            batch=[]
            # One native stream per distinct reset sequence, one signed write per episode.
            # Longer streams avoid replaying earlier reset ordinals for subsequent subgroups.
            # A fixed half of the tasks can span one full native reset stream.
            # Keep the rest divisible into two streams for late capacity changes.
            limit=(50 if cell<12 else 25) if split=='official' else 48
            for i in sorted(indices):
                if batch and ((split=='official' and i>batch[-1]+1) or len(batch)>=limit):break
                batch.append(i)
            out.append(dict(mode=mode,cell=cell,split=split,j=j,indices=batch))
        def priority(item):
            ids=item['indices']
            if item['split']=='official':
                # Start complete task streams first, then spend reset overhead on higher ordinals.
                return (ids[0],-len(ids),item['cell'])
            rows=r.roots(item['cell'],item['split'])
            queries=sum(60-rows[i]['anchors'][item['j']] for i in ids)
            # Longest expected streams first. All keys remain in the same fixed queue.
            cost=60*len(ids)+.5*queries+16*(max(ids)+1-len(ids))
            return (-cost,item['cell'],item['j'],ids[0],item['mode'])
        return sorted(out,key=priority)
