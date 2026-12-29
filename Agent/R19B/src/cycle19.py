"""One iteration of the R19B controller. CPU steps and each independent GPU tree hold their own leases."""
from resource19 import *
from reports19 import publish
from job19 import release
import numpy as np
def running():
    entries=[]
    for p in CONTROL.glob('*.active'):
        try:
            x=read(p)
            if owner(CONTROL/(p.stem+'.lock'),held()):entries.append(x)
            elif not proc(x['pid']):p.unlink(missing_ok=True)
        except FileNotFoundError:pass
    return entries
def inspect(d,m):
    cmd=[sys.executable,'-B','src/eval19.py','inspect',d,m]
    return json.loads(subprocess.check_output(cmd,cwd=B,env=dict(env(d),CUDA_VISIBLE_DEVICES=''),timeout=25))
def tick():
    rows=live()
    obs=read(CONTROL/'inventory.json')
    idle,reserved=priority(rows)
    log(B/'logs/physical.jsonl',dict(time=stamp(),devices=rows,free_for_B=idle,peer_priority=reserved))
    active=running()
    issues={d:[] for d in DOMAINS}
    evs={d:{} for d in DOMAINS}
    requests=[]
    submitted=set()
    plans={}
    def job(d,k):
        return next((x for x in active if x['domain']==d and x['kind']==k),None)
    def available(d,k):
        if (d,k) in submitted or job(d,k) or owner(CONTROL/(d+'-'+k+'.lock'),held()):return False
        last=maybe(B/d/'run'/(k+'.last.json'),{})
        if last.get('rc'):
            gap=time.time()-last['end_time']
            if last['rc']!=75:issues[d].append(f"{k} 退出码 {last['rc']}，见 {last['log']}")
            if gap<(75 if last['rc']==75 else 600):return False
            if last['rc']==65 and k in ('F3','F10850'):
                if not any(p.stat().st_mtime>last['end_time'] for p in [B/'src/eval19.py',PEER/'handoff'/(d+'.protocol.json'),*(B/'eval').glob('*.py')] if p.exists()):return False
        return True
    def start(d,k,ids=None,args=()):
        if not available(d,k):return False
        dev=[dict(id=i,uuid=rows[i]['uuid']) for i in (ids or [])]
        with (B/'logs/supervisors.log').open('a') as logfh:
            p=subprocess.Popen([sys.executable,'-u','-B','src/job19.py',d,k,canonical(dev),*args],
                cwd=B,stdin=subprocess.DEVNULL,stdout=logfh,stderr=subprocess.STDOUT,start_new_session=True)
        submitted.add((d,k))
        print(stamp(),'submit',d,k,p.pid,ids)
        for i in ids or []:idle.remove(i)
        return True
    for x in active:
        if any(dev['id'] in reserved for dev in x['devices']):release(x['domain'],x['kind'],'return to A at reliable boundary')
    for d in DOMAINS:
        root=B/d;r=root/'run';c=root/'checks';ck=root/'checkpoints'
        try:
            # History and scoring can progress independently of any training failure.
            review=root/'review/progress.json'
            if not review.exists() or time.time()-review.stat().st_mtime>100:start(d,'stats')
            if (B/'eval/READY').is_file():
                for m in ('F10850','F3'):
                    a=evs[d][m]=inspect(d,m)
                    if a['state']=='READY' and available(d,m):
                        requests.append((d,m,a))
                    if a['state']=='BLOCKED':issues[d].append(m+' '+a['reason'])
                    if a['state']=='FOLLOW' and d=='robotwin' and a['committed']==a['expected'] and not a['history']['checked']:
                        start(d,'verifyshort')
                    if a['state']=='FOLLOW' and d=='robotwin':
                        issues[d].append(f"R13B 总控 {obs['twin']['controller']} 存活，{obs['twin']['phase']}，仅跟踪")
                    if m=='F10850' and d=='robocasa_gr1' and a.get('phase')=='GR1_COLD_REPLAY':
                        issues[d].append('新协议待双进程冷启动复放')
                    if m=='F10850' and d=='robotwin' and a.get('history',{}).get('committed')==10000 and not a['history']['checked']:
                        if not a['controller_pids']:start(d,'verifyshort')
        except Exception as e:traceback.print_exc();issues[d].append('评测检查 '+repr(e))
        try:
            plan=read(root/'plans/schedule.json')
            end=plan['steps'];tr=job(d,'train')
            try:tip=maybe(ck/'latest.json',{}).get('step',SWITCH)
            except Exception:
                if not tr:start(d,'repair')
                raise
            prog=maybe(r/'progress.json',{})
            n=prog.get('step',SWITCH) if tr else tip
            last=maybe(r/'train.last.json',{})
            if not tr and (not (r/'repaired.json').exists() or (r/'repaired.json').stat().st_mtime<last.get('end_time',0) or n!=prog.get('step',SWITCH)):
                start(d,'repair');continue
            if n>=end:
                if tr:continue
                if not (c/'matrices.json').exists():start(d,'merge')
                elif not (c/'merge.json').exists():
                    if not job(d,'merge') and available(d,'reload'):requests.insert(0,(d,'reload',{}))
                elif not (c/'accept_train.json').exists():start(d,'audit')
                continue
            if not owner(r/'decode.lock',held()):start(d,'decode')
            decoded=maybe(r/'decode.json',{}).get('latest',0)
            txt=read(root/'plans/text.json')
            needed=np.load(root/'plans/text_needed.npy',mmap_mode='r')
            written=maybe(r/'text.json',{}).get('written',0)
            need=int(needed[n])
            checks=all((c/(name+'.json')).is_file() and read(c/(name+'.json'))['status']=='PASS' for name in
                   ['switch','test_storage','cpu_restore']) and (root/'plans/legacy_text_audit.json').is_file()
            if not checks:issues[d].append('等待 CPU 校验')
            if written<need:issues[d].append(f'增量 T5 已完成 {written} / {txt["extra_shards"]} 片，当前批至少需 {need} 片')
            if not tr and not idle:issues[d].append('无可分配空卡，按物理进程和预约复查')
            plans[d]=dict(tr=tr,n=n,end=end,need=need,written=written,extra=txt['extra_shards'],progress=prog,
              waiting_text=written<need,ready=checks and decoded>=n and written>=need and not job(d,'repair'),
              ahead=job(d,'ahead'),text=job(d,'text'),buffer=int(needed[min(n+512,end-1)]))
        except Exception as e:traceback.print_exc();issues[d].append('训练检查 '+repr(e))
    # Train one domain on the first available GPU. Prepare the second before expanding either.
    g,t=DOMAINS
    def textjob(p,partial=False):
        if not idle or p['text'] or p['written']>=p['extra']:return False
        count=min(p['extra'],max(p['written']+256,p['buffer'])) if partial else p['extra']
        return start(t,'text',idle[-1:],['--shards',str(count)])
    waiting=[d for d,p in plans.items() if not p['tr'] and p['ready'] and available(d,'train')]
    tp=plans.get(t)
    if tp and tp['waiting_text'] and idle and (len(idle)>1 or g not in waiting):textjob(tp,len(idle)<=2)
    if len(idle)==1 and len(waiting)==2 and not plans[g]['progress']:waiting=[g]
    for j,d in enumerate(waiting):
        if not idle:break
        nfree=len(idle)-min(len(idle)-1,len(waiting)-j-1)
        if len(waiting)>1 and j==0:nfree=max(1,len(idle)//2)
        if len(plans)>1 and nfree>=4 and requests:nfree-=1
        w=next(w for w in (8,4,2,1) if w<=nfree)
        start(d,'train',idle[:w])
    if tp and tp['written']<tp['buffer']:textjob(tp,len(idle)<=1)
    for d,k,req in requests:
        allowed=[i for i in idle if i in req.get('allowed_gpus',range(8)) and req.get('required_gpu') in (None,i)
                 and rows[i]['free_mib']>=req.get('min_free_mib',0)]
        if allowed:
            preferred=req.get('preferred_gpu')
            start(d,k,[preferred if preferred in allowed else allowed[0]])
    if tp and tp['written']<tp['extra']:textjob(tp)
    # An input bottleneck earns a VAE worker before a larger reduction group.
    for d,p in plans.items():
        if not p['tr']:continue
        x=p['progress']
        if x.get('job')!=p['tr']['job']:continue
        if p['ahead'] and x.get('last_100_cached',0)<.05 and time.time()-p['ahead']['since']>1200:
            release(d,'ahead','lookahead could not keep up')
        if idle and not p['ahead'] and x.get('last_100_wait_fraction',0)>.12 and x.get('raw_wait_s',0)<x.get('wait_and_encode_s',0)*.75:
            start(d,'ahead',idle[-1:])
    order=sorted((d for d in plans if plans[d]['tr']),key=lambda d:-(plans[d]['progress'].get('eta_s') or 0))
    for d in order:
        p=plans[d];tr=p['tr'];w=len(tr['devices'])
        if not w or time.time()-tr['since']<1200 or p['end']-p['n']<500:continue
        missing=[a for a,z in plans.items() if not z['tr'] and (z['ready'] or z['waiting_text']) and a!=d]
        if missing and w>=2 and not idle:
            release(d,'train','share capacity across domains at checkpoint');break
        if len(idle)>=w and w<8 and p['progress'].get('last_100_wait_fraction',1)<.25:
            release(d,'train','expand after checkpoint');break
    if submitted:
        time.sleep(.4)
        active=running()
    publish(rows,active,evs,issues,reserved)
if __name__=='__main__':
    with locked(CONTROL/'cycle.lock',False):tick()
