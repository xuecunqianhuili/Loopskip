"""Single pass under the durable controller. Never load training weights to wait for a job."""
from resource19 import *
from reports19 import publish
from job19 import release
from tune19 import allocate,plan_change,width
import numpy as np
def running():
    active={};h=held()
    for p in CONTROL.glob('*.active'):
        try:
            x=read(p);d=x['domain'];k=x['kind']
            if owner(CONTROL/(p.stem+'.lock'),h) or str(B) in proc(x['pid']):
                x['seconds']=time.time()-x['since']
                active[d,k]=x
            else:
                os.replace(p,CONTROL/(x['job']+'.orphan'))
        except FileNotFoundError:pass
    for d in DOMAINS:
        for k,l in [('decode','decode'),('train','formal'),('text','extra'),('ahead','ahead'),('fill','fill')]:
            pid=owner(B/d/'run'/(l+'.lock'),h)
            if pid and (d,k) not in active:
                active[d,k]=dict(domain=d,kind=k,job='adopted-'+str(pid),pid=pid,devices=[],adopted=True)
    return active
def main():
    parent=owner(CONTROL/'controller.lock',held())
    assert parent and parent==os.getppid() and str(B) in proc(parent)
    rows=live();active=running()
    capacity(rows,active.values())
    free=[g['id'] for g in rows if g['mode']=='Default']
    slots=[g['id'] for j in active.values() for g in j['devices']]
    issues={d:[] for d in DOMAINS}
    planned=[];requests=[];unchanged=[];now=time.time()
    def start(d,k,num=0,args=()):
        if d not in DOMAINS or (CONTROL/(d+'.paused.json')).exists():return
        if (d,k) in active or owner(CONTROL/f'{d}-{k}.lock',held()):return
        last=maybe(B/d/'run'/(k+'.last.json'),{})
        switch=maybe(CONTROL/'cpu_reader_replacement.json',{}) if k=='decode' else {}
        moved=(k=='decode' and last.get('rc')==-15 and switch.get('job')==last.get('job')
               and switch.get('pid')==last.get('pid') and switch.get('enabled') is True)
        if last.get('rc') and not moved and now-last['end_time']<180:
            issues[d].append('失败已记录，等待重验 '+last['job']);return
        need=floor_mib(k,args,d)
        choices=candidates(rows,d,k,args)
        if last.get('oom') and now-last.get('end_time',0)<3600:
            bad={g['id'] for g in last['devices']}
            choices=[i for i in choices if i not in bad or rows[i]['available_mib']>=need+4096]
            choices.sort(key=lambda i:i in bad)
        if num and len(choices)<num:
            issues[d].append(f'{k} 需 {num} 卡，每卡 {need} MiB');return
        dev=[dict(id=i,uuid=rows[i]['uuid']) for i in choices[:num]]
        spend(rows,d,k,args,dev)
        with (B/'logs/launch.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-B','-u','src/job19.py',d,k,canonical(dev),*args],
                cwd=B,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        planned.append(dict(domain=d,kind=k,devices=dev,supervisor=child.pid))
    for d in DOMAINS:
        try:
            p=B/d;c=p/'checks';r=p/'run';ck=p/'checkpoints';plan=read(p/'plans/schedule.json');end=plan['steps']
            livejob=active.get((d,'train'))
            if not livejob and (d,'repair') in active:continue
            try:
                tip=maybe(ck/'latest.json',{})
                n=tip['step'] if (ck/'latest.json').exists() else SWITCH
                assert type(n)==int and SWITCH<=n<=end
                if n>SWITCH:
                    assert tip['file']==f'update_{n:06}.pt' and (ck/tip['file']).is_file()
                elif any(ck.glob('update_*.pt')):raise ValueError('missing latest pointer')
            except (ValueError,KeyError,TypeError,AssertionError) as err:
                issues[d].append('断点索引异常，保留证据并按原步验签修复 '+repr(err))
                if livejob:release(d,'train','index integrity')
                elif (d,'fill') in active:release(d,'fill','index integrity')
                elif (d,'ahead') in active:release(d,'ahead','index integrity')
                else:start(d,'repair')
                continue
            if n==end:
                for k in ['ahead','fill','text']:
                    if (d,k) in active:release(d,k,'endpoint')
                if any((d,k) in active for k in ['train','repair','merge','reload','audit']):continue
                if not (r/'repaired.json').exists() or maybe(r/'repaired.json',{}).get('step')!=end:
                    start(d,'repair')
                elif not (c/'matrices.json').exists():start(d,'merge')
                elif not ((c/'merge.json').exists() and (p/'weights/manifest.json').exists()):start(d,'reload')
                elif not (c/'accept_train.json').exists():start(d,'audit')
                continue
            if not all(maybe(c/(name+'.json'),{}).get('status')=='PASS' for name in ['switch','switch_action','plan_verified','test_storage']):
                issues[d].append('等待断点、采样、动作和存储核验');continue
            dec=maybe(r/'decode.json',{});t=maybe(r/'text.json',{});progress=maybe(r/'progress.json',{})
            livejob=active.get((d,'train'));j=progress.get('step',n) if livejob else n
            if livejob and dec.get('latest',0)<end-1 and (d,'decode') not in active:
                start(d,'decode')
            if livejob:
                if j>=end:continue
                if progress.get('job')!=livejob.get('job'):
                    continue
                if j-SWITCH>=6 and dec.get('latest',0)>j+8 and (d,'ahead') not in active:
                    # Retain the measured cost of an uncached batch after a topology change. Resume
                    # an effective prefetcher before the last sealed packets have been exhausted.
                    wait=progress.get('last_100_wait_fraction',0)
                    old_vae=maybe(r/'ahead.json',{})
                    signature=read(c/'scale.json')['signature']
                    lookahead=30 if progress.get("world",4)>=5 else 20
                    probe=p/'cache/visual'/signature/f'{j+lookahead:06}.ok'
                    if old_vae.get('count',0)>=4 and not probe.exists() and j+lookahead<end:
                        cost=old_vae['encode_s']
                        wait=max(wait,cost/(cost+progress['step_s']))
                    if wait>.16:
                        unchanged.append((wait*(end-j)*GB/max(1,progress['last_100_samples_s']),d))
            else:
                if (d,'fill') in active:
                    release(d,'fill','no trainer');continue
                if (d,'ahead') in active:
                    release(d,'ahead','no trainer');continue
                if (d,'repair') in active:continue
                last=maybe(r/'train.last.json',{})
                marker=r/'repaired.json'
                if (last.get('rc') or progress.get('step',n)>n or (ck/'latest.json').exists() or any(ck.glob('*.ok'))) and (not marker.exists() or marker.stat().st_mtime<max(last.get('end_time',0),(r/'progress.json').stat().st_mtime if (r/'progress.json').exists() else 0)):
                    start(d,'repair');continue
            if not livejob and dec.get('latest',0)<end-1 and (d,'decode') not in active:
                start(d,'decode')
            need=np.load(p/'plans/text_needed.npy',mmap_mode='r')
            if t.get('written',0)<int(need[-1]) and (d,'text') not in active:
                requests.append((0 if t.get('written',0)<int(need[min(end-1,j+12)]) else 2,d,'text'))
            if not livejob:
                if t.get('written',0)<int(need[n]):issues[d].append('等待第一个缺失的文本分片');continue
                if dec.get('latest',0)<n or not (p/'cache/raw'/dec['source']/f'{n:06}.json').exists():
                    issues[d].append(f'等待原始窗口批次 {n}');continue
                requests.append((1,d,'train'))
        except Exception as exc:
            issues[d].append(repr(exc));traceback.print_exc()
            if (d,'train') not in active and (d,'ahead') not in active and (d,'fill') not in active and isinstance(exc,(ValueError,KeyError)):
                start(d,'repair')
    txt=allocate(rows,active,free,requests,unchanged,issues)
    changes=plan_change(rows,active,free,requests,unchanged,txt,issues)
    queued=sum(k=='train' for _,_,k in requests)
    for pr,d,k in sorted(requests,key=lambda q:(0 if q[1]=='robocasa_gr1' and q[2]=='train' else q[0]+1,DOMAINS.index(q[1]))):
        if k=='train':
            count=len(candidates(rows,d,k))
            queued-=1
            if len(candidates(rows,d,k,('--world8',)))==8 and count>=1 and width(d,8,queued)==8:
                start(d,k,8,('--world8',))
            else:
                start(d,k,width(d,count,queued))
        elif pr==0 or free:
            start(d,k,1,('--resident',) if candidates(rows,d,'text',('--resident',)) else ())
    # Give the last visual encoder to the longer input pipeline when doing so reduces
    # the larger remaining duration. The incumbent completes the current publication.
    if unchanged and not candidates(rows,max(unchanged)[1],'ahead') and not requests:
        cost,waiting=max(unchanged)
        for inc in DOMAINS:
            if (inc,'ahead') not in active or inc==waiting:continue
            pr=maybe(B/inc/'run/progress.json',{})
            enc=maybe(B/inc/'run/ahead.json',{})
            left=read(B/inc/'plans/schedule.json')['steps']-pr.get('step',SWITCH)
            rival=left*enc.get('encode_s',0)
            if rival>0 and cost>rival*1.30 and enc.get('index',0)>pr.get('step',0)+20:
                release(inc,'ahead','longer measured encoding backlog in '+waiting)
    for cost,d in sorted(unchanged,reverse=True):
        if changes['requested_change'] or requests and any(k=='train' for _,_,k in requests):continue
        last=maybe(B/d/'run/ahead.last.json',{})
        cooldown=now-last.get('end_time',0)<1800 and maybe(B/d/'run/ahead.release',{}).get('reason')=='ineffective prefetch'
        if not cooldown and candidates(rows,d,'ahead'):start(d,'ahead',1)
    # A second, elastic VAE producer is useful only when measured supply falls behind.
    for d in DOMAINS:
        worker=active.get((d,'ahead'));trainer=active.get((d,'train'))
        if not worker or not trainer or (d,'fill') in active or changes['requested_change'] or txt['urgent']:continue
        r=B/d/'run'
        if any((r/q).exists() for q in ('release','ahead.release')):continue
        enc=maybe(r/'ahead.json',{});pr=maybe(r/'progress.json',{});dec=maybe(r/'decode.json',{})
        if pr.get('job')!=trainer['job'] or enc.get('pid')!=worker['pid'] or enc.get('count',0)<(4 if pr.get('world',4)>=5 else 8):continue
        lead=enc['index']-pr['step'];rate=pr.get('last_100_samples_s',0)
        if not rate or lead>(21 if pr.get('world',4)>=5 else 11) or dec.get('latest',0)-pr['step']<11:continue
        if enc['encode_s']*rate<GB and pr.get('last_100_cached',1)>.97:continue
        last=maybe(r/'fill.last.json',{})
        # A coordinated relocation has already waited for signed publication and
        # a new trainer gate. Do not treat it like a failed producer restart.
        reason=maybe(r/'fill.release',{}).get('reason')
        # A memory-pressure checkpoint can close both producers via the same
        # formal lock without an explicit fill.release. Verify its publication.
        seal=maybe(r/'fill.json',{})
        drained=(last.get('end_time',0)<trainer['since'] and last.get('job')==seal.get('job')
                 and seal.get('count',0)>0)
        # A transient /proc/locks miss can retire the helper even while the same
        # trainer advances. Only skip cooldown for a clean, productive helper
        # with a live trainer and a current primary producer.
        false_loss=(reason=='training not running' and last.get('job')==seal.get('job')
                    and seal.get('count',0)>0 and last.get('end_time',0)>trainer['since']
                    and (r/'progress.json').stat().st_mtime>last['end_time']
                    and owner(r/'formal.lock',held()) and owner(r/'ahead.lock',held()))
        coordinated=(last.get('rc')==0 and (drained or false_loss or reason=='refresh frozen encoder after publication'
                     or (last.get('end_time',0)<trainer['since'] and reason=='relocate after a committed VAE publication')))
        if (not coordinated and now-last.get('end_time',0)<600) or not candidates(rows,d,'fill'):continue
        start(d,'fill',1)
    pending=[d for d in DOMAINS if not (B/d/'checks/accept_train.json').exists()]
    busy=[d for d in pending if (d,'train') in active]
    allocation=dict(controller=parent,capacity=changes,device_policy=POLICY,text_buffer=txt,
        demand=len(set(slots+[g['id'] for q in planned for g in q['devices']])),
        minimum_mib=dict(train=floor_mib('train'),world8_worker=floor_mib('train',('--world8',),'robocasa_gr1'),ahead_gr1=5200,ahead_twin=6144,fill_gr1=floor_mib('fill',d='robocasa_gr1'),fill_twin=floor_mib('fill',d='robotwin'),text=5700,text_resident=14500),minimum_gpus=int(bool(pending)),
        next_release='仅按显存风险、任务完成或训练拓扑调整在安全边界释放' if slots else None,
        reserved=[],borrowed=[],eligible=free,ready_tasks=[d+'-'+k for _,d,k in requests]+[d+'-train' for d in busy]+[d+'-ahead' for _,d in unchanged]+[d+'-'+k for d,k in active if k in ('ahead','fill','text','merge','reload','audit')],launching=planned,
        accepted=not planned and not any(z['owner']=='R19B' for g in rows for z in g['processes']))
    from share19 import public
    budget=public(rows,active.values(),planned,floor_mib('train',('--world8',),'robocasa_gr1') if pending and not any(len(j['devices'])==8 and j['kind']=='train' for j in active.values()) else 0)
    allocation.update(share_ready=True,peer_share_ready=budget['peer_share_ready'],pressure=budget['pressure'])
    st=publish(rows,active,issues,allocation)
    if (B/'src/inspection19.py').exists():
        try:
            from inspection19 import inspect_if_due
            report=inspect_if_due(st)
            if report:
                print(stamp(),report.get('summary'),flush=True)
                for d in report.get('repair_domains',[]):
                    if d not in DOMAINS:continue
                    if (d,'train') in active:release(d,'train','checkpoint integrity check')
                    elif (d,'fill') in active:release(d,'fill','checkpoint integrity check')
                    elif (d,'ahead') in active:release(d,'ahead','checkpoint integrity check')
                    elif not any(j['domain']==d for j in planned):start(d,'repair')
        except Exception:traceback.print_exc()
    if st['accepted']:
        final=maybe(B/'INSPECTION.json',{})
        if not (final.get('accepted') and final.get('status')=='PASS' and not final.get('repair_domains') and
                all(final.get('domains',{}).get(d,{}).get(k,{}).get('status')=='PASS'
                    for d in DOMAINS for k in ('checkpoints','endpoint'))):
            print(stamp(),'pending final integrity checks',final.get('alerts'),flush=True)
            return
        write(CONTROL/'COMPLETE.json',dict(time=stamp(),checkpoints={d:read(B/d/'checkpoints/epoch_3.json') for d in DOMAINS},gpu_released=True,inspection_sha256=sha(B/'INSPECTION.json'),
              hashes={d:sha(B/d/'weights/manifest.json') for d in DOMAINS},offline_only=True,restart=False),True)
if __name__=='__main__':
    with locked(CONTROL/'cycle.lock',False):main()
