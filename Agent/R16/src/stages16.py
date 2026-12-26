"""Manage CPU fits, bounded GPU workers, and the immutable evaluation entry."""
import threading,time,os,collections,json,traceback,sys
from pathlib import Path
from common import read,digest,save,canonical
from devices import MAP
def monitor(s):
    total=-1
    while not s.halt.is_set():
        try:
            stats={}
            for tag in ('fold0','fold1','fold2','final','gate'):
                f=Path('run')/(tag+'.json')
                if f.exists():
                    data=read(f)
                    stats[tag]={k:data.get(k) for k in ('pid','step','epoch','loss','cursor','n','device','best_epoch','status')}
            steps=sum(x['step'] or 0 for x in stats.values())
            if stats and steps!=total:
                total=steps
                s.progress(training=stats,step=steps,best_epoch=stats.get('gate',{}).get('best_epoch'))
        except Exception:traceback.print_exc()
        s.halt.wait(2)

def labels(s,c):
    s.release('fill')
    c.run('plan',['src/fill16.py','plan'])
    from fill16 import progress
    plan=read('plans/fill.json')
    assert plan['missing']==read('checks/propose.json')['missing']<=30598
    n0,start,units,need=progress()
    assert units==len(plan['units']) and need==plan['missing']
    lastscan=0;workers={};fail=collections.Counter();t0=time.time();wait=None;previous=-1;done=False;drain=False
    while need and not done:
        t=time.time();n,completed,_,_=progress()
        if n!=previous:
            previous=n
            rate=(completed-start)/max(1,t-t0)
            eta=s.now(t+(need-completed)/rate) if rate>0 else None
            s.progress(shards=n,fill_total_shards=units,filled=completed,missing=need,fill_eta=eta,fill_per_s=round(rate,3),eta=eta,eta_basis='补标阶段预计结束时间，按本次实测吞吐')
            if n%10==0:print(s.now(),'fill',n,completed,'/',need,eta)
        for g,p in list(workers.items()):
            if p.poll() is not None:
                r=c.finish(p,False);workers.pop(g)
                if r['rc']==0:
                    if not workers and progress()[0]==units:done=True
                    c.cooling[g]=time.time()+20
                elif r['rc']==74:
                    c.quarantine.add(g);s.update(quarantine=sorted(c.quarantine))
                elif c.transient(r):
                    if r['rc']!=75 or 'out of memory' in r['tail'].lower():fail[g]+=1
                    if fail[g]>=4:c.quarantine.add(g)
                    s.update(retries=s.S.get('retries',0)+1)
                    c.cooling[g]=time.time()+60*2**min(2,fail[g])
                else:raise RuntimeError(r)
            elif p.path.stat().st_size!=p.size:
                p.size=p.path.stat().st_size;p.last=t;p.unit='known replay / fill';c.refresh()
        if done:break
        if t-lastscan>=15:
            dev=c.scan();lastscan=t
            for g,p in list(workers.items()):
                d=dev.get(g)
                if d and (d['free']<3200 or d['temp']>=84):Path('run/stop_FILL_MISSING_'+MAP[g]['visible']).touch()
                if t-p.last>900:
                    s.log('logs/stall.jsonl',dict(time=s.now(),pid=p.pid,gpu=d,log=str(p.path)))
                    c.terminate(p);workers.pop(g);c.cooling[g]=time.time()+120;fail[g]+=1
                    if fail[g]>=2:c.quarantine.add(g)
            if len(c.quarantine)==8:raise RuntimeError('all devices failed repeated fill checks')
            available=c.ready(dev,11000)
            if workers and n>=units-2*len(workers):available=[]
            for g in available[:min(3,max(1,units-n))]:
                Path('run/stop_FILL_MISSING_'+MAP[g]['visible']).unlink(missing_ok=True)
                workers[g]=c.spawn('fill_gpu'+str(g),['src/fill16.py','worker'],g)
            if workers:
                if wait:s.update(wait_s=s.S['wait_s']+t-wait);wait=None
                s.update(detail='已知候选逐位回放，再按原 B4 槽位补标')
            else:
                if wait is None:wait=t
                s.update(detail='补标等待 GPU 余量，60 秒后复查')
        time.sleep(2 if workers else 60)
    c.run('verify_fill',['src/fill16.py','verify'])
    assert read('checks/fill.json')['status']=='PASS'
    s.progress(shards=units,filled=need,eta=None)

def main(s,c,probe):
    threading.Thread(target=monitor,args=(s,),daemon=True).start()
    s.update(retries=0)
    if Path('plans/deployment.json').is_file():
        for unit in ['history','propose','fill','gate']:s.release(unit)
        d=read('plans/deployment.json')
        assert all(digest(k)==h for k,h in d['source'].items())
        assert d['selector_sha256']==digest('checkpoints/final/final.pt') and d['gate_sha256']==digest('checkpoints/gate/best.pt')
        off=read('results/offline.json')
        assert off['signature']==d['signature'] and off['router_sha256']==d['router_sha256']
        fill=read('checks/fill.json');assert fill['status']=='PASS' and fill['proposals']==30598
        s.progress(oof=30598,missing=fill['missing'],reused=fill['reused'],filled=fill['filled'],shards=len(fill['files']),
            waves=len(list(Path('recordings').glob('wave_*.json'))))
        return postfreeze(s,c,probe)
    s.release('history')
    hist=c.spawn('history',['src/history16.py'])
    s.release('propose')
    s.phase('PROPOSE_OOF','Selector 断点一致性门禁和三折训练')
    c.run('propose',['src/train16.py','propose'])
    a=read('checks/propose.json');assert a['status']=='PASS'
    s.progress(oof=30598,missing=a['missing'],reused=30598-a['missing'])
    s.phase('FILL_MISSING','折外提案已封存，并行拟合最终 Selector 和补算缺失动作')
    final=c.spawn('final',['src/train16.py','final'])
    labels(s,c)
    c.finish(final);assert read('checks/final.json')['status']=='PASS'
    c.finish(hist)
    s.release('gate')
    s.phase('TRAIN_GATE','固定折外样本，验证断点并训练 Gate')
    c.run('gate',['src/train16.py','gate'])
    assert read('checks/gate.json')['status']=='PASS'
    s.phase('FREEZE','按开发集实际选路锁定唯一部署包')
    c.run('freeze',['src/train16.py','freeze'])
    return postfreeze(s,c,probe)

def postfreeze(s,c,probe):
    deploy=read('plans/deployment.json')
    assert deploy['router_sha256']==digest('weights/router.pt')
    s.progress(deployment=digest('plans/deployment.json'))
    probe.result(); assert read('checks/probe16.json')['status']=='PASS'
    s.phase('CHECK','原 R15 与优化路径逐位核验、R16 干净加载和混合四槽测试')
    s.release('executor')
    from evalproto import make
    spec=make()
    if Path('plans/eval.json').exists():assert read('plans/eval.json')==spec
    else:save('plans/eval.json',spec)
    c.run('check',['src/check16.py'],True)
    assert read('checks/anchor.json')['signature']==spec
    s.progress()
    s.release('fleet')
    import fleet16
    fleet16.main(c)
