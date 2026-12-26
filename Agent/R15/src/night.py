"""Run the label pool; preserve all checked shards across resource changes and retries."""
from pathlib import Path
from common import read,save,digest
import os,time,json,collections,traceback
from devices import MAP
def count():
    n=0
    r={}
    for s,total in [('train',30598),('dev',3372)]:
        markers=list((Path('labels')/s).glob('*.sha256'))
        r[s]=sum(min(32,max(0,total-32*int(f.name.split('.')[0]))) for f in markers)
        n+=len(markers)
    return dict(**r,shards=n)
def main(c,hist):
    s=c.sup
    c.finish(hist) if hist is not None else None
    assert 'BS2-42' in read('checks/history.json')
    s.progress(**count())
    s.phase('PREFLIGHT','窗口与历史签名复核完毕，准备真实标签门禁')
    s.release('label')
    s.phase('PREFLIGHT','真实 F5 两锚点、非连续路径、独立 FP64 重算')
    c.run('label_gate',['src/labels.py','gate'],True)
    assert read('checks/label_gate.json')['status']=='PASS'
    s.progress()
    s.phase('LABEL','分片提取特征和候选误差')
    s.release('label')
    marker=Path('plans/smoke.release')
    chain=Path('run/smoke/checks/chain.json')
    worker={};smoke=None
    old_wall=read('../R14C/results/BS2-42/run.json')['full_elapsed_s'] if Path('../R14C/results/BS2-42/run.json').exists() else None
    t0=last=time.time();start=count();last_n=start['shards']
    cost=lambda z:z['train']*5+z['dev']*21
    last_check=0;failed=None;attempts=0;fail_count=0;label_done=False
    wait_t=None;last_shard=t0;stalls={}
    # Run one complete worker scan even on reentry when the last receipt is present.
    for file in Path('run').glob('stop_LABEL_GPU-*'):file.unlink()
    while True:
        t=time.time();state=count()
        if state['shards']!=last_n:
            last_shard=t;last_n=state['shards'];fail_count=0
            done=cost(state);rate=(done-cost(start))/(t-t0)
            eta=None if rate<=0 else s.now(t+(223802-done)/rate)
            estimate=None if rate<=0 or not old_wall else s.now(t+(223802-done)/rate+old_wall)
            s.progress(**state,label_eta=eta,eta=estimate,eta_basis='打标实测候选吞吐 + 历史 BS2 墙钟，未计训练、门禁与新等待，闭环后改用实测',candidates=done,candidates_per_s=round(rate,3))
            if t-last>20:
                print(s.now(),'shards',state,'ETA LABEL',eta);last=t
        for g,p in list(worker.items()):
            if p.poll() is not None:
                del worker[g];r=c.finish(p,False)
                if r['rc']:
                    if 'cross GPU' in r.get('tail','') and 'AssertionError' in r['tail']:
                        c.quarantine.add(g);s.update(quarantine=sorted(c.quarantine))
                        if len(c.quarantine)==8:raise RuntimeError(r)
                        continue
                    if not c.transient(r):raise RuntimeError(r)
                    if r['rc']!=75 or 'out of memory' in r.get('tail','').lower():fail_count+=1
                    if fail_count>4:raise RuntimeError(r)
                    c.cooling[g]=time.time()+120
                elif not worker:
                    state=count()
                    if state['shards']==1063:label_done=True
                    else:
                        fail_count+=1
                        if fail_count>3:raise RuntimeError(('uncommitted shards after clean exits',state))
                else:c.cooling[g]=time.time()+45
            elif p.path.stat().st_size!=p.size:
                p.size=p.path.stat().st_size;p.last=t;p.unit='shard';c.refresh()
        if smoke and smoke.poll() is not None:
            rec=c.finish(smoke,False)
            if rec['rc']:
                if rec['rc']==74:c.quarantine.add(smoke.card)
                if (c.transient(rec) or rec['rc']==74) and attempts<4:c.cooling[smoke.card]=time.time()+120
                else:
                    failed=smoke.release
                    s.update(error='隔离冒烟未通过，正式打标继续。详见 '+str(smoke.path))
                s.update(smoke='FAILED')
            else:
                assert read(chain)['status']=='PASS'
                s.progress(smoke='PASS',error=None)
            smoke=None
        version=digest(marker) if marker.exists() else None
        passed=version and chain.exists() and read(chain)['release']==version and read(chain)['status']=='PASS'
        if passed and not smoke:s.update(smoke='PASS')
        if label_done and passed and not smoke:break
        if label_done and failed and version==failed:raise RuntimeError(s.S['error'])
        need_smoke=version and not passed and failed!=version and not smoke
        if t-last_check>15 or (need_smoke and not attempts):
            dev=c.scan();last_check=t
            for g,p in list(worker.items()):
                d=dev.get(g)
                if d and (d['free']<5400 or d['temp']>=84):
                    Path('run/stop_LABEL_'+MAP[g]['visible']).touch()
                if t-p.last>900:
                    s.log('logs/stall.jsonl',dict(time=s.now(),pid=p.pid,log=str(p.path),gpu=d))
                    stalls[g]=stalls.get(g,0)+1
                    if stalls[g]>1:raise RuntimeError(('worker stalled',g,p.path))
                    c.terminate(p);worker.pop(g);c.cooling[g]=time.time()+120
            available=c.ready(dev)
            if need_smoke and available:
                s.release('smoke')
                g=available.pop(0)
                smoke=c.spawn('smoke',['src/smoke15.py'],g);attempts+=1;smoke.release=version
                s.update(smoke='RUNNING')
            if not label_done:
                # Keep one card available for the smoke test until the code has been sealed.
                capacity=8 if passed or smoke else 7
                if need_smoke and not smoke and not available and worker:
                    g=next(iter(worker))
                    Path('run/stop_LABEL_'+MAP[g]['visible']).touch()
                if state['shards']>=1063-2*len(worker) and worker:available=[]
                for g in available[:max(0,min(capacity-len(worker),3))]:
                    Path('run/stop_LABEL_'+MAP[g]['visible']).unlink(missing_ok=True)
                    worker[g]=c.spawn('label_gpu'+str(g),['src/labels.py','worker'],g)
            if worker:
                if wait_t:s.update(wait_s=s.S['wait_s']+t-wait_t);wait_t=None
                s.update(detail='正式打标，逐片校验后提交')
            elif label_done:s.update(detail='标签已齐，等待隔离冒烟复核')
            elif not smoke:
                if wait_t is None:wait_t=t
                s.update(detail='等待 GPU 显存，60 秒后复查')
            if smoke and t-smoke.t0>2700:raise RuntimeError('smoke timed out '+str(smoke.path))
        time.sleep(3 if worker or smoke or label_done else 60)
    s.progress(**count())
    s.phase('LABEL','全量覆盖、时序、主键隔离及标签有限性检查')
    s.release('label')
    c.run('label_verify',['src/labels.py','verify'])
    assert read('checks/labels.json')['signature'] and count()==dict(train=30598,dev=3372,shards=1063)
    s.release('train')
    s.release('smoke')
    s.phase('TRAIN','单机 CPU 断点门禁与正式训练，以真实首步为准')
    c.run('train',['src/train.py','train','--device','cpu'])
    assert read('run/train.json')['status']=='TRAINED' and read('checks/restart.json')['status']=='PASS'
    s.progress()
    s.phase('SELECT','按全开发集路由误差锁定最早最优轮')
    c.run('select',['src/train.py','select','--device','cpu'])
    assert read('results/offline.json')['dev_clean_reload_equal'] and digest('weights/router.pt')==read('weights/router.json')['sha256']
    s.progress()
    binary=c.spawn('binary',['src/train.py','binary','--device','cpu'])
    s.release('fleet')
    import fleet15
    fleet15.main(c,binary)
