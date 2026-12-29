"""A durable sequence of actual B1 requests followed by a native terminal record."""
from common24 import *
import sim24 as s, sim20 as r, episodes19 as e, numpy as np, math
from worker import describe,native
from paths24 import SPECS
from multiprocessing.connection import Connection
from pathlib import Path
import subprocess,socket
NOISE='599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba'
def compare(a,b,ks,context):
    for k in ks.split():
        check(a[k]==b[k],(context,k,sig(a[k]),sig(b[k])))
def receipt(route,key):
    return D/('checks/engineering' if route=='P' else 'results/rows')/route/(key+'.json')
def reference(row):
    k=r.key(row)
    if row['split']=='engineering':return [signed(r.out(row,'mother'))]
    pair=[signed(e.row_path(e.G,c,k)) for c in ('P42','BS2-42')]
    compare(*pair,'id pairing_key scene_digest trial','R19A '+k)
    compare(pair[0]['plans'][0],pair[1]['plans'][0],'raw_sha256 image state noise','R19A '+k)
    return pair
@contextlib.contextmanager
def stream(dev,rows,attempt):
    check(dev in r.protocol()['approved_devices'],'renderer')
    a=rows[0]; lo=a['ordinal']; hi=rows[-1]['ordinal']+1
    check([v['ordinal'] for v in rows]==list(range(lo,hi)) and all(v['task']==a['task'] and v['seed']==a['seed'] for v in rows),'native reset order')
    temp=D/'tmp'/attempt
    temp.mkdir(mode=0o700)
    env=s.private(temp,dev)
    env.update(SIM_SPARSE='0',SIM_ARCHIVE='0',SIM_CELL=str(a['cell']),SIM_SEED=str(a['seed']))
    put(temp/'expected.json',{v['ordinal']:v for v in rows},True)
    x,y=socket.socketpair()
    args=['bash','-c',r.SCRIPT,'r24sim',str(D/'src/bridge24.py'),str(temp/'src/bridge.py'),
          str(y.fileno()),'gr1',a['task'],'tabletop',str(hi),str(lo),'full']
    proc=subprocess.Popen(args,env=env,cwd=temp,pass_fds=[y.fileno()])
    y.close()
    link=Connection(x.detach())
    put('state/child/'+attempt+'.json',dict(args=args,renderer=dev,pid=proc.pid,birth=birth(proc.pid),model=os.getpid(),started=time.time()),True)
    try:yield link,temp,proc.pid
    finally:
        link.close()
        try:rc=proc.wait(timeout=65)
        except subprocess.TimeoutExpired:
            proc.terminate()
            rc=proc.wait(timeout=30)
        if not sys.exc_info()[0]:check(rc==0,('simulator exit',rc))
def check_plan(m,route,n,att):
    compare(m,SPECS[route],'route slots physical calls core_calls depths',n)
    check(m['episode_id']==att['episode_id'] and m['pid']==att['producer_pid'] and m['graph_id']==att['graph_id'],'graph/episode identity')
    check(m['harness_step']==n and m['noise']==NOISE and m['step']==12*n and m['executed']==12,'request index')
    check(all(m[k]==1 for k in ('B','action_executions','t5_calls','prefills','graph_replays','visual_replays')),'not one invocation')
    w=m['witness']
    check(w['clock'][0]==12*n and w['remaining']==720-12*n,'native clock')
def validate(d,tr):
    row=r.roots(d['cell'],d['split'])[d['trial_index']]
    check(d['signature']==ident() and d['id']==r.key(row) and row['task']==d['task'] and d['route'] in ('P' if row['split']=='engineering' else 'SFD'),'job')
    check(d['steps']==tr['steps']==len(tr['controls'])==720 and len(tr['plans'])==len(d['plans'])==60 and
        tr['termination']==d['termination']=='horizon' and tr['mode']=='fast' and tr['trial']==row['ordinal'] and tr['cell']==d['cell']
        and tr['counts']['real']>=60 and tr['counts']['deferred']>0 and tr['poses']['0']['initial_id']==row['initial_id'],'incomplete terminal')
    check([c['command'] for c in tr['controls']]==d['commands'] and sig(tr)==d['sim_trace'],'native controls')
    check(len(set(m['request_id'] for m in d['plans']))==len(set((m['remote_text']['instance'],m['remote_text']['request_id']) for m in d['plans']))==60,'reused request')
    first=None
    for n,m in enumerate(d['plans']):
        check_plan(m,d['route'],n,d)
        check(m['witness']['prefix_success']==(first is not None),'reward prefix')
        for i in range(n*12,n*12+12):
            v=float.fromhex(tr['controls'][i]['reward_hex'])
            check(math.isfinite(v),'nonfinite reward')
            if first is None and v>0:first=i+1
    check((first is not None)==d['success']==tr['success'] and type(tr['success']) is bool,'success')
    if row['split']=='engineering':
        old=reference(row)[0]
        compare(tr,r.retrace(old),'plans controls poses steps success termination','engineering loop')
        for n,m in enumerate(d['plans']):compare(m,old['plans'][n],'raw_sha256 action chunk noise image state witness',n)
    return first
def finish(base,plans,tr,restored=False):
    d=dict(base,sim_trace=sig(tr),plans=plans,queries=len(plans),commands=sum([p['sent_hashes'] for p in plans],[]),
           steps=tr['steps'],success=tr['success'],termination=tr['termination'],finished=time.time(),restored=restored)
    d['first_positive']=validate(d,tr)
    d['episode_s']=time.time()-d['started']
    save(s.tracefile(d['sim_trace']),tr)
    p=receipt(d['route'],d['id'])
    save(p,d)
    log('logs/commits.jsonl',id=d['id'],path=str(p.relative_to(D)),route=d['route'],pid=os.getpid(),sha256=sha(p),restored=restored,seconds=d['episode_s'])
def restore(attempt):
    root=D/'tmp'/attempt
    for path in (root/'checks').glob('trace-*.json'):
        basefile=path.with_name(path.stem.replace('trace-','header-')+'.json')
        base=signed(basefile)
        if receipt(base['route'],base['id']).exists():continue
        plans=list(map(json.loads,path.with_name('requests-'+str(base['ordinal'])+'.jsonl').read_bytes().splitlines()))
        finish(base,plans,read(path),True)
def run(item,eng,att,stop):
    from service19 import harness
    c=item['cell']; route=item['route']; attempt=item['attempt']
    check(c in harness.shard(list(range(24)),16,item['shard']),'sharding')
    rows=[r.roots(c,item['split'])[i] for i in item['indices']]
    renderer=DEV[item['renderer']]
    with stream(renderer,rows,attempt) as (link,temp,pid):
        for row in rows:
            k=r.key(row); ordinal=row['ordinal']; ep=r.Episode(row,'formal',-1,{},renderer)
            prefix=temp/'checks'
            ref=reference(row)[0]
            started=time.time()
            while True:
                tag,idx,sent,*args=r.recv(link)
                check(idx==ordinal,'ordinal')
                ep.consumed(sent)
                n=len(ep.plans)
                if tag=='commit':
                    tr=read(prefix/f'trace-{idx}.json')
                    check(args==[tr['success'],720,'horizon'] and ep.sent==[v['command'] for v in tr['controls']],'commit')
                    finish(base,ep.plans,tr)
                    link.send('ack')
                    break
                check(tag=='plan' and n<60,'boundary')
                if n==0 and stop():
                    link.send(None)
                    check(r.recv(link)==('done',),'drain')
                    return
                obs,text,info=args
                w=info.pop('witness')
                if n==0:
                    scene=r.scene(row,obs,text,info)
                    check(sig(scene)==ref['scene_digest'] and text.startswith('unlocked_waist') and not w['prefix_success'],'scene / reset')
                    base=dict(att,episode_id=attempt+'/'+k,route=route,cell=c,id=k,trial_index=row['index'],ordinal=idx,task=row['task'],split=row['split'],
                              attempt=attempt,shard=item['shard'],sim_pid=pid,scene_digest=sig(scene),started=started,graph_id=eng.graph_ids[route])
                    if row['split']=='official':
                        rec=e.layout(e.G)[50*c+idx]
                        base.update(pairing_key=e.pair(rec,scene),trial=e.trial(rec,scene))
                        compare(base,ref,'trial pairing_key',k)
                    put(prefix/f'header-{idx}.json',dict(data=base,sha256=sig(base)),True)
                check(info['initial_id']==scene['initial_id'] and text==scene['instruction'],'scene drift')
                raw=describe('gr1',obs)
                cmd,m=eng.predict(route,obs,text,episode_id=base['episode_id'])
                check(set(cmd)==set(m['action']) and all(np.isfinite(v).all() and v.dtype==np.float32 and
                        hashlib.sha256(v.tobytes()).hexdigest()==m['action'][key]['sha256'] for key,v in cmd.items()),'action package')
                ep.expected=native('gr1',cmd,scene)
                m=dict(m,step=n*12,executed=12,raw_sha256=raw,witness=w,sent_hashes=[hashlib.sha256(x.tobytes()).hexdigest() for x in ep.expected[:12]])
                check_plan(m,route,n,base)
                if not n:compare(m,ref['plans'][0],'raw_sha256 image state noise','first input')
                if route=='P':compare(m,ref['plans'][n],'raw_sha256 image state noise action chunk witness',n)
                with (prefix/f'requests-{idx}.jsonl').open('a') as f:
                    f.write(canon(m)+'\n')
                    if n==59:f.flush();os.fsync(f.fileno())
                ep.plans.append(m)
                link.send(cmd)
        check(r.recv(link)==('done',),'extra')
