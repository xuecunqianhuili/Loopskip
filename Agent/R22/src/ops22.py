"""Local R22 orchestration. Workers and simulator code remain in the immutable collection."""
from common22 import *
import jobs22

def placements(room,space,need,model,renderer):
    # Try separate UUIDs first. A single eligible card may fit both in distinct processes.
    # Model's probe EGL is sequential with its E load, within the policy reservation.
    options=[]
    for txt in room:
        for pol in room:
            residual={i:space[i]-need*(i==txt)-model*(i==pol) for i in room}
            if min(residual[txt],residual[pol])<0 or max(residual.values())<renderer:continue
            options.append((txt,pol))
    return sorted(options,key=lambda v:(v[0]==v[1],space[v[0]],-space[v[1]],v))

def timeout(j,ready,now):
    age=now-j['started']
    if j['kind']=='render' and age>1200:return 'GR1 render'
    if j['kind']=='text' and not ready and age>600:return 'text admission'
    if j['kind']=='model' and not ready and age>1200:return 'model admission'

def defer(item,retries,now):
    # Only the first missing key was necessarily attempted. Never synthesize a failed episode.
    for job in jobs22.assigned(item):
        if jobs22.receipt(job).exists():continue
        name=canon(job)
        attempts=retries.get(name,{}).get('attempts',0)+1
        retries[name]=dict(attempts=attempts,until=now+min(1800,120*2**min(4,attempts-1)))
        return name

def candidates(data,work,busy,retries,now):
    due={}
    waiting=set()
    for name,info in sorted(list(retries.items()),key=lambda x:x[1]['until']):
        job=tuple(json.loads(name))
        if jobs22.receipt(job) in data.done:
            retries.pop(name)
            continue
        if job not in work or job in busy:continue
        if now>=info['until']:due[job]=info['until']
        else:waiting.add(job[:-1])
    # Avoid starting a second native process for the same reset stream while a
    # failed key backs off. Once due, group it with all compatible missing keys.
    options=data.candidates([j for j in work if j[:-1] not in waiting],busy)
    if due:
        options.sort(key=lambda x:min(due.get(j,float('inf')) for j in jobs22.assigned(x)))
    return options

def marker(item):
    return Path('state/lane-stop-'+sig(item))

def lane_work(eng,dev,phase,anchors,att,item):
    """Give the frozen GR1 stream its own stop signal in addition to the group signal."""
    from types import FunctionType
    import fleet22
    path=marker(item)
    def stopped(token):
        return fleet22.stopped(token) or path.is_file()
    local=FunctionType(fleet22.work.__code__,dict(vars(fleet22),stopped=stopped),'work')
    return local(eng,dev,phase,anchors,att,item)

def independent_worker(i,mode,token):
    from types import FunctionType
    import fleet22
    phase_check()
    put('state/lane-capable-'+token+'.json',dict(pid=os.getpid(),birth=birth(os.getpid()),
        token=token,fleet=sha(fleet22.__file__),scheduler=sha(__file__),collection=ident(),urgent=False),True)
    local=FunctionType(fleet22.worker.__code__,dict(vars(fleet22),work=lane_work),'worker')
    local(i,mode)

def service(role,i,mode):
    # Exclusive with render gates, benchmarks and legacy single-role launches.
    # The pair has distinct process groups, per-role locks and separately reserved memory.
    dev=DEV[i]
    token=os.environ['R22_TOKEN']
    check(role in ('fleet22','text22') and os.environ['CUDA_VISIBLE_DEVICES']==dev['uuid'],'CUDA service role')
    kind='model' if role=='fleet22' else 'text'
    check(token.startswith(f'{kind}-{i}-'),'invalid R22 service token')
    with where('state/gpu-'+dev['uuid']+'.lock').open('a') as card:
        fcntl.flock(card,fcntl.LOCK_SH|fcntl.LOCK_NB)
        with lock('gpu-'+dev['uuid']+'-'+kind) as ok:
            check(ok,'duplicate R22 service')
            if kind=='model':
                independent_worker(i,mode,token)
            else:
                import text22
                check(mode in ('resident','layer'),'invalid T5 mode')
                text22.main(i,mode=='resident')

def devices(j):
    return j.get('devices',[j['device']] if j['device']!=None else [])

def lean(ids):
    if 2 in ids:
        from compute22 import main
    else:
        from leantext22 import main
    check(len(ids) in (1,2) and len(set(ids))==len(ids),'T5 devices')
    check(os.environ['R22_TOKEN'].startswith('text-'+str(ids[0])+'-'),'text owner')
    check(os.environ['CUDA_VISIBLE_DEVICES']==','.join(DEV[i]['uuid'] for i in ids),'text placement')
    with contextlib.ExitStack() as stack:
        for i in sorted(ids):
            name='gpu-'+DEV[i]['uuid']
            f=stack.enter_context(where('state/'+name+'.lock').open('a'))
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            check(stack.enter_context(lock(name+'-text')),'text UUID already used')
        main(ids)

def text_options(free,space,native,single,dual,layer,model,egl,need_policy):
    # Every proposed device is charged separately for its peak and must be GR1-admitted.
    # Exclude configurations with no capacity left for a model and environment.
    ranks=sorted(free,key=lambda i:-space[i])
    choices=[('lean',single,[i]) for i in ranks]
    choices+=[('resident',native,[i]) for i in ranks]
    duals=[]
    for z,i in enumerate(ranks):
        for j in ranks[z+1:]:
            for count in range(12,19):
                costs=[dual+368*(count-12),dual-368*(count-12)]
                margin=min(space[i]-costs[0],space[j]-costs[1])
                if margin>=0:duals.append((margin,('lean'+str(count),costs,[i,j])))
    choices.extend(v for _,v in sorted(duals,key=lambda x:-x[0]))
    choices+=[('layer',layer,[i]) for i in reversed(ranks)]
    out=[]
    for mode,need,ids in choices:
        costs=dict(zip(ids,need if isinstance(need,list) else [need],strict=True))
        if any(space[i]<costs[i] for i in ids):continue
        room={i:space[i]-costs.get(i,0) for i in free}
        if need_policy and not any(room[k]>=model and any(room[w]-model*(w==k)>=egl for w in free)
                                   for k in free if k not in ids[1:]):continue
        out.append((mode,need,ids))
    return out

if __name__=='__main__':
    if sys.argv[1]=='leantext22':lean(list(map(int,sys.argv[2].split(','))))
    else:service(sys.argv[1],int(sys.argv[2]),sys.argv[3])
