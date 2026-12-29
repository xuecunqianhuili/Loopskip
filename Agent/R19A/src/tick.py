if __name__=='__main__' and __import__('pathlib').Path(__file__).resolve().parents[1].joinpath('v2/control/scope.json').exists():
    raise SystemExit('R19A v1 retired. Use v2/reproduce_commands.sh resume')
"""One A-only scheduling transaction. No permissions to launch R13 or B jobs."""
import sys,traceback,recovery19 as recovery
from report19 import refresh
from jobs19 import *
from rollup import update,protocol,accepted,dest
from concurrent.futures import ThreadPoolExecutor
def imports(d):
    if d=='robotwin':dev200.goal()
    cmd=['bash','gr1_render/audit.sh','audit'] if d=='robocasa_gr1' else [sys.executable,'-B','robotwin/protocol.py']
    with (A/'logs'/(d+'-import.log')).open('a') as out:
        print(now(),cmd,file=out,flush=True)
        return subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,timeout=105).returncode
def devices(all_g):
    old={x['id'] for x in all_g if any(j['owner']=='R13B' for j in x['jobs']) or any('R13B' in l for l in x['locks'])}
    b=maybe(A.parent/'R19B/STATUS.json')
    live=b and b.get('heartbeat') and time.time()-dt.datetime.fromisoformat(b['heartbeat']).timestamp()<1500
    need=max(0,int(b.get('demand') or 0)-len(b.get('gpu_uuids',[]))) if live else 0
    free=[x for x in all_g if x['idle']]
    if len(old)==5 and need:
        owner=max(set(range(8))-old)
        return [x for x in free if x['id']==owner]
    own=[x for x in reversed(free) if x['id']>=6]
    spare=[x for x in free if x['id']<6]
    return own+list(reversed(spare[need:]))
def gated(d,u):
    return A/'checks'/d/('gate.json' if d=='libero' else 'gates/'+u+'.json')
def calibration(d):
    if d=='libero':return (A/'libero/b1_inputs.json').exists()
    return len(list((A/'latency'/d/'inputs').glob('*.json')))==(100 if d=='robotwin' else 120)
def next_slice(n,have,partial):
    # The simulator reconstructs state in ordinal order. Never leap over a short tail.
    start=len(have)
    check(have==set(range(start)) and start<=n,'missing prefix or scene rollback')
    if start==n:return
    if partial and start and n-start<5:return
    return start,min(start+10,n)

def shards(d):
    if d=='robotwin':
        lock=dev200.lock_split()
        items=dev200.batch()
        if items:yield dict(domain=d,stage='score',dev200=lock,items=items,**items[0])
        return
    if d=='libero':
        for i in range(0,500,10):
            for c in ['P42','BS2-42']:
                if not all((A/'libero/waves'/c/f'wave-{n:04}.json').exists() for n in range(i,i+10)):
                    yield dict(domain=d,stage='score',case=c,start=i,stop=i+10)
        return
    counts=[50]*24
    cases=['P42','BS2-42','U36']+(['F60'] if recovery.ready() else [])
    batch=[]
    for order,c in enumerate(cases):
        bycell=[set() for n in counts]
        if recovery.resumed(d,c):
            for item in recovery.frozen().values():bycell[item['cell']].add(item['trial_index'])
        for p in (dest(d,c)/'rows').glob('*.json'):
            cell,k=map(int,p.stem.split('-'))
            check(k not in bycell[cell],'R13 scene overlap')
            bycell[cell].add(k)
        for cell,n in enumerate(counts):
            span=next_slice(n,bycell[cell],False)
            if not span:continue
            start,stop=span
            batch.append((start//10,cell,order,dict(domain=d,stage='score',case=c,cell=cell,start=start,stop=stop)))
    for *_,job in sorted(batch):yield job
def candidates(dev,live,failed):
    def blocked(d,k):return (CONTROL/'blocked'/(d+'-'+k+'.json')).exists()
    busy={(j['domain'],j['stage'],j.get('case'),j.get('cell'),j.get('start') if j['domain']=='libero' else None) for j in live}
    ready=[]
    for d in ('libero','robocasa_gr1','robotwin'):
        if d=='robotwin' and any(a['domain']==d for a in live):continue
        if d in failed or maybe(protocol(d)).get('status')!='READY':continue
        if d=='robocasa_gr1' and (dev['id']==2 or maybe(GR/'STATUS.json').get('stage') in ['BLOCKED','UNSTABLE']):continue
        timing=not (A/'latency'/d/'acceptance.json').exists() and (A/'latency/bench19.py').is_file() and calibration(d)
        full=all(accepted(d,c).exists() for c in CASES)
        if full and not timing:continue
        if not gated(d,dev['uuid']).exists():
            if not blocked(d,'gate') and (d,'gate',None,None,None) not in busy:
                ready.append((0 if d=='libero' else 2,dict(stage='gate',domain=d)))
            continue
        if timing and not blocked(d,'timing') and (d,'timing',None,None,None) not in busy:
            ready.append((3,dict(stage='timing',domain=d)))
        if full or blocked(d,'score'):continue
        for j in shards(d):
            key=(d,'score',j['case'],j.get('cell'),j['start'] if d=='libero' else None)
            if key in busy:continue
            recent=max((p.stat().st_mtime for p in (CONTROL/'history').glob(d+'-score-*.json')),default=0)
            # Dispatch the first LIBERO wave immediately after qualification.
            priority=1 if d=='libero' and not recent and not any(a['domain']==d for a in live) else 4
            ready.append((priority+sum(a['domain']==d for a in live)+recent/1e11,j))
            break
    for _,j in ready:
        if j['domain']=='robotwin':
            j['dev200']=dev200.lock_split()
    return [j for _,j in sorted(ready,key=lambda a:a[0])]
def main(pid):
    errors=[];failed=set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={d:pool.submit(imports,d) for d in OLD}
        for d,f in futures.items():
            try:
                if f.result()!=0:raise RuntimeError('签名核验失败')
            except Exception as e:
                failed.add(d);errors.append(d+' '+str(e)+'，详见 logs/'+d+'-import.log')
    from coverage19 import measure
    for domain in TOTAL:
        if domain in failed:continue
        try:
            if domain=='robotwin' and read(protocol(domain)).get('status')=='READY':dev200.lock_split()
            update(domain)
            measure(domain)
        except Exception as e:
            failed.add(domain)
            errors.append(domain+' 验收异常 '+str(e)[:250]);traceback.print_exc()
    live=[r['job'] for r in running()]
    fresh=snapshot()
    write(CONTROL/"resources.json",dict(time=now(),supervisor=pid,devices=fresh))
    for dev in devices(fresh):
        try:
            choices=candidates(dev,live,failed)
            if not choices:continue
            for j in choices:
                if eligible(dev,j) and spawn(j,dev):
                    live.append(j)
                    break
        except Exception as e:
            errors.append('调度异常 '+str(e)[:250]);traceback.print_exc()
    refresh(pid,errors)
if __name__=='__main__':main(int(sys.argv[1]))
