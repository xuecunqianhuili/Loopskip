from jobs19 import *
from resources19 import BFILE
from rollup import dest,protocol,accepted
import recovery19 as recovery
import placement19 as placement
G='robocasa_gr1';T='robotwin'
def rows(d,c):
    return list((dest(d,c)/'rows').glob('*.json'))
def gate(d,g):
    return A/'checks'/d/'gates'/(g['uuid']+'.json')
def next_gr():
    options=[]
    for order,c in enumerate(['P42','BS2-42','F60','U36']):
        have=[set() for _ in range(24)]
        if c=='F60':
            for r in recovery.frozen().values():have[r['cell']].add(r['trial_index'])
        for p in rows(G,c):
            k,i=map(int,p.stem.split('-'))
            check(i not in have[k],'GR1 duplicate')
            have[k].add(i)
        for k,h in enumerate(have):
            n=len(h)
            check(n<=50 and h==set(range(n)),'GR1 gap')
            if n==50:continue
            start=n
            stop=min(50,start+(2 if k==0 and n<2 else 5))
            options.append((order//2,start//5,k,start,order,dict(domain=G,stage='score',case=c,cell=k,start=start,stop=stop)))
    for *_,item in sorted(options):yield item
def blocked(d,s):
    return (CONTROL/'blocked'/(d+'-'+s+'.json')).exists()
def ready(d):
    return maybe(protocol(d)).get('status')=='READY'
def calib(d):
    return len(list((A/'latency'/d/'inputs').glob('*.json')))==(100 if d==T else 120)
def choices(g,live,failed):
    q=[]
    for d in [G]:
        if d in failed or blocked(d,'integrity'):continue
        act=[r['job'] for r in live if r['job']['domain']==d]
        if not ready(d):continue
        if d==G and (g['id']==2 or not recovery.ready()):continue
        full=all(accepted(d,c).is_file() for c in CASES)
        timing=calib(d) and not (A/'latency'/d/'acceptance.json').exists() and not blocked(d,'timing')
        if full and not (timing and g['idle']):continue
        if not gate(d,g).exists():
            if not blocked(d,'gate') and not any(j['stage']=='gate' for j in act):
                q.append((2 if act else 1.5,dict(domain=d,stage='gate')))
            continue
        proof=gate(d,g).parents[1]/'request_gates'/gate(d,g).name
        if not proof.exists() and (timing and g['idle'] or d==T or not (gate(d,g).parents[1]/'gate.json').exists()):
            if not blocked(d,'gate') and not any(j['stage']=='gate' for j in act):
                q.append((1,dict(domain=d,stage='gate',recover_device=True)))
            continue
        fast=False
        if d==G and proof.is_file() and not blocked(d,'placement'):
            tested=placement.receipt(d,g['uuid'])
            if tested.is_file():
                placement.approved(d,g['uuid'])
                times=signed(tested)
                fast=sum(times['resident_s'])<sum(times['staged_s'])
            elif not any(j['stage']=='placement' for j in act):
                probe=dict(domain=G,stage='placement')
                if eligible(g,probe):
                    q.append((0.1,probe))
                    continue
        if timing and g['idle'] and proof.is_file() and not any(j['stage']=='timing' for j in act):q.append((0,dict(domain=d,stage='timing')))
        if full or blocked(d,'score'):continue
        item=parallel19.expand(fast,act,next_gr(),g,eligible)
        if item:q.append((0.5 if not act else 2.5,item))
    for _,j in sorted(q,key=lambda x:x[0]):
        if not eligible(g,j):continue
        if j['domain']==T and j['stage'] not in ('expert','probe'):j['dev200']=dev200.lock_split()
        yield j

def choose(gpus,live,failed):
    if (CONTROL/'FRESH_REQUEST.json').exists():
        root=A/G/'stability'
        if (not (root/'START_PROBE').is_file() or (root/'DISPATCHED').exists()
            or any(x['job'].get('init_probe') for x in live) or failed):return False
        for dev in sorted(gpus,key=lambda g:-g['free_mib']):
            job=dict(domain=G,stage='gate',case='initprobe',init_probe=True)
            if dev['id']==2 or not eligible(dev,job):continue
            if any(x['device']['uuid']==dev['uuid'] for x in live):job['with_A']=True
            if dev.get('reserved')=='R19B' or any(x['owner']=='R19B' for x in dev['jobs']):job['with_B']=True
            if spawn(job,dev):
                write(root/'DISPATCHED',dict(time=now(),gpu=dev['id']),seal=True)
                return True
        return False
    # One proposal at a time, with an entirely new inventory after each acquisition.
    # Additional simulators enter only if their incremental peak fits. Timing remains isolated.
    assigned={r['device']['uuid'] for r in live}
    candidates=[]
    for g in gpus:
        on_device=[r for r in live if r['device']['uuid']==g['uuid']]
        for j in choices(g,live,failed):
            d=j['domain']
            rank=0 if j['stage']=='timing' else 1
            if on_device:j['with_A']=True
            if any(x['owner']=='R19B' for x in g['jobs']) or g.get('reserved')=='R19B':j['with_B']=True
            candidates.append(((rank,bool(on_device),not j.get('resident'),-(g['free_mib']//4096),-g['id']),j,g))
    for _,j,g in sorted(candidates,key=lambda a:a[0]):
        if spawn(j,g):return True
    return False

def main(pid):
    live=running();failed=set();errors=[]
    for d in [G]:
        try:
            if d==G:
                recovery.frozen()
                if maybe(A/'checks'/G/'first_replay.json').get('compared',0)<4:
                    from first_replay19 import proof
                    proof()
                check(sha(protocol(d))=='30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658','GR1 protocol')
            for c in CASES:
                if not accepted(d,c).is_file() and len(rows(d,c))+(264 if (d,c)==(G,'F60') else 0)==TOTAL[d]:
                    from episodes19 import collect
                    from prechecks19 import verified_requests
                    verified_requests(d,c,rows(d,c))
                    collect(d,c)
            if all(accepted(d,c).is_file() for c in CASES):
                from final19 import finish
                finish(d)
        except Exception as exc:
            traceback.print_exc();failed.add(d);errors.append(d+' '+str(exc)[:180])
    g=snapshot()
    try:
        with admission19.transaction():
            admission19.publish(running(),devices=g)
    except BlockingIOError:
        log(A/'logs/admission.jsonl',dict(time=now(),issue='busy'))
    except Exception as exc:
        traceback.print_exc();errors.append('admission '+str(exc)[:160]);failed.add(G)
    log(A/'logs/resources.jsonl',dict(time=now(),devices=g))
    for _ in range(sum(gpu['free_mib']//7000 for gpu in g)+1):
        try:
            if not choose(g,live,failed):break
            live=running()
            g=snapshot()
        except Exception as exc:
            traceback.print_exc();errors.append('dispatch '+str(exc)[:160]);break
    from report19 import refresh
    after=running()
    if {j['device']['uuid'] for j in after} != {d['uuid'] for d in g if any(x['owner']=='R19A' for x in d['jobs'])}:
        g=snapshot()
    refresh(pid,g,after,errors)
if __name__=='__main__':
    if (CONTROL/'FRESH_ACTIVE.json').is_file():
        os.execv('/bin/bash',['bash',str(A/'gr1_fresh/enter.sh'),sys.argv[1]])
    start=time.monotonic()
    try:main(int(sys.argv[1]))
    finally:
        while time.monotonic()-start<42 and not (CONTROL/'wake').exists() and not (A/'DONE.json').exists():
            time.sleep(1)
        (CONTROL/'wake').touch()
