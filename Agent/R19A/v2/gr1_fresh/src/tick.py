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
        for p in rows(G,c):
            k,i=map(int,p.stem.split('-'))
            check(i not in have[k],'GR1 duplicate')
            have[k].add(i)
        for k,h in enumerate(have):
            n=len(h)
            check(n<=50 and h==set(range(n)),'GR1 gap')
            if n==50:continue
            start=n
            stop=50
            options.append((order//2,start//5,k,start,order,dict(domain=G,stage='score',case=c,cell=k,start=start,stop=stop)))
    for *_,item in sorted(options):yield item
def blocked(d,s):
    return (CONTROL/'blocked'/(d+'-'+s+'.json')).exists()
def ready(d):
    return maybe(protocol(d)).get('status')=='READY'
def calib(d):
    return len(list((A/'latency'/d/'inputs').glob('*.json')))==(100 if d==T else 120)
def choose(gpus,live,failed):
    if not (CONTROL/'RELEASE.json').exists():
        import pilotqueue19
        return pilotqueue19.choose(gpus,live,failed)
    import dispatch19
    return dispatch19.dispatch(gpus,live,failed,list(next_gr()),
           calib(G) and not (A/'latency'/G/'acceptance.json').exists() and not blocked(G,'timing'))

def main(pid):
    live=running();failed=set();errors=[]
    for d in [G]:
        try:
            if d==G:
                check(sha(protocol(d))=='30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658','GR1 protocol')
            for c in CASES:
                if not accepted(d,c).is_file() and len(rows(d,c))==TOTAL[d]:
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
    start=time.monotonic()
    try:main(int(sys.argv[1]))
    finally:
        while time.monotonic()-start<42 and not (PARENT/'control/wake').exists() and not (A/'DONE.json').exists():
            time.sleep(1)
        (PARENT/'control/wake').touch()
