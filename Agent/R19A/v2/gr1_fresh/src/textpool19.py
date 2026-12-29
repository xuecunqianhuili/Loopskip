"""The existing scheduler assigns a fixed, verified encoder for each new model process."""
from base19 import *
import textserver19
G='robocasa_gr1'
CTRL=A/'control'
ALT=CTRL/'t5b'
ENTRY=sha(A/'src/pool_entry19.py')
def extra():
    # This is a scheduler-side descriptor read only. A running client never switches.
    original=textserver19.CONTROL
    try:
        textserver19.CONTROL=ALT
        return textserver19.ready()
    finally:textserver19.CONTROL=original

def apply(j,server):
    if Path(server['socket']).parent==ALT:
        check(server.get('graphtext19') and server['graph_gate'],'missing encoder verification')
        j.update(endpoint='second',endpoint_entry=ENTRY)
    return j

def load(active,server):
    return sum(len(r['job']['items']) for r in active if r['job'].get('text_instance')==server['instance'])

def migrate_candidate(active):
    # A newly opened single lane has only a short native reset prefix.
    fresh=[r for r in active if len(r['job']['items'])==1 and not r['job'].get('endpoint')
           and r['job']['start']==0 and 1<=(r.get('observed_commits') or 0)<=4]
    return max(fresh,key=lambda r:r['started']) if fresh else None

def route(main,alt,active):
    if not alt:return main
    if not main:return alt
    # Keep each shard pinned. Favor the faster encoder in proportion to measured RTT.
    verified=signed(alt['graph_gate']['path'])
    ratio=verified['timing_ms']['round_trip_ms']['speedup']
    if load(active,alt)<ratio*load(active,main):return alt
    return main

def check_live(live):
    alt=extra()
    if not alt:return
    if not any(r['job']['stage']=='text' and r['job'].get('endpoint')=='second' and
               r.get('worker_pid')==alt['pid'] and r['device']['uuid']==alt['uuid'] for r in live):return
    return alt

def release(alt):
    if alt:(ALT/('stop_text.'+alt['instance'])).touch()

def start(gpus,live,active,m,main):
    if time.time()<maybe(CTRL/'aux_hold.json').get('until',0):return False
    if not main or m.get('encoding_busy',0)<.75 or (CTRL/'graphtext_disabled.json').exists():return False
    if any(r['job'].get('endpoint') and r['job']['stage']=='text' for r in live):return False
    import graphtext19
    from pilotqueue19 import select
    from jobs19 import spawn
    # A spare service must have an imminent consumer. Prefer new shards that
    # can start on independently available memory, with no live client moves.
    nearby=any((r.get('observed_commits') or 0)>=sum(q['stop']-q['start'] for q in r['job']['items'])-
               len(r['job']['items']) for r in active)
    extra=set(d['uuid'] for d,_ in select(gpus,live,dict(domain=G,stage='score',remote=True,items=[{}])))
    job=dict(domain=G,stage='text',endpoint='second',endpoint_entry=ENTRY,graphtext=True)
    for dev,j in select(gpus,live,job):
        if dev['uuid']==main['uuid'] or not graphtext19.approved(dev['uuid']):continue
        if not nearby and not migrate_candidate(active) and not extra-{dev['uuid']}:continue
        ALT.mkdir(exist_ok=True,mode=0o700)
        if spawn(j,dev):return True
    return False

def steer(alt,active,drain):
    if not alt or load(active,alt):return
    migrated=ALT/('move.'+alt['instance']+'.json')
    if migrated.exists():return
    r=migrate_candidate(active)
    if r:
        write(migrated,dict(time=now(),worker=r['worker_pid'],stage='complete current episode first'),seal=True)
        drain(r,dict(type='rebalance next shard across verified text encoders',encoder=alt['uuid']))
