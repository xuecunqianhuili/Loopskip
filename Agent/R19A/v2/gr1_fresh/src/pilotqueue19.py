"""Non-scoring validation from the same controller and admission path as production."""
from jobs19 import *
import textserver19
G='robocasa_gr1'
def select(gpus,live,job,skip=()):
    candidates=[]
    for g in gpus:
        if g['id'] in skip or g['id']==2:continue
        uid=g['uuid']
        own=[x for x in live if x['device']['uuid']==uid]
        if not (A/'checks'/G/'request_gates'/(uid+'.json')).exists():continue
        j=dict(job)
        if own:j['with_A']=True
        if g.get('reserved')=='R19B' or any(x['owner']=='R19B' for x in g['jobs']):j['with_B']=True
        if eligible(g,j):candidates.append(((not own,g['free_mib']//2048,g['id']),j,g))
    return [(g,j) for _,j,g in sorted(candidates,key=lambda x:x[0],reverse=True)]

def choose(gpus,live,failed):
    fresh=[r for r in live if r.get('campaign')=='gr1_fresh']
    service=textserver19.ready()
    campaign=maybe(CONTROL/'PILOT.json')
    pilot=A/'checks'/G/'pilot'/campaign.get('pilot_id','none')
    if any(r['job']['stage']=='pilot' for r in fresh):return False
    if (not campaign or failed or (pilot/'pass.json').exists() or (CONTROL/'STOP').exists()
        or any((CONTROL/'blocked').glob('*.json')) or (pilot/'started.json').is_file()):
        if service:(CONTROL/('stop_text.'+service['instance'])).touch()
        return False
    test=dict(domain=G,stage='pilot',remote=True,**campaign)
    if not service:
        if fresh:return False
        for g,j in select(gpus,live,dict(domain=G,stage='text')):
            if not select(gpus,live,test,[g['id']]):continue
            if spawn(j,g):return True
        return False
    target=next(r['device']['id'] for r in live if r.get('worker_pid')==service['pid'])
    test['text_instance']=service['instance']
    for g,j in select(gpus,live,test,[target]):
        if spawn(j,g):
            write(pilot/'started.json',dict(job=j,time=now(),gpu=g['id']),seal=True)
            return True
    return False
