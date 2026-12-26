"""Wake on acceptance, intervention or timeout. No scoring on incomplete groups."""
from progress import *
import sys
def status():
    v=read(D/'STATUS.json')
    p=read(RT/'master.json',{})
    local={k:v.get(k) for k in ('beijing','stage','accepted','new_episodes_on_disk','remaining_new','recent_episodes_h','scoring_eta_bjt','bench','plain_b1')}
    local['running']=alive(p.get('pid',0))
    local['issues']=[len(lines(L/x)) for x in ('exceptions.jsonl','failures.jsonl')]+[len(list(RT.glob('quarantine*.json')))]
    owners=read(RT/'owners.json',{})
    active={}
    for k in sorted(set(owners.values())):
        row=read(RT/f'status_{k}.json',{})
        active[k]=(row.get('stage'),row.get('waves'),sum(v==k for v in owners.values()))
    stalled=[]
    for k in active:
        r=read(RT/f'status_{k}.json',{})
        for g,w in r.get('running',{}).items():
            path=L/k/r['stage']/r['attempt']/('gpu'+str(g)+'_events.jsonl')
            if path.exists() and time.time()-path.stat().st_mtime>650:stalled.append([k,g,w])
    if not local['running'] and (C/'acceptance.json').exists():local['stage']='COMPLETE'
    local['stalled']=stalled
    local['active']=active
    return local
if __name__=='__main__':
    base=status()
    print(base,flush=True)
    if len(sys.argv)>1:
        limit=time.time()+float(sys.argv[1])
        watch=['running','issues','accepted','bench','plain_b1']
        while time.time()<limit:
            a=status()
            if a["stalled"] or any(a[k]!=base[k] for k in watch) or not a['running'] or a['stage']=='COMPLETE':break
            if 'formal' in sys.argv and any(v[0]=='formal' for v in a['active'].values()):break
            if 'change' in sys.argv and a['active']!=base['active']:break
            time.sleep(12)
        print(status(),flush=True)
