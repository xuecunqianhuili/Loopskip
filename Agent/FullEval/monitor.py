import time,collections
from progress import events,update,iso,R,read,json
def tick():
    data=update(False)
    print(data['beijing'],'load',round(data['load'][0],1),'GPU checked',[read(R/'raw'/f'smoke_{i}.json')['physical'] for i in data['smoke']])
    log=list(events());hist=[json.loads(x) for x in (R/'raw/heartbeats.jsonl').read_text().splitlines()[-62:] if x.endswith('}')]
    for n,r in data['runs'].items():
        if r['phase']=='not_started':continue
        verified=R/'raw'/f'{n}_verified.json'
        if verified.exists():
            v=read(verified)
            print(n,'audited',v['success'],'/',v['episodes'],v['throughput'],'ep/h')
            continue
        rec=[x for x in log if x.get('name')==n]
        loads={x['gpu']:x['t'] for x in rec if x['event']=='load'}
        servers={x['gpu']:x['t'] for x in rec if x['event']=='serve'}
        batches={x['gpu']:x for x in rec if x['event'] in ('batch','released')}
        last={x['gpu']:x['t'] for x in rec}
        act=collections.Counter()
        for k,(g,ct,busy) in r['active'].items():act[g]+=busy
        roll=[]
        for w in (120,600):
            pri=[p for p in hist if p['unix']<=time.time()-w and p['runs'][n].get('valid',0)]
            if not pri:continue
            dt=time.time()-pri[-1]['unix'];speed=(r['valid']-pri[-1]['runs'][n]['valid'])*3600/dt
            eta=iso(time.time()+3600*r['missing']/speed)[5:16] if speed>0 else 'n/a'
            roll.append((w,round(speed),eta))
        print(n,r['wins'],'/',r['valid'],'fail',r['failures'],'tasks',r['submitted_tasks'],'errors',len(r['errors']),'all',r['rate'],'recent',roll,'suites',[r['suites'][s][:2] for s in ['libero_spatial','libero_object','libero_goal','libero_10']])
        print('ordinal,envs,mean_batch,idle_s:',[(g,act[g],round(batches[g]['requests']/batches[g]['calls'],2) if g in batches and batches[g]['calls'] else ('egl' if g in servers else 'cuda'),round(time.time()-last[g])) for g in sorted(loads)])
        for x in r['errors'][-2:]:print('error',x)
        for x in rec:
            if x['event']=='exception':print('exception',x)
if __name__=='__main__':tick()
