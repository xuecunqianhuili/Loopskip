"""Read-only operator check of current receipts, leases and sealed code."""
from base19 import *
def main():
    h=held()
    status=read(B/'STATUS.json')
    completed=maybe(CONTROL/'COMPLETE.json')
    print('heartbeat',status['heartbeat'],'pid',status['pid'],'accepted',status['accepted'])
    if not completed:
        assert owner(CONTROL/'controller.lock',h)==status['pid']==owner(B.parent/'control/controller.lock',h)
        assert 'src/daemon19.py' in proc(status['pid'])
        assert time.time()-datetime.datetime.fromisoformat(status['heartbeat']).timestamp()<180
    gpus=set()
    for p in CONTROL.glob('*.active'):
        x=read(p)
        assert x['domain'] in DOMAINS
        assert x['kind'] in ('train','ahead','fill','text','decode','repair','audit','merge','reload')
        assert owner(CONTROL/(p.stem+'.lock'),h)==x['supervisor']
        for g in x['devices']:
            u=g['uuid']
            assert x['device_policy']=='memory_shared_v1'
            assert owner(LOCKS/(u+'.lock'),h)!=x['supervisor']
            assert len(x['devices'])==len(set(z['uuid'] for z in x['devices']))
            gpus.add(u)
        print(x['domain'],x['kind'],x['supervisor'],x['pid'],[g['id'] for g in x['devices']],x.get('peak_mib'))
    for d in DOMAINS:
        p=B/d;config=read(p/'config.json');r=p/'run';q=p/'checkpoints'
        contract=read(p/'checks/contract.json');check=read(q/'latest.json')
        assert config['contract']==contract
        assert all(sha(B/'src'/f)==h for f,h in contract['code'].items())
        assert config['permanent']==contract['milestones'] and contract['endpoint']=='EMA'
        progress=read(r/'progress.json')
        for g in sorted((p/'checks').glob('gate-*.json')):
            gate=read(g)
            assert gate['formal_updates']==0 and gate['status']=='PASS' and gate['restored'] and gate['vae']['identical']
            assert gate['GBS']==128 and sum(gate['cursor'])==128*gate['origin']
            diff=gate['topology']['differences'] or {}
            err=max([v['relative_L2'] for v in diff.values()],default=0)
            assert err<=gate['topology']['threshold']
            print(d,'gate',gate['origin'],gate['old_world'],'->',gate['world'],'max_relative_L2',err)
        assert all(math.isfinite(progress[k]) and progress[k]>0 for k in ['g_main','g_head','g_future','delta_l2','head_delta'])
        print(d,'progress',progress['step'],'durable',check['step'],'target',contract['steps'],'lr',progress['lr'])
        if completed:
            assert check['step']==contract['steps'] and not gpus and not owner(r/'decode.lock',h)
            manifest=read(p/'weights/manifest.json')
            assert completed['hashes'][d]==sha(p/'weights/manifest.json')
            assert sha(p/'weights/F3ep_merged.pt')==manifest['sha256']
            assert sha(p/'weights/dataset_stats.json')==manifest['stats_sha256']
            assert sha(p/'weights/config.json')==sha(p/'config.json')==manifest['config_sha256']
            assert manifest['merged_physical_matrices']==24 and manifest['max_abs_error']==0
            assert read(p/'checks/accept_train.json')['status']=='PASS'
            assert status['accepted']
if __name__=='__main__':main()
