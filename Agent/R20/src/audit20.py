"""Default entry is read-only. Publish acceptance only when every prerequisite has passed."""
from common20 import *
from collections import Counter
from inspect20 import counts
def sub(file,*args):
    subprocess.run([sys.executable,'-B','src/'+file+'.py',*args],check=True)
def audit(full=False):
    q=read('plans/protocol.json')
    check(q['domain']==G and q['weight']==E and q['paths']==[list(v) for v in PATHS],'protocol')
    check(q['weight']['checkpoint_sha256']=='1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932','official E')
    for k in ('checkpoint','stats'):check(sha(E[k])==E[k+'_sha256'],k)
    for p,h in q['sources'].items():check(sha(p)==h,p)
    meta=read('plans/demo.json')
    check(meta['plan_sha256']==sha('plans/demo.jsonl') and meta['split_sha256']==sha('plans/demo_split.jsonl'),'demo')
    proof=read('checks/demo_forward.json')
    check(len(proof['paths'])==21,'paths')
    for i,u in enumerate(PATHS):
        row=proof['paths'][str(i)]
        rows=[[j for j,b in a] for a in row['reads']]
        check(rows[0]==[0,1,2]+[b+2 for b in u]+list(range(21,30)) and
              rows[1]==[j for j in range(30) if j-2 not in u],i)
        check(Counter(b for r in row['reads'] for j,b in r if 3<=j<27)=={b:5 for b in range(3,9)},i)
        if i<2:check(set(row['R19A'])=={'velocity_0','update_0','velocity_1','update_1'},i)
    for kind in ['train','dev','fill']:
        f=Path(f'checks/labels-{kind}.json')
        if f.is_file():
            r=read(f)
            check(r['sha']==sha('labels/'+kind+'.npz') and sig(read('plans/labels-'+kind+'.json'))==r['source'],'merged labels')
            for path,h in r['chunks'].items():check(sha(path)==h,path)
        else:check(not full,'missing '+kind)
    seen=set()
    for group in Path('plans/sim_roots').glob('???.json'):
        v=signed(group);c=int(group.stem)
        bank=[set() for _ in range(3)]
        for split in ('official','train','dev','engineering'):
            p=Path('plans/sim_fingerprints_v2')/f'{c:03}-{split}.json'
            check(sha(p)==v['sources'][split],'fingerprint source')
            items=signed(p)['items'] if split=='official' else v['groups'][split]
            check(len(items)=={'official':50,'train':48,'dev':16,'engineering':1}[split],'root count')
            for r in items:
                for field,b in zip(['initial_id','layout','movable'],bank):
                    if split!='official':check(r[field] not in b,'duplicate scene')
                    b.add(r[field])
                if split!='official':
                    k=r['root_key'];check(k not in seen and [x//20 for x in r['anchors']]==[0,1,2],'root/anchor')
                    seen.add(k)
    state=read('STATUS.json')
    print('STATUS',counts(state),'roots + engineering',len(seen))
    if not full:return
    check(len(seen)==1560 and signed('checks/sim_disjoint.json')['status']=='PASS','disjoint')
    from bundle20 import check_pack
    check_pack(True)
    stamp=read('checks/seal.json')
    check(stamp['packed']==sha('checks/packed.json'),'pack seal')
    check(stamp['weight']==sha('weights/router.pt') and stamp['deployment']==sha('plans/deployment.json') and
          stamp['protocol']==sha('plans/protocol.json') and len(stamp['devices'])>=2,'seal')
    for name,h in stamp['sources'].items():check(sha('src/'+name+'.py')==h,'deployment drift '+name)
    check(stamp['archives']==sha('checks/archives.json') and read('checks/archives.json')['source']==sha('src/simarchive20.py'),'archives receipt')
    # Run independent readers after the closed-loop outputs have committed atomically.
    # Each subprocess uses its normal reference implementation without any shared writes.
    def verification_chain():
        sub('gatecheck20');sub('simcheck20');sub('simarchive20','--engineering');sub('router_fit','verify')
        check(json.loads(subprocess.check_output([sys.executable,'-B','src/router_audit.py']))==read('checks/router_audit.json'),'audit drift')
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as workers:
        joins=[workers.submit(sub,'sim20','verify'), workers.submit(sub,'pairs20','verify'),
               workers.submit(sub,'ledger20','publish' if sys.argv[-1:]==['close'] else 'verify'),
               workers.submit(verification_chain)]
        for task in joins:task.result()
    check(read('results/pairs.json')['routing']['decisions']==72000,'count decisions')
    check(read('checks/pairs.json')['status']=='PASS','pairs')
def finish():
    a=read('state/report.json')
    check(a['timed'] and a['closed'] and a['sha256']==sha('RETURN.md'),'final report')
    lat=read('latency/result.json')
    check(lat['model']==sha('weights/router.pt') and lat['status']=='PASS','latency')
    for name,h in lat['files'].items():check(sha(Path(lat['root'])/name)==h,'timing drift')
    from bench20 import summary
    rows=[json.loads(x) for x in (Path(lat['root'])/'requests.jsonl').read_text().splitlines()]
    check(summary(rows)==lat['metrics'],'B1 aggregate')
    check(all(k in Path('RETURN.md').read_text() for k in ('P42','R20','BS2-42','F60','U36','McNemar')),'report verification')
    put('state/done.json',dict(status='PASS',report=a['sha256'],timing=sha('latency/result.json'),closed=sha('checks/closed_loop.json')),True)
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'read'
    if mode=='finish':finish()
    else:
        full=mode=='close' or Path('checks/closed_loop.json').exists()
        audit(full)
        if mode=='close':put('checks/closed_loop.json',dict(status='PASS',pairs=sha('checks/pairs.json'),model=sha('weights/router.pt'),seal=sha('checks/seal.json')),True)
        print('CLOSED_LOOP_PASS' if full else 'PARTIAL_VALIDATION_ONLY')
