"""Read-only checks of actual signed progress and isolated CPU recovery tests. No GPU jobs."""
from base19 import *
import fcntl,sys
from collections import Counter
from unittest.mock import patch
import tick,resources19,episodes19 as ep
from deliver19 import export_row
from rollup import protocol,load_rows,accepted
import stats19
from jobs19 import eligible,lease,worker_cmd

def physical():
    report={}
    for d,dim in [('libero',7),('robotwin',14),('robocasa_gr1',29)]:
        p=A/('checks/libero/cpu.json' if dim==7 else 'robotwin/cpu/'+d+'.json')
        a=read(p)
        check(a['source_sha256']==sha(A/'src/paths19.py') and a['status']=='CPU_ONLY','stale trace')
        check(set(a['paths'])==set(CASES),d)
        paths={}
        for c,expected_depth,expected_freq in zip(CASES,([30,30],[18,18],[12,30],[15,27]),(8,4,5,5)):
            r=a['paths'][c];t=r['evidence']
            check(r['byte_equal'] and t['prefills']==1 and t['schedule']==dict(times=[1000,500],deltas=[-0.5,-0.5]),c)
            phys=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
            check(t['visual_physical']==phys,'visual')
            counts=Counter();slots=[]
            for depth,row in zip(expected_depth,t['real_reads'],strict=True):
                ids=[i for i,j in row]
                check(len(ids)==depth and ids==sorted(set(ids)) and ids[:3]==[0,1,2] and ids[-3:]==[27,28,29],'slot ordering')
                check(all(phys[i]==j for i,j in row),'original slot')
                slots.append(ids)
                counts.update(j for i,j in row)
            check([counts[j] for j in range(3,9)]==[expected_freq]*6,'physical visits')
            if c=='BS2-42':
                check(slots[0]==list(range(6))+list(range(21,30)) and slots[1]==list(range(3))+list(range(6,30)),'split')
            for n in ('velocity_0','velocity_1','update_0','update_1','noise'):
                check(t['tensors'][n]['shape']==[1,32,dim],n)
            check(t['tensors']['noise']['sha256']==(read(protocol(d))['noise_sha256'] if dim==7 else read(protocol(d))['noise']['sha256']),'noise')
            paths[c]=dict(depths=expected_depth,core_visits=expected_freq,evidence_sha256=sig(t))
        report[d]=dict(device='cpu',scored=False,paths=paths,input_file=str(p),sha256=sha(p))
    return report
def recovery():
    check(tick.next_slice(15,set(range(8)),True)==(8,15),'short tail and next batch')
    check(tick.next_slice(10,set(range(8)),True) is None,'short prefix')
    check(tick.next_slice(100,set(range(99)),False)==(99,100),'last trial')
    try:tick.next_slice(100,{0,1,3},True);raise AssertionError('gap accepted')
    except ValueError:pass
    g=[dict(uuid='GPU-'+str(i),id=i,locks=[],jobs=[],idle=True,reserved=None,used_mib=0,util=0) for i in range(8)]
    for d in g[:5]:d.update(jobs=[dict(owner='R13B')],idle=False)
    with patch.object(tick,'maybe',return_value=dict(heartbeat=now(),demand=4)):
        check([x['id'] for x in tick.devices(g)]==[7],'three remaining')
        g[7]['idle']=False
        check(not tick.devices(g),'no borrowing B pair')
    with tempfile.TemporaryDirectory(dir=A/'tmp') as z:
        z=Path(z);locks=z/'control/gpu_locks';locks.mkdir(parents=True)
        with patch.object(resources19,'A',z),patch.object(resources19,'snapshot',return_value=g):
            with (locks/'GPU-6.lock').open('a') as f:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                try:
                    with lease([g[6],g[5]]):raise AssertionError('conflict')
                except BlockingIOError:pass
                with lease([g[5]]) as fds:check(len(fds)==1,'partial release')
            with lease([g[6],g[5]]) as fds:
                check([Path(os.readlink('/proc/self/fd/'+str(i))).stem for i in fds]==['GPU-5','GPU-6'],'UUID acquisition order')
            try:
                with lease([g[0]]):raise AssertionError('occupied')
            except BlockingIOError:pass
            q=z/'seal.json'
            ep.freeze(q,dict(id=1));ep.freeze(q,dict(id=1))
            try:ep.freeze(q,dict(id=2));raise AssertionError('rewrite')
            except ValueError:pass
            check(signed(q)==dict(id=1),'immutable')
    a=tick.candidates(g[6],[],[])
    if not (A/'checks/libero/gate.json').exists() and not (A/'control/blocked/libero-gate.json').exists():
        check(a and a[0]==dict(domain='libero',stage='gate'),'LIBERO first')
    for d in TOTAL:
        for j in [dict(domain=d,stage='gate'),dict(domain=d,stage='timing'),dict(domain=d,stage='score',case='BS2-42',cell=0,start=0,stop=10)]:
            check(not eligible(g[0],j) and not eligible(dict(g[6],locks=['1 /other.lock']),j),'GPU admission')
            check('F10850' not in ' '.join(worker_cmd(j)),j)
    return dict(status='PASS',devices='CPU fixtures only',checks=['five_R13','occupied','leased','order','partial_release','dedup','four_route_scope'])
def check_data():
    f=load_rows('libero','F60');u=load_rows('libero','U36')
    stats19._check_shape('libero',f);stats19._check_shape('libero',u)
    check([(v['pairing_key'],v['id'],v['task'],v['mode']) for v in f]==[(v['pairing_key'],v['id'],v['task'],v['mode']) for v in u],'LIBERO pairing')
    g=ep.G;proto=read(protocol(g))
    check(len(ep.layout(g))==1200 and len(proto['approved_devices'])==7,'GR1 coverage')
    seen=set()
    for row in ep.layout(g):
        k=ep.key(row);path=GR/'results'/GRSID/'C'/(k+'.json')
        if not path.is_file():continue
        sfile=ep.sim(g).MANIFEST/'full'/(k+'.json')
        s=signed(sfile);trial=ep.trial(row,s)
        check(ep.sim(g).check_scene(k,s)==sig(s),'scene')
        a=signed(path)
        check(a['trial']==trial and a['sig']==GRSID and a['route']=='C' and a['kind']=='full','GR1')
        x=export_row(dict(trial=trial,id=k,success=a['success'],route='E-F60',domain=g,scene_digest=sig(s),scene_path=str(sfile),
                          pairing_key=ep.pair(row,s),file=str(path),file_sha256=sha(path)),proto)
        check(x['route']=='C' and x['method']=='E-F60' and x['noise_sha256']==a['plans'][0]['noise'] and x['scene_sha256']==sig(s),'export')
        check(x['pairing_key'] not in seen,'duplication');seen.add(x['pairing_key'])
    from recovery19 import ready,check_original,frozen
    if ready():
        missing=set(read(A/'gr1_render/verified.json')['missing'])
        check(len(frozen())==len(seen) and set(frozen())=={ep.key(r) for r in ep.layout(g)}-missing,'closed source')
        for row in ep.layout(g):
            if ep.key(row) not in missing:check_original(row)
        slices=list(tick.shards(g))
        for job in slices:
            if job['case']=='F60':
                check(all(f"{job['cell']:03}-{k:03}" in missing for k in range(job['start'],job['stop'])),'shared shard overlap')
        if not list((ep.dest(g,'F60')/'rows').glob('*.json')):
            check([(j['start'],j['stop']) for j in slices if j['case']=='F60' and j['cell']==0]==[(48,50)],'exact continuation')
    for d in TOTAL:
        for c in CASES:
            if accepted(d,c).exists():check(len(load_rows(d,c))==TOTAL[d],'coverage')
        if d!='libero' and (A/'handoff'/(d+'.E_F60.json')).exists():
            h=read(A/'handoff'/(d+'.E_F60.json'))
            check(h['valid']==TOTAL[d] and h['episodes_sha256']==sha(h['episodes_path']) and h['protocol_sha256']==sha(protocol(d)),d)
        if (A/'latency'/d/'acceptance.json').exists():
            subprocess.run(worker_cmd(dict(stage='timing',domain=d))+['--verify'],check=True,env=dict(os.environ,BENCH=d))
    return dict(libero_paired=len(f),gr1_verified_export_identity=len(seen),robotwin_protocol=read(protocol(ep.T))['status'])
def main():
    data=read(A/'signatures/weights.json')
    files={f:h for h,f in map(str.split,(R13/'weights/SHA256SUMS').read_text().splitlines())}
    for d,w in data['domains'].items():
        sub=('robotwin50' if d=='robotwin' else d)+'/LoopedWAM-E/'
        check(files[sub+'policy.pt']==w['checkpoint_sha256'] and files[sub+'dataset_stats.json']==w['stats_sha256'],'official checksums')
    for file,h in data['code'].items():check(h==sha(file),file)
    check(not os.environ.get('CUDA_VISIBLE_DEVICES'),'CPU verify only')
    result=dict(status='PASS',time=now(),scope='CPU trace, official signatures, historical coverage and guard tests. No new episode scored.',
                trace=physical(),control=recovery(),data=check_data())
    write(A/'checks/verified.json',result)
    print(canon(result['data']),result['status'])
if __name__=='__main__':main()
