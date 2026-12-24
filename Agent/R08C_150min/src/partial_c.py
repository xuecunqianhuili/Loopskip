"""Archive only complete, validated wave commits from a deadline-truncated group. No outcomes tallied."""
from guard import read,atomic,P,digest,now
from paths import need,expected
from runner import elapsed
from journal import locked_asset,encode,hashobj,Journal
import json
def archive(i,n):
    need(0<=n<2000 and elapsed()>=8400 and not read('runtime/permit.json'),'partial export only after time cut')
    if n==0:
        need(not list(P('checkpoints',i).glob('wave-*.json')),'unexpected commit')
        folder=P('results',i);folder.mkdir(exist_ok=True)
        fp=folder/'episodes.jsonl'
        locked_asset(fp,b'')
        meta=dict(status='NO_COMMITTED_WAVES',id=i,episodes=0,source='No complete formal wave at cut. No score.',
            batches=0,waves=[],missing_waves=list(range(500)),sha256=digest(fp),exported=now(),
            excluded_from_all_paired_statistics=True)
        atomic(folder/'PARTIAL.json',meta)
        return meta
    sig=read('checkpoints/'+i+'/signature.json')
    spec=next(x for x in read('plans/diagnostic.json')['queue'] if x['id']==i)
    gates=read('checks/'+i+'/gates.json')
    need(all(gates['G'+str(j)]=='PASS' for j in range(4)) and gates['signature']==sig and hashobj(spec)==sig['config'],'gate')
    plan=[json.loads(l) for l in P('plans/episodes.jsonl').read_text().splitlines()]
    need(hashobj(plan)==sig['plan'] and hashobj(read('plans/ready.json'))==sig['code'],'plan')
    root=P('checkpoints')/i;folder=P('results')/i;folder.mkdir(exist_ok=True)
    trace=hashobj(expected(spec));out=[];waves=[];nb=0
    with Journal(root,sig,plan).exclusive() as j:
        for p in sorted(root.glob('wave-*.json')):
            w=int(p.stem.split('-')[1]);rec=j.checked(w,p)
            waves.append(w)
            for b in rec['body']['batches']:
                need(b['noise_hash']==sig['noise'] and b['trace_hash']==trace and b['measured_shapes']==dict(vision=4,action=[4,4]),'batch')
                nb+=1
            for r in rec['body']['results']:
                need(r['noise_hash']==sig['noise'] and r['noise_seed']==spec['noise_seed'] and r['first_action_hash']==r['command_hashes'][0] and len(r['command_hashes'])==r['steps'],'command')
                out.append(dict(r,signature=sig,commit_hash=rec['sha256']))
        need(n==len(out)==len({(r['suite'],r['task_id'],r['init_state']) for r in out})==4*len(set(waves)),'partial count')
        fp=folder/'episodes.jsonl'
        locked_asset(fp,b''.join(encode(r)+b'\n' for r in out))
        meta=dict(status='PARTIAL_NO_SCORE',id=i,episodes=n,source='complete wave commits only',batches=nb,waves=waves,
            missing_waves=sorted(set(range(500))-set(waves)),sha256=digest(fp),exported=now(),excluded_from_all_paired_statistics=True)
        atomic(folder/'PARTIAL.json',meta)
    return meta
