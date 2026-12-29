"""Hash-only first-observation / reset references and immutable original wave schedules."""
import json, sys
from evalproto import D,P,W,SUITES,read,atomic,digest,canonical,COMMIT,harness
from rootutil17 import sig
R08=D.parent/'R08C_150min'
R17=D.parent/'R17'
NAMES=dict(zip(('spatial','object','goal','long'),SUITES,strict=True))
NOISE8='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
NOISE32='dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5'

def emit(native,waves,refs,files,protocol,topology,readonly):
    out=D/'native_e' if native else D
    assert len(waves)==500 and len(refs)==2000
    assert {(q['suite'],q['task_id'],q['episode']) for w in waves for q in w['slots']}=={(s,t,e) for s in SUITES for t in range(10) for e in range(50)}
    for i,w in enumerate(waves):
        assert w['wave']==i and [s['slot'] for s in w['slots']]==list(range(4))
        assert w['worker']==topology[w['worker']]['worker']
    p=dict(waves=waves,reference=refs,files=files,topology=topology,protocol=protocol,commit=COMMIT,
           harness=harness(),seed=42,noise_sha256=NOISE32 if native else NOISE8,
           split='formal',H=32 if native else 8,E=10 if native else 8,roots=2000)
    p['signature']=canonical(p)
    path=out/'plans/formal.json'
    if readonly:assert read(path)==p
    else:atomic(path,p)
    print(path,p['signature'],len(waves),len(refs),flush=True)

def build(readonly):
    official=read(R17/'checks/official_fingerprints.json')
    assert official['signature']==sig({k:v for k,v in official.items() if k!='signature'})
    ref={(q['suite'],q['task_id'],e):a for q in official['tasks'] for e,a in enumerate(q['hashes'])}
    base={'R17/checks/official_fingerprints.json':digest(R17/'checks/official_fingerprints.json')}
    files=dict(base)
    pr=read(R08/'plans/protocol.json')
    assert pr['spec']['horizon']==32 and pr['spec']['execute']==10
    assert pr['spec']['settle_steps']==30 and pr['spec']['seed']==42
    assert pr['spec']['numeric']['cublas_workspace_config']==':4096:8'
    assert read(R08/'plans/noise.json')['42']['sha256']==NOISE32
    for name,h in pr['environment_code'].items():
        if name=='src/waves.py':
            # protocol.json pins R08B's parent. R08C adds per-noise and command hashes.
            parent=D.parent/'R08B_32x10'/name
            assert digest(parent)==h
            assert digest(R08/name)=='3bb2c3803faa60160cb85b50ee9772c88e8c6f043e80159d5ee4ebc59efd624f'
            assert parent.read_bytes().split(b'def finite_array(')[0]==(R08/name).read_bytes().split(b'def finite_array(')[0]
        else:assert digest(R08/name)==h
        files[f'{R08.name}/{name}']=digest(R08/name)
        if '/adapter/' in name:assert digest(D.parent/'R10F'/name)==h
    for name in ('plans/protocol.json','plans/episodes.jsonl','plans/noise.json','results/D0/episodes.jsonl','results/D1/episodes.jsonl'):
        files[f'{R08.name}/{name}']=digest(R08/name)
    slots=[json.loads(line) for line in (R08/'plans/episodes.jsonl').read_bytes().splitlines()]
    assert len(slots)==2000
    refs=[];waves=[]
    for i,q in enumerate(slots):
        s,t,e=q['suite'],q['task_id'],q['init_state']
        assert i==500*list(NAMES).index(s)+50*t+e
        w,j=divmod(i,4)
        assert (w,j)==(q['wave'],q['slot'])
        worker=q['worker']
        top=pr['devices'][worker]
        assert worker==w%len(pr['devices']) and q['uuid']==top['uuid']==q['egl']
        if not j:waves.append(dict(wave=w,worker=worker,gpu=top['index'],slots=[]))
        waves[-1]['slots'].append(dict(slot=j,suite=NAMES[s],native_suite=s,task_id=t,episode=e,init_state=e,task_name=q['task_name']))
        refs.append(dict(raw_state_sha256=ref[NAMES[s],t,e]['raw']['sha256']))
    for case in ('D0','D1'):
        with (R08/f'results/{case}/episodes.jsonl').open() as fd:
            for q,r,line in zip(slots,refs,fd,strict=True):
                row=json.loads(line)
                assert all(row[k]==v for k,v in q.items()) and row['noise_hash']==NOISE32
                z={k:row[k] for k in ('stabilized_state_hash','first_frame_hash')}
                if case=='D0':r.update(z)
                else:assert all(r[k]==v for k,v in z.items())
    emit(True,waves,refs,files,canonical(pr),pr['devices'],readonly)
    files=dict(base)
    files['R14C/plans/waves.json']=digest(D.parent/'R14C/plans/waves.json')
    refs=[]
    manifest={k:h for h,k in (x.split(maxsplit=1) for x in (R17/'DONE').read_text().splitlines())}
    for w in P['waves']:
        name=f"recordings/wave_{w['wave']:03d}.json"
        files['R17/'+name]=digest(R17/name)
        assert files['R17/'+name]==manifest[name]
        data=read(R17/name)
        assert data['sha256']==canonical(data['rows'])
        for q,r in zip(w['slots'],data['rows'],strict=True):
            assert all(r[k]==v for k,v in q.items()) and r['noise_sha256']==NOISE8
            a=ref[q['suite'],q['task_id'],q['episode']]
            assert r['initial_state_sha256']==a['stable']['sha256']
            refs.append(dict(raw_state_sha256=a['raw']['sha256'],initial_state_sha256=r['initial_state_sha256'],
                        first_frame_sha256=r['first_frame_sha256'],first_input_sha256=r['input_sha256'][0]))
    emit(False,P['waves'],refs,files,W['protocol_sha256'],P['topology'],readonly)

if __name__=='__main__':build('--readonly' in sys.argv)
