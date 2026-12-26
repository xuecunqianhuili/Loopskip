"""Only historical raw waves with valid manifests are paired."""
import hashlib,sys,json,traceback
from pathlib import Path
from common import read,digest,save,canonical
from protocol09 import validate
R=Path.cwd()
P=read('plans/waves.json')['protocol']
assets=read('checks/assets.json')
expected={'BS2-42':(1941,474),'P42':(1938,476),'F60':(1937,475),'R15':(1939,474),'F150':(1941,472)}
identity=['suite','task_id','episode','initial_state_sha256','noise_sha256','env_seed','slot','wave','first_frame_sha256']
def row(r):
    d={k:r[k] for k in identity+['success','episode_s','requests','planning_s','steps','terminal','action_sha256']}
    for key in ('proprio_sha256','input_sha256'):
        if key in r:d[key]=r[key][0]
    if r['case']=='R15':
        d.update(masks=[''.join(map(str,a['U'])) or 'P42' for a in r['call_trace']],batch_calls=[a['physical_calls'] if r['slot']==min(v) else 0 for a,v in zip(r['call_trace'],r['active_slots'],strict=True)])
    return d
def check(name):
    base=R.parent/({'R15':'R15','F150':'R10F','BS2-42':'R14C'}.get(name,'R14B'))
    tag='F5_42' if name=='F150' else name
    src=base/'results'/tag
    if name=='R15':
        spec=read(base/'plans/deployment.json')['spec'];folder=base/'recordings'
        receipt=read(base/'checks/waves_audit.json')
        assert receipt['status']=='PASS' and spec==receipt['signature']
    else:
        spec=read(src/'spec.json');folder=base/'recordings'/tag
        if name=='F150':
            proof=read(R.parent/'R14B/checks/rev_raw_F150.json')['sources']
            assert digest(src/'spec.json')==proof['spec'] and digest(src/'run.json')==proof['run']
        else:
            fr=base/'plans/frozen.json'
            assert digest(fr)==fr.with_suffix('.sha256').read_text().split()[0]
            assert read(fr)['signatures'][name]==spec['signature_sha256']
    if name!='F150':
        assert canonical({k:v for k,v in spec.items() if k!='signature_sha256'})==spec['signature_sha256']
        assert spec['N']==2
    assert spec['model_sha256']==assets['model']['sha256'] and spec['env_seed']==spec['noise_seed']==42
    assert spec['noise_sha256']==read('checks/protocol.json')['spec']['noise_sha256']
    assert spec['protocol_sha256']==read('plans/waves.json')['protocol_sha256']
    rows=[];files={};stream=hashlib.sha256();gaps=[]
    for w,b in enumerate(P['waves']):
        path=folder/f'wave_{w:03d}.json'
        if not path.is_file():gaps.append(w);continue
        x=read(path)
        assert x['execution']['signature']==spec and x['sha256']==canonical(x['rows'])
        validate(x['rows'],spec,b,P['topology'][b['worker']])
        for r in x['rows']:
            if name=='F150':assert all(t['N']==5 and t['action_blocks']==150 for t in r['call_trace'])
            stream.update((json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode())
            rows.append(row(r))
        files[path.name]=digest(path)
    totals=(sum(r['success'] for r in rows),sum(r['success'] for r in rows if r['suite']=='libero_10'))
    if not gaps:
        assert totals==expected[name],totals
        if name=='R15':assert files==receipt['per_wave_sha256']
        else:assert stream.hexdigest()==read(src/'run.json')['episodes_sha256']
        if name=='F150':assert canonical(files)==proof['wave_files']
    assert len(set(tuple(r[k] for k in identity[:3]) for r in rows))==len(rows)
    print(name,len(rows),totals,stream.hexdigest(),flush=True)
    save('review/'+name+'.json',rows)
    return dict(verified=len(rows),gaps=gaps,success=totals[0],long=totals[1],raw=files,stream=stream.hexdigest(),rows_sha256=digest('review/'+name+'.json'),spec=canonical(spec))
def audit():
    records={}
    for case in expected:
        try:records[case]=check(case)
        except (FileNotFoundError,KeyError,ValueError,AssertionError) as e:
            traceback.print_exc()
            records[case]=dict(verified=0,gap=repr(e))
    save('checks/history.json',records)
if __name__=='__main__':audit()
