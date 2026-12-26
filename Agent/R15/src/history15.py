"""Audit frozen archives from their original wave files. No policy inference."""
import hashlib,sys,json
from pathlib import Path
from common import read,digest,save,canonical
from protocol09 import validate
R=Path.cwd()
P=read('plans/waves.json')['protocol']
assets=read('checks/assets.json')
expected={'BS2-42':(1941,474),'P42':(1938,476),'F60':(1937,475)}
identity=['suite','task_id','episode','initial_state_sha256','noise_sha256','env_seed','slot','wave','first_frame_sha256']
def row(r):
    return {k:r[k] for k in identity+['success','episode_s','requests','planning_s','steps','terminal','action_sha256']}
def check(name):
    base=R.parent/('R14C' if name=='BS2-42' else 'R14B')
    fr=base/'plans/frozen.json'
    assert digest(fr)==fr.with_suffix('.sha256').read_text().split()[0]
    spec=read(base/'results'/name/'spec.json')
    assert read(fr)['signatures'][name]==spec['signature_sha256']
    assert canonical({k:v for k,v in spec.items() if k!='signature_sha256'})==spec['signature_sha256']
    assert spec['model_sha256']==assets['model']['sha256'] and spec['env_seed']==spec['noise_seed']==42
    assert spec['N']==2 and spec['noise_sha256']==read('checks/protocol.json')['spec']['noise_sha256']
    assert spec['protocol_sha256']==read('plans/waves.json')['protocol_sha256']
    rows=[]; files={}; stream=hashlib.sha256();gaps=[]
    for w,b in enumerate(P['waves']):
        path=base/'recordings'/name/f'wave_{w:03d}.json'
        if not path.is_file():
            gaps.append(w);continue
        x=read(path)
        assert x['execution']['signature']==spec and x['sha256']==canonical(x['rows'])
        validate(x['rows'],spec,b,P['topology'][b['worker']])
        for r in x['rows']:
            stream.update((json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode())
            rows.append(row(r))
        files[path.name]=digest(path)
    totals=(sum(r['success'] for r in rows),sum(r['success'] for r in rows if r['suite']=='libero_10'))
    if not gaps:
        assert totals==expected[name],totals
        assert stream.hexdigest()==read(base/'results'/name/'run.json')['episodes_sha256']
    assert len(set(tuple(r[k] for k in identity[:3]) for r in rows))==len(rows)
    print(name,len(rows),totals,stream.hexdigest(),flush=True)
    save('review/'+name+'.json',rows)
    return dict(verified=len(rows),gaps=gaps,success=totals[0],long=totals[1],raw=files,stream=stream.hexdigest(),rows_sha256=digest('review/'+name+'.json'),spec=spec['signature_sha256'])
def audit():
    records={}
    for case in expected:
        try:records[case]=check(case)
        except (FileNotFoundError,KeyError,ValueError,AssertionError) as e:
            import traceback
            traceback.print_exc()
            records[case]=dict(verified=0,gap=repr(e))
    save('checks/history.json',records)
if __name__=='__main__':audit()
