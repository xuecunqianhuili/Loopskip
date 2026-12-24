from pathlib import Path
from freeze import sha,R,P
import json
F=R.parent/'R04'
m=json.loads((F/'manifest.json').read_text())
p=json.loads((F/'plans/E3.json').read_text())
res=json.loads((F/'training/checkpoint_index.json').read_text())[-1]
assert res['epoch']==10 and res['update']==21700 and res['ema']==p['checkpoint']
assert p['student_sha256']==res['ema_sha256']=='e61cacd7ad90f188fdf98ea9d2353d0bbf5d1f62a1a2f83680cd01fe5c1cc473'
assert Path(p['router'])==F/'router/joint.pt' and p['router_sha256']==m['router']['sha256']=='8555c50cb221e9c7d78a794aef03baac3e3afe6ef01afb091eba501444acd961'
assert sha(F/'plans/E3.json')==m['evaluations']['E3']['plan_sha256']
assert all(sha(P/k)==h for k,h in p['weights'].items())
assert all(sha(k)==h for f in ['harness_files','text'] for k,h in p[f].items())
assert all(sha(R/k)==h for k,h in p['source_files'].items() if k.startswith('work/') and 'config.yaml' not in k)
assert all(sha(F/k)==h for k,h in p['source_files'].items())
assert (Path(m['harness'])/'.git/refs/heads/main').read_text().strip()==m['harness_commit']
for n in ('E1','E2','E3'):
 a=m['evaluations'][n];assert a['student_sha256']==p['student_sha256']
 assert (a['seed'],a['N'],a['H'],a['E'],a['settling'],a['fixed_noise'])==(42,2,32,10,30,True)
x=json.loads((R/'raw/env_easywam.json').read_text());y=json.loads((F/'raw/env_easywam.json').read_text())
assert x['packages']==y['packages']
(R/'raw/weights.sha256').write_text(''.join(f'{v}  {P/k}\n' for k,v in p['weights'].items()))
print('R04 weights, sources, harness, packages and plans validated',flush=True)
