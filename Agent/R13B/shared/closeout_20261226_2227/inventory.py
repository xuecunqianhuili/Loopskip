"""Read committed R13 files only. No torch load, jobs, network, or simulator."""
from pathlib import Path
import hashlib, json, os, datetime, collections
H=Path(__file__).resolve().parent
b=H.parents[1]; a=b.parent/'R13A'
def read(p):return json.loads(p.read_bytes())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
hashes={}
def collect(p,want=None):
 p=p.absolute()
 if str(p) not in hashes:
  h=hashlib.sha256()
  with p.open('rb') as f:
   while data:=f.read(4*1024*1024):h.update(data)
  hashes[str(p)]=h.hexdigest()
 if want:assert hashes[str(p)]==want,str(p)
 return hashes[str(p)]
def signed(p):
 d=read(p);assert digest(d['data'])==d['sha256'],p
 collect(p)
 return d['data']
def dump(p,x):
 out=H/p
 with out.with_suffix('.new').open('w') as f:
  json.dump(x,f,indent=1,ensure_ascii=False);f.flush();os.fsync(f.fileno())
 os.replace(out.with_suffix('.new'),out)
m={'training':{},'evaluations':{},'holds':[]}
for domain,folder,official in [('robocasa_gr1','robocasa_gr1','1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'),('robotwin','robotwin50','07d24ff77410e516ac90d24d76d651e2102b09b0458d9d5d86ea18dff39e823e')]:
 d=b/domain
 merge=read(d/'checks/merge.json')
 latest=read(d/'checkpoints/latest.json')
 assert merge['status']=='PASS' and latest['step']==merge['step']==10850
 ck={}
 for p in sorted((d/'checkpoints').glob('*.pt'))+[d/'plans/initial.pt']:
  ok=read(p.with_suffix('.ok'));assert p.stat().st_size==ok['nbytes']
  ck[p.name]=collect(p,ok['sha256'])
 assert ck['update_10850.pt']==latest['sha256']==merge['checkpoint']
 for p in sorted((d/'checkpoints').glob('*.ok'))+sorted((d/'checkpoints').glob('*.json'))+sorted((d/'plans').glob('*'))+sorted((d/'checks').glob('*.json'))+[d/'logs/updates.jsonl',d/'run/progress.json']:
  if p.is_file(): collect(p)
 for p in [d/'weights/dataset_stats.json',a/'weights'/folder/'LoopedWAM-E/dataset_stats.json']:collect(p,merge['stats_sha256'])
 collect(d/'weights/F10850_merged.pt',merge['sha256'])
 collect(a/'weights'/folder/'LoopedWAM-E/policy.pt',official)
 gates=[read(d/f'checks/G{i}.json')['status'] for i in range(5)]
 assert gates==['PASS']*5
 schedule=read(d/'plans/schedule.json')
 m['training'][domain]=dict(end=latest,ema=ck['ema_10850.pt'],merged=merge['sha256'],stats=merge['stats_sha256'],official=official,gates=gates,
    plan={k:schedule[k]for k in ('revision','positions','windows','epochs','covered_episodes','future','valid_windows','unique','D','E','H')},retained=ck)
 print(domain,'signed checkpoint and weight files OK',len(ck),flush=True)
for d in [b/'robotwin',b/'robocasa_gr1',b/'robotwin/recovery',b/'robocasa_gr1/official_e_fp32']:
 for p in sorted((d/'run').glob('stop*')):
  m['holds'].append(str(p))
 for p in sorted((d/'results').glob('*')):
  if not p.is_dir() or len(p.name)!=64:continue
  scenes=d/'plans/eval'/p.name/'full'
  results=sorted((p/'C').glob('*.json'))
  by=collections.Counter()
  for rec in results:
   x=signed(rec)
   assert x['sig']==p.name and x['kind']=='full'
   c,i=map(int,rec.stem.split('-'))
   assert by[c]==i and i==x['trial']['trial']
   by[c]+=1
  bound=sorted(scenes.glob('*.json'))
  for sc in bound:signed(sc)
  if (p/'report.json').exists():collect(p/'report.json')
  m['evaluations'][p.name]=dict(result_path=str(p/'C'),scene_bank=str(scenes.resolve()),count=len(results),bound=len(bound),by_cell=dict(by),
    bound_only=sorted({s.stem for s in bound}-{s.stem for s in results}))
  print(p.name[:10],len(results),len(bound),flush=True)
 for mf in sorted((d/'plans/eval').glob('*/manifest.json')):
  if mf.parent.name not in m['evaluations'] and (d/'run/eval_F.json').exists() and mf.parent.name==read(d/'run/eval_F.json')['sig']:
   bank=mf.parent/'full'
   m['evaluations'][mf.parent.name]=dict(result_path=str(d/'results'/mf.parent.name/'C'),count=0,bound=len(list(bank.glob('*.json'))),scene_bank=str(bank.resolve()))
  if mf.parent.name in m['evaluations']:
   for f in [mf,mf.parent/'layout.json',*sorted((mf.parent/'selftest').glob('*.json'))]:
    collect(f)
 for root in ('eval','eval_lease'):
  for f in (d/root).glob('*.py'): collect(f)
for p in (b/'shared/src').glob('*.py'): collect(p)
for p in (b/'shared/eval').glob('*.py'): collect(p)
for p in (b/'robotwin/recovery/checks/eval').glob('452961*/**/*.json'):collect(p)
for p in (b/'robocasa_gr1/official_e_fp32/checks/eval').glob('0afad5*/**/*.json'):collect(p)
assert len(m['holds'])==9
m.update(timestamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),files=len(hashes))
dump('inventory.json',m)
with (H/'SHA256SUMS.new').open('w') as f:
 for p,v in sorted(hashes.items()):f.write(f'{v}  {p}\n')
 f.flush();os.fsync(f.fileno())
os.replace(H/'SHA256SUMS.new',H/'SHA256SUMS')
print('files',m['files'])
