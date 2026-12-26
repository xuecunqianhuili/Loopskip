import itertools,os,re,collections,json
from pathlib import Path
d=Path('Agent/R14B/runtime/publication')
def yes(p,n):
    exp=p.parts[1]
    child=p.parts[2]
    dep=len(p.parts)
    if p.is_symlink() or not p.is_file() or n>5*2**20:return False
    if exp=='R14B':
        return (child=='src' and p.suffix in ('.py','.ready')) or (dep==3 and p.suffix=='.sh') or (child=='plans' and p.stem in ('paths','waves','comparisons','frozen')) or (child=='review' and dep==4 and p.suffix=='.md')
    if 'R13A'==exp and child=='review':
        return dep==4 and p.suffix in ('.md','.diff','.sha256')
    if p.name in ('authorized.json','authorization.md','handoff.json','deadline.json','access.json') or re.search(r'(?i)(credential|passwd|secret|token|private[_-]key)',p.name):return False
    if p.suffix in ('.py','.sh','.yaml','.yml','.md','.diff','.patch','.tsv','.diffstat') or p.name in ('requirements.txt','twin_requirements.txt'):return True
    if p.suffix=='.sha256' and child not in ('checks','review'):return True
    if child in ('jobs','cohorts','variants','plans','configs') and p.suffix in ('.json','.jsonl','.job') and 'selftest' not in p.parts:return True
    if dep==3 and p.suffix in ('.json','.csv','.png') and p.name.lower() not in ('status.json','raw_index.csv','history.json','freeze.json','per_episode_pairing.csv','paired_windows.csv'):return True
    if child=='results' and dep==4 and p.suffix in ('.png','.csv') and p.name not in ('index.csv','wave_devices.csv','pair_index.csv','infrastructure.csv','b1_rounds.csv','replay_evidence.csv','replay_diff.csv','transition_episodes.csv'):return True
    if child=='results' and dep==4 and p.name in ('offline.json','R12_handoff.json'):return True
    if child=='results' and p.name in ('metrics.json','per_task.csv','summary.csv','table_check.json','timing.json','spec.json') and n<200000:return True
    if child=='checks' and dep==4 and p.name in ('acceptance.json','rev_stats.json','protocol.json','final_validation.json','validation.json','verification.json','review.json','offline.json','final.json','independent.json','paths_review.json','final_audit.json') and n<150000:return True
    if child=='D3_supplement' and p.suffix in ('.csv','.json') and dep==4 and n<524288:return True
    return False
paths=[Path(k) for line in (d/'inventory.txt').read_text().splitlines() for n,k in [line.split('\t',1)] if yes(Path(k),int(n))]
for a in Path('Agent').glob('*/raw'):
 for sub,ds,fs in os.walk(a):
    for f in fs:
        p=Path(sub)/f
        if p.suffix in ('.py','.sh') and p.is_file() and not p.is_symlink():paths.append(p)
paths+=list(Path('Agent/R01/rejected').glob('*.py'))
paths+=[Path('Agent/R13A/weights/README.md')]
paths=sorted(set(paths))
bad=[]
vals=[rb'-----BEGIN [A-Z ]*PRIVATE KEY-----',rb'(?i)(?:gh[pousr]_|github_pat_|hf_|AKIA|sk-[A-Za-z]|xox[baprs]-|eyJhbGci)[a-zA-Z0-9_\-]{15,}',rb'(?i)(?:api[_-]?key|access[_-]?token|passwd|password|authorization|bearer|client_secret|cookie)\s*[:=]\s*["\x27]?[a-zA-Z0-9._/-]{8,}',rb'(?i)https?://[^/@\s]{2,90}:[^/@\s]{2,90}@',rb'(?i)(?:[?&]X-Amz-(?:Credential|Signature)=|Signature=.{20}|AWSAccessKeyId=|access_token=.{10})',rb'(?i)\b(?:10\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b']
pat=[re.compile(v) for v in vals]
for p in paths:
 assert not p.is_symlink() and p.resolve()==Path.cwd()/p
 val=p.read_bytes()
 if p.suffix!='.png':val.decode('utf-8')
 for idx,rx in enumerate(pat):
    found=rx.search(val)
    if found:bad.append((str(p),idx,val[:found.start()].count(b'\n')+1))
print('files',len(paths),'total MiB',sum(p.stat().st_size for p in paths)/2**20,'dirs',collections.Counter(p.parts[1] for p in paths))
print('types',collections.Counter(p.suffix for p in paths))
print('flags',len(bad),bad[:24])
(d/'selected.txt').write_text(''.join(str(p)+'\n' for p in paths))
(d/'flags.json').write_text(json.dumps(bad))
