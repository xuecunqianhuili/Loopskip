from common20 import *
import datetime
s=read('STATUS.json')
print(datetime.datetime.now(datetime.timezone.utc).isoformat(),'age',round(time.time()-s['ts']),'windows',s['windows'],'candidates',s['candidates'],'updates',s['updates'])
print('sim',s.get('sim'),'headroom',s['headroom_mib'])
print('jobs',[(k,j['pid']) for k,j in s['jobs'].items()])
print('receipts', [f.stem for f in sorted(Path('checks').glob('*.json')) if not f.stem.startswith(('demo_task','offline-'))])
for job in ['control','engineering',*[k for k in s['jobs'] if not k.startswith(('label-','t5-','engineering'))]]:
    path=Path('logs/'+job+'.log')
    if path.exists():
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-32768));lines=f.read().decode(errors='replace').splitlines()
        a=[x for x in lines if not x.startswith(('[robosuite','WARNING','  logger','/home/jmguo/code/LooSkip/Agent/R20/tmp/'))]
        print(job, (a[-1] if a else 'building')[:210])
for path in ['logs/sim_prepare_v2.log','logs/demo_audit.log','logs/lanes.jsonl']:
    if Path(path).exists():print(path,Path(path).read_text().strip().splitlines()[-1][:185])
