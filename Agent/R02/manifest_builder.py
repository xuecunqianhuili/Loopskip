"""Build a self-contained index. No queue mutation or model inference."""
from pathlib import Path
import hashlib,datetime,json,os,platform,subprocess,sys,time
from bench_records import read,native
R=Path(__file__).resolve().parent
D=R/'raw';P=R.parents[1];H=Path('/home/shared/RoboSIM/vla-evaluation-harness')
def sha(p):
    digest=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):digest.update(block)
    return digest.hexdigest()
def git(r,*args):return subprocess.check_output(['git','--no-optional-locks','-C',str(r),*args]).decode().strip()
def index(patterns):return sorted(set(p for g in patterns for p in R.glob(g) if p.is_file()))
def artifacts(paths):return {str(p.relative_to(R)):sha(p) for p in paths}
def main():
    import zoneinfo
    ts=datetime.datetime.now(zoneinfo.ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    status=read(R/'status.json')
    freeze=read(R/'freeze.json')
    assert all(sha(R/k)==v for k,v in freeze['files'].items())
    plans=[]
    for f in sorted((D/'bench').glob('*/plan.json'),key=lambda f:read(f)['start']):
        a,db,items,rows,errs=native(f.parent.resolve())
        n=a['name']
        s=f.parent/'summary.json'
        summary=read(s) if s.is_file() else {}
        attempts=[]
        for t in sorted(f.parent.glob('attempt-*')):
            path=t/'launch.json'
            attempts.append(dict(folder=str(t),start=read(t/'start.json'),
              server=read(path)['config']['server'] if path.exists() else None,
              workers=read(t/'children.json') if (t/'children.json').exists() else None,
              exit=read(t/'exit.json') if (t/'exit.json').exists() else None))
        plans.append(dict(name=n,plan=str(f),plan_sha256=sha(f),eval_id=a['eval_id'],db=str(db),
            stable_db_sha256=sha(db) if db.is_file() and status['phase']=='closed' else None,
            submitted=len(rows),total=len(a['jobs']),committed_tasks=[a['queue'][i]['name'] for i in rows],
            result_failures=[a['queue'][i]['name'] for i,r in rows.items() if r['status']=='fail'],
            pending=[j['name'] for i,j in enumerate(a['queue']) if i not in rows],
            native_errors=[e['failure_reason'] for e in errs],records=str(f.parent/'episodes.jsonl'),
            summary=str(s),export_dir=summary.get('export_dir'),attempts=attempts))
    status_jobs=read(R/'status.json')['jobs']
    code=index(['*.py','*.sh','work/*.py','work/loopskip/**/*.py','work/scripts/wam_libero/**/*.sh',
                'work/third_git/LoopedWAM/src/**/*.py','jobs/*.json','cohorts/*.json','work/outputs/libero_config/config.yaml'])
    ledger=index(['*.csv','*.md','status.json','code.diff','split.json','harness_lock.json','sample_lock.json','freeze.json',
       'raw/*json','raw/parent.*','raw/weights*','raw/imports.log','raw/logs/*.log','raw/stats/*.json',
       'raw/events.jsonl','raw/heartbeats.jsonl','raw/campaign.jsonl','raw/cpu_b1.jsonl','raw/*.csv',
       'raw/bench/*/summary.json','raw/bench/*/episodes.jsonl','raw/bench/*/tasks/*.json','raw/bench/*/traces/*.jsonl','raw/prior_export.sha256','raw/original05_weights.sha256','raw/close_checks.jsonl','raw/review_check.md','raw/RETURN.pre_close.md','raw/stats/*.md','raw/bench/*/attempt-*/*.json','autoresearch/*/*'])
    text={str(f.relative_to(P)):sha(f) for f in sorted((P/'data/prepared/libero/text').glob('*.pt'))}
    h=read(R/'harness_lock.json')['fingerprint']
    assert all(sha(k)==v for k,v in h.items())
    out=dict(timestamp=ts,root=str(R),original_root=str(P),start=1797348145,deadline=1797379200,timezone='Asia/Shanghai',
       status=status['phase'],stop_training=1797376500,stop_dispatch=1797377700,stop_compute=1797378300,
       parent=git(P,'rev-parse','HEAD'),archived_parent_status='raw/parent.status',archived_parent_diff='raw/parent.diff',
       history03=git(P/'experiments/2026-12-15/03-layer-skip','rev-parse','HEAD'),
       initial_commit=git(R,'rev-parse','20c1c2c'),commit=git(R,'rev-parse','HEAD'),commits=git(R,'log','--format=%h %s').splitlines(),
       loopedwam=git(R/'work/third_git/LoopedWAM','rev-parse','HEAD'),loopedwam_status=git(R/'work/third_git/LoopedWAM','status','--short'),
       environment=dict(conda='easywam',executable=sys.executable,version=sys.version,cwd=str(R/'work'),
          host=platform.node(),CPU='Xeon Gold 6330',CUDA_VISIBLE_DEVICES='',gpu_allocation=None,precision='CPU FP32',
          imports=(D/'imports.log').read_text(),init='source '+str(R/'env.sh'),tmux=status['session'],controller_pid=status['controller']),
       harness=dict(path=str(H),version='0.8.1.dev3+ga7d3f9d7f',main=(H/'.git/refs/heads/main').read_text().strip(),files=h),
       dependencies={str(P/line.split()[1]):line.split()[0] for line in (D/'weights.sha256').read_text().splitlines()},text_features=text,
       inference=read(R/'sample_lock.json'),freeze=freeze,closed_loop_config=read(R/'harness_lock.json'),original_snapshots=[str(p) for p in sorted(D.glob('original_*.json'))],
       native_queues=plans,index='raw/episodes.csv',job_history=status_jobs,scheduler_events='raw/events.jsonl',campaign_commands='raw/campaign.jsonl',
       resolution={'raw/logs/closing_export.log':'table variable order corrected, raw/logs/closing_export_fixed.log passed with unchanged data hashes','14-paced':'15-paced-fix, before issuing jobs','raw/logs/parity.log':'test double fixed in raw/parity_queue6.json','raw/logs/check0236.log':'PLAN byte hash restored and rechecked, execution appendix in EXECUTION.md'},
       offline_files={g:artifacts(index([f'raw/{g}/*.npz'])) for g in ['pilot','train','dev','test']},code_sha256=artifacts(code),artifact_sha256=artifacts(ledger))
    target=R/'manifest.json'
    tmp=R/'manifest.tmp'
    tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2))
    tmp.replace(target)
    print('manifest',ts,out['status'],len(plans),'native eval_ids',len(code),'code and queue hashes')
if __name__=='__main__':main()
