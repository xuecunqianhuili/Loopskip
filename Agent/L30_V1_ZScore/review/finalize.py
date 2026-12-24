"""Release the full Chinese report and recheck the immutable experiment records."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from common import OUT, ROOT, OFFICIAL_MODEL, OFFICIAL_SHA, OFFICIAL_STATS, OFFICIAL_STATS_SHA
from common import SHA,DIT,read,save,digest
from report30 import REQUIRED, DEST, write
from evidence import audit, C
from write_report import report, detailed_long

BASE='90abcd412fb41598a4292b3224ef90a0bcf3a873'
DELIVERY=C/'delivery.json'
LONG=OUT/'failure_analysis_long.md'
S=OUT/'summary_metrics.json'
PATCH=OUT/'code_diff.patch'
BODY=OUT/'RETURN.md'

def files():
    paths=[p for sub in ('src','review') for p in (OUT/sub).rglob('*')
           if p.is_file() and p.suffix in ('.py','.md','.json','.sh')]
    paths+=[OUT/'reproduce_commands.sh',C/'change_scheduler.py',C/'handoff_eval.py']
    return sorted(paths)

def make_patch():
    candidates=files()
    relative=[str(p.relative_to(ROOT)) for p in candidates]
    existing=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE,'--',*relative],cwd=ROOT)
    assert not existing
    chunks=[]
    for name in relative:
        cp=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',name],cwd=ROOT,stdout=subprocess.PIPE)
        assert cp.returncode==1 and cp.stdout
        chunks.append(cp.stdout)
    return b''.join(chunks)

def check_patch():
    assert PATCH.read_bytes()==make_patch()
    subprocess.run(['git','apply','--check','--reverse',str(PATCH)],cwd=ROOT,check=True)
    with tempfile.TemporaryDirectory(dir=OUT/'runtime/tmp') as space:
        sandbox=dict(os.environ,GIT_CEILING_DIRECTORIES=str(Path(space).parent))
        subprocess.run(['git','apply',str(PATCH)],cwd=space,check=True,env=sandbox)
        for p in files():
            assert p.read_bytes()==(Path(space)/p.relative_to(ROOT)).read_bytes()
    subprocess.run(['bash','-n','reproduce_commands.sh'],check=True,cwd=OUT)

def check_hashes(s):
    f=s['training']['M1']['finished']
    for path,h in [(f['raw_path'],f['raw_sha256']),(f['ema_path'],f['ema_sha256']),(DIT,SHA),
                   (OFFICIAL_MODEL,OFFICIAL_SHA),(OFFICIAL_STATS,OFFICIAL_STATS_SHA),
                   (OUT/'weights/initial.pt',s['initialization']['init_sha256'])]:
        assert digest(path)==h,path
        print('SHA256',Path(path).name,h,flush=True)

def backup():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if DEST.exists() and not any(digest(p)==digest(DEST) for p in DEST.parent.glob('RETURN.prev_*.md')):
        shutil.copy2(DEST,DEST.with_name(f'RETURN.prev_{stamp}.md'))
    old=OUT/'logs/reports'/f'before_release_{stamp}'
    old.mkdir(parents=True)
    for p in (LONG,S,PATCH,BODY,DELIVERY):
        if p.is_file():
            shutil.copy2(p,old/p.name)

def manifest():
    return {k:digest(OUT/k) for k in REQUIRED}

def verify_text(s):
    assert report(s)==BODY.read_text()==DEST.read_text()
    assert BODY.read_bytes()==DEST.read_bytes()
    assert detailed_long(s)==LONG.read_text()
    for p in (BODY,LONG):
        width=0
        for row in p.read_text().splitlines():
            if row.startswith('|'):
                if not width:
                    width=row.count('|')
                assert width==row.count('|'),row
            else:
                width=0
        assert p.read_text().count('`')%2==0
    assert read(DELIVERY)==manifest()
    assert (C/'published.sha256').read_text().strip()==digest(DEST)
    check_patch()

def release(s,review):
    assert review['status']=='PASS' and not s['pending']
    s['review']=review
    s['decision']['advice']='暂缓 K=3 和动态跳层。先补同权重 K=1、N=4，核对重规划边界和训练与部署的输入一致性，再拆分训练配方与结构影响。'
    body=report(s)
    detail=detailed_long(s)
    patch=make_patch()
    backup()
    save(S,s)
    tmp=PATCH.with_suffix('.tmp')
    tmp.write_bytes(patch)
    tmp.replace(PATCH)
    write(LONG,detail)
    write(BODY,body)
    write(DEST,body)
    write(C/'published.sha256',digest(DEST)+'\n')
    save(DELIVERY,manifest())
    verify_text(read(S))
    print('Reports published',digest(DEST))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('report','verify'))
    args=parser.parse_args()
    s=read(S)
    if args.action=='report':
        check_hashes(s)
        release(s,audit(s))
    else:
        verify_text(s)
        check_hashes(s)
        review=audit(s)
        # A repeated CPU acceptance can refresh its timestamp without changing the evidence.
        review['accepted']['utc']=s['review']['accepted']['utc']
        assert review==s['review']
        print('PASS',len(REQUIRED),'files',review['evaluation_sqlite'],'SQLite,',review['evaluation_episodes'],
              'episodes,',review['action_steps'],'controls,',review['timing_rechecked'],'timings,',digest(DEST))
if __name__=='__main__':
    main()
