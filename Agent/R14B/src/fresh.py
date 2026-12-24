"""Stage a new empty results namespace below this experiment. Never overwrite an existing run."""
import sys,os,re,json,shutil,subprocess
from pathlib import Path
D=Path(__file__).resolve().parents[1]
base=Path('/home/jmguo/code/LooSkip/Agent/R14B')
def new(name,start=True):
    assert D==base and re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',name)
    dst=base/'replicas'/name/'R14B'
    assert dst.resolve()==dst
    dst.mkdir(parents=True,exist_ok=False)
    for k in ('src','plans','checks','results','review','recordings','logs','runtime'):
        (dst/k).mkdir()
    deps=base.parent
    # Only source-root references are rebased. No plan, signature check or numerical operation is dropped.
    for f in [*sorted((D/'src').glob('*.py')),D/'env.sh',D/'reproduce_commands.sh']:
        code=f.read_text()
        if f.name=='env.sh':code=code.replace('$(realpath "$R14ROOT/../..")',str(deps.parent))
        if f.name=='proto14.py':
            code=code.replace('D.parent==OUT.parent',f'OUT.parent==Path({str(deps)!r}) and D.is_relative_to(Path({str(D)!r}))')
        if f.name in ('rev_history.py','rev_raw.py','paths14b.py'):
            code=code.replace('OUT.parents[1]',f'Path({str(deps.parent)!r})').replace('OUT.parent ',f'Path({str(deps)!r}) ').replace('OUT.parent/',f'Path({str(deps)!r})/')
        if f.name in ('seal.py','rev_archive.py','step0b.py','benchio.py','report.py','acceptance.py'):
            code=code.replace('D.parent/',f'Path({str(deps)!r})/')
        out=dst/f.relative_to(D)
        out.write_text(code)
        if f.suffix=='.sh':out.chmod(0o700)
    for f in [*sorted((D/'src').glob('*.ready')),*(D/f'plans/{k}.{ext}' for k in ['paths','comparisons'] for ext in ['json','sha256'])]:
        shutil.copy2(f,dst/f.relative_to(D))
    print(dst,flush=True)
    if start:subprocess.run(['bash','reproduce_commands.sh','resume'],cwd=dst,check=True)
    return dst
if __name__=='__main__':new(sys.argv[1])
