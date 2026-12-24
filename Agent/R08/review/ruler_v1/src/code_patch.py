"""Reconstruct every R08 implementation file as a repo-relative add-only patch."""
import subprocess
from common import OUT,ROOT
paths=[OUT/name for name in ('env.sh','reproduce_commands.sh','audit_architecture.md')]
paths+=sorted((OUT/'src').rglob('*.py'))
patch=OUT/'code_diff.patch'
tmp=patch.with_suffix('.tmp')
with tmp.open('wb') as f:
    for p in paths:
        r=subprocess.run(['git','diff','--no-index','--no-ext-diff','--no-color','/dev/null',str(p.relative_to(ROOT))],
                         cwd=ROOT,stdout=f)
        assert r.returncode==1
tmp.replace(patch)
