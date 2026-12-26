"""Review the first complete group in parallel, without pausing the other case."""
from controller import *
cases=sys.argv[1:]
assert cases and set(cases)<=set(GROUPS)
stats=subprocess.Popen([sys.executable,'src/stats_c.py'])
try:
    for c in cases:
        if c not in get(CHECK/'audit_c.json',{}).get('groups',{}):
            subprocess.run([sys.executable,'src/audit_c.py',c],check=True)
finally:
    result=stats.wait()
assert result==0
subprocess.run([sys.executable,'src/report_c.py'],check=True)
