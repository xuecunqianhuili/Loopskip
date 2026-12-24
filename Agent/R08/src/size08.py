from devices import snapshot,env_for
from common import *
import subprocess
s=snapshot()
assert len(s['eligible'])==8
idx=min(s['devices'],key=lambda x:x['available_mib'])['id']
subprocess.run([sys.executable,'src/capacity.py'],check=True,env=env_for([idx]))
