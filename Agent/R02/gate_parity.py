import json,hashlib,time
from pathlib import Path
R=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
a=read(R/'raw/parity5.json')
assert sha(R/'raw/logs/parity.log')==a['sha256'] and a['passed_direct_inference'] and a['threshold']['normal_changes']==0
assert max(a['maxima'][k] for k in ('norm','raw','cmd'))<1e-4
f=sorted((R/'raw').glob('parity_queue6*.json'))[-1]
b=read(f)
assert b['pass'] and b['code_digest']==sha(R/'work/r02_infer.py')
assert b['sessions']['A']['replans']==[0,8]
assert b['sessions']['G6']['replans']==[0]
assert b['sessions']['joint']['replans']==[0]
proof=dict(time=time.time(),summary5=sha(R/'raw/parity5.json'),queue6=sha(f),code_digest=b['code_digest'])
proof['pass']=True
with (R/'raw/parity_ok.json').open('x') as f:json.dump(proof,f)
