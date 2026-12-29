import sys,os,subprocess as sp,json,time
from pathlib import Path as P
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from receipt import render
W=P(os.environ['WORK']);R=os.environ['RUN_ID']
def read(p):return json.loads(P(p).read_text())
assert len(sys.argv)==3 and P(sys.argv[1])==P.cwd()==W and sys.argv[2]==R==read('STATUS.json')['run_id']
env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
out=[]
for setting in ('clean','randomized'):
 while True:
  s=read('STATUS.json');assert s['run_id']==R
  if 'harness_'+setting in s['results']:break
  time.sleep(3)
 render()
 n=P(s['results']['native_'+setting][0]);h=P(s['results']['harness_'+setting][0])
 dst=W/'checks'/f'{setting}_pair.json'
 sp.run([sys.executable,'checks/recheck.py','--native',str(n/'result.json'),'--harness',str(h/'result.json'),'--out',str(dst)],check=True,env=env)
 out.extend(['--pair',str(dst)])
 sp.run([sys.executable,'checks/throughput.py',*out],check=True,env=env)
