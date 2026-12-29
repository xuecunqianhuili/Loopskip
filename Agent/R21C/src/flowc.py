from trackc import *
def queue():
 q=[]
 if Path('run/demo_ready').exists() and number()<360:
  q.append(dict(name='demo',args=['src/democ.py','worker'],kind='demo',native=False,parallel=1 if not number() else min(360-number(),len(os.sched_getaffinity(0)))))
 return q
