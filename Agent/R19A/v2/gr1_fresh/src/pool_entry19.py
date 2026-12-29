"""Set an isolated Unix endpoint for one leased process, then run the sealed worker."""
import json,os,runpy,sys
from base19 import A,check,sha
import textserver19
if __name__=='__main__':
    script,raw=sys.argv[1:]
    j=json.loads(raw)
    check(os.environ.get('R19A_LEASE') and j['domain']=='robocasa_gr1' and
          j['endpoint']=='second' and j['endpoint_entry']==sha(__file__),'endpoint scope')
    check((j['stage']=='text' and j.get('graphtext') and script=='src/graphtext19.py') or
          (j['stage']=='score' and j.get('remote') and script=='src/engine19.py'),'endpoint binding')
    textserver19.CONTROL=A/'control/t5b'
    sys.argv=[script,raw]
    runpy.run_path(script,run_name='__main__')
