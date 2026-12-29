"""Disambiguate the attempt PID from the PID entering an event on recovery."""
import warm_replay as warm
import os,hashlib
from pathlib import Path
base=warm.log
digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def log(root,event,**d):
 if 'pid' in d:d['attempt_pid']=d.pop('pid')
 base(root,event,logger_sha256=digest,**d)
if __name__=='__main__':
 warm.log=log
 warm.main()
