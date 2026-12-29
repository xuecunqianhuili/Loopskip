"""Idempotent CPU-only recovery of R19A v2 Dev200. Never launches a simulator."""
import fcntl
import json
import os
import sys
from selection19 import scan,progress,p
from freeze19 import READY,pending,freeze

def main():
    os.umask(0o077)
    with (p.HERE/'expert.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(status='BUSY',owner='expert')))
            return 75
        rows,scenes,counts=scan()
        if sum(counts)<200:
            p.check(not READY.exists(),'invalid or missing evidence under frozen release')
            pending(rows)
            result=progress(counts)
        else:
            result=freeze(rows,scenes,counts)
        print(json.dumps(result))
        return 0

if __name__=='__main__':
    sys.exit(main())
