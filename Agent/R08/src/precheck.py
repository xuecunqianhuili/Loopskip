from common import *
from devices import snapshot,env_for,now
from concurrent.futures import ThreadPoolExecutor
import subprocess
def run(i):
    with (LOG/f'health_{i}.log').open('a') as out:
        subprocess.run([os.environ['EASY'],'src/devices.py','probe'],env=env_for([i]),stdout=out,stderr=out,check=True)
    return read(C/f'health_{i}.json')
if __name__=='__main__':
    assert os.getenv('TMUX')
    s=snapshot()
    assert s['eligible']==list(range(8)),s['eligible']
    with ThreadPoolExecutor(8) as pool:
        devices=list(pool.map(run,range(8)))
    save(C/'health.json',dict(status="PASS",utc=now(),initial=s,results=devices))
