"""Keep the human-readable archive current across disconnects without touching training workers."""
from common import *
import os,time,subprocess,datetime,traceback
from devices import now

def refresh():
    print(now(),'refresh',flush=True)
    subprocess.run([os.environ['TRAIN'],'src/report.py','partial'],check=True)

def loop():
    last=None;published=0
    while True:
        time.sleep(10)
        if not (LOG/'state.json').exists():continue
        s=read(LOG/'state.json')
        if s['stage']=='COMPLETE':break
        if s['stage']=='BLOCKED':
            if s.get('previous',{}).get('stage')!='verify':refresh()
            break
        if s['stage']!='TRAIN':continue
        stage=s['model']
        path=OUT/'training'/stage/'live.json'
        if not path.exists():continue
        point=read(path)
        if stage!=last:
            last=stage
            published=0
        if point['step']>=STEPS-100:continue
        if time.time()-published>=1800:
            try:
                refresh();published=time.time()
            except Exception:
                traceback.print_exc();time.sleep(60)

if __name__=='__main__':loop()
