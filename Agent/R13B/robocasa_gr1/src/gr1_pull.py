from gr1_common import *
import fcntl,random
from concurrent.futures import as_completed
def index():
    content=(META/'manifest.json').read_bytes()
    assert hashlib.sha256(content).hexdigest()=='55f265b0b5a3ad78403f6b5289a055c9fdab1d7898b4df4ea08958c737ee3412'
    m=json.loads(content)
    assert (m['revision'],m['repo'])==(REV,REPO)
    return m['files']
def work(e):
    try:fetch(e)
    except Exception as exc:return (e['path'],type(exc).__name__,str(exc)[:80])
def main():
    lock=(BASE/'run/data.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=index()
    assert len(files)==48120 and sum(x['size'] for x in files)==42023804165
    from gr1_priority import sort_files
    sort_files(files)
    for round_id in range(5):
        total=count=0
        failed=[]
        begin=time.monotonic()
        last=begin
        w=min(16,max(1,int(os.environ.get('GR1_WORKERS','16'))))
        log('start',os.getpid(),REV,w)
        with ThreadPoolExecutor(w) as pool:
            pending={pool.submit(work,e):e for e in files}
            for f in as_completed(pending):
                e=pending[f]
                err=f.result()
                if err is None:
                    count+=1
                    total+=e['size']
                else:
                    failed.append(err)
                    if len(failed)<=20:log('error',err)
                if time.monotonic()-last>=10 or count==len(files):
                    last=time.monotonic()
                    data=dict(pid=os.getpid(),ts=time.time(),verified=count,bytes=total,total=42023804165,failed=len(failed),round=round_id,MBps=total/1e6/max(1,last-begin))
                    log(data)
                    dump(BASE/'run/download.json',data)
        if not failed:
            dump(BASE/'checks/corpus_sha.json',dict(revision=REV,files=count,bytes=total,manifest_sha256=hashlib.sha256((META/'manifest.json').read_bytes()).hexdigest()))
            return
        dump(BASE/'logs/download_failed.json',failed)
        time.sleep(25)
    raise RuntimeError('download not complete')
if __name__=='__main__':main()
