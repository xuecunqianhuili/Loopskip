from launch10 import *
with (RUN/'single.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (C/'G2.json').exists()
    while True:
        dev=max(resources(),key=lambda q:q['free_MiB'])
        log('admission.jsonl',dict(label='G012',utc=now(),device=dev,minimum=13400))
        if dev['free_MiB']>=13400:
            e=env_for([dev['gpu']]);e.update(MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
            code=invoke([os.environ['TRAIN'],'src/gatesf.py'],e,'G012',f.fileno())
            if code!=75:sys.exit(code)
        time.sleep(75)
