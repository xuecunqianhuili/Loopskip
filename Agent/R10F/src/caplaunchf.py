from launch10 import *
with (RUN/'accum.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dev=max(resources(),key=lambda q:q['free_MiB'])
    assert dev['free_MiB']>=13500
    e=env_for([dev['gpu']]);e.update(MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    sys.exit(invoke([os.environ['TRAIN'],'src/capacityf.py'],e,'ACCUM',f.fileno()))
