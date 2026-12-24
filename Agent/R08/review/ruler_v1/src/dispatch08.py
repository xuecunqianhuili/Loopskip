import subprocess,socket,shutil,time,csv,math
from common import *
from devices import now,env_for,snapshot

TEST=C/'tmp_ckpt_test'
CFG=C/'training_config.json'
def config():
    pick=read(C/'capacity.json')['runs'][-1]
    assert pick['fit']
    return dict(source=OFFICIAL_SHA,stats_sha256=OFFICIAL_STATS_SHA,micro=pick['micro'],recompute=pick['recompute'],
        use_gradient_checkpointing=True,checkpoint_stride=pick['checkpoint_stride'],
        workers=2,accum=16//pick['micro'],world=8,global_batch=128,horizon=8,execution=8,loops=4,epochs=30,
        per_epoch=PER_EPOCH,steps=STEPS,warmup=WARM,min_lr_factor=.01,peak=[1e-4,2e-5],seed=42,
        betas=[.9,.95],eps=1e-8,decay=.01,clip=1.,amp='bf16',weights='fp32',tf32=True,sdpa=True,fused=True,
        normalization='min/max',loss=dict(fm=.5,local=1,end=.5,grip=.1,sc_fraction=.25,N=[8,5,4,2]))

def launch(mode):
    assert os.getenv('TMUX')
    assert read(C/'gate0.json')['status']=='PASS'
    env=env_for(list(range(8)))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        env['NCCL_RAS_ADDR']=f'127.0.0.1:{sock.getsockname()[1]}'
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NCCL_DEBUG='WARN',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=8','src/train08.py',mode]
    log=LOG/f'{mode}.log'
    assert len(snapshot()['eligible'])==8
    with log.open('a') as f:
        print(now(),cmd,file=f,flush=True)
        p=subprocess.Popen(cmd,stdout=f,stderr=f,env=env)
        save(LOG/'process.json',dict(pid=p.pid,started=now(),mode=mode))
        if p.wait(): raise subprocess.CalledProcessError(p.returncode,cmd)
    return read((C if mode=='train' else TEST)/f'{mode}_done.json')

def gate():
    assert not (C/'checkpoint_gate.json').exists()
    TEST.mkdir(exist_ok=True)
    if not CFG.exists(): save(CFG,config())
    cfg=read(CFG)
    def stage(mode):
        done=TEST/f'{mode}_done.json'
        if not done.exists():
            curve=TEST/f'{mode}.csv'
            if curve.exists(): curve.rename(LOG/f'{mode}_attempt_{time.time_ns()}.csv')
            launch(mode)
        res=read(done)
        assert res['config']==cfg
        with (TEST/f'{mode}.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==res['step']-res['started_step']
        assert all(math.isfinite(float(v)) for row in rows for v in row.values())
        return res
    dry=stage('dry')
    assert dry['minimum_free_gib']>=4 and dry['max_data_wait']<.05 and dry['step']==50
    a=stage('save')
    b=stage('reload')
    assert a['step']==b['started_step']==10 and b['step']==15
    assert a['pid']!=b['pid'] and len({a['pid'],b['pid'],dry['pid']})==3
    reload=read(TEST/'reloaded.json')
    assert reload['step_error']==reload['lr_error']==reload['ema_max_abs_error']==0 and reload['stats_rejected']
    subprocess.run([sys.executable,'src/eval08.py','gate1',str(TEST/'ema.pt')],check=True)
    result=read(TEST/'forward.json')
    assert result['status']=='PASS' and result['sha256']==read(TEST/'ema.json')['sha256']
    gate=dict(status='PASS',utc=now(),dry=dry,save=a,reload=b,regression=reload,forward=result,
        trial_checkpoint=read(TEST/'restart.json'),gradients=read(TEST/'dry_gradient.json'),
        dry_trajectory=(TEST/'dry.csv').read_text().splitlines(),official_clean_start=True)
    assert not (OUT/'train_metrics.csv').exists() and not any((OUT/'checkpoints').iterdir())
    save(C/'checkpoint_gate.json',gate)
    shutil.rmtree(TEST)

if __name__=='__main__': gate()
