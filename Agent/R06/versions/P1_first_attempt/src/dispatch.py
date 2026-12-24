"""Run 8-rank DDP on the authorized UUIDs only. The dry run always uses a new process group."""
import time,subprocess,sys,os
from common import *
from devices import env_for,now,snapshot

def ready():
    info=snapshot()
    assert len(info['eligible'])==8
    return min(x['available_mib']/1024 for x in info['devices'])

def launch(cfg):
    assert os.getenv('TMUX')
    avail=ready()
    root=OUT/cfg['directory']
    root.mkdir(parents=True,exist_ok=bool(cfg.get('resume')))
    stage=cfg['stage']
    file=root/f"config{'_resume' if cfg.get('resume') else ''}.json"
    cfg.update(available_gib=avail,cards=list(range(8)),accum=16//cfg['micro'])
    save(file,cfg)
    print(now(),'launch',cfg,flush=True)
    env=env_for(list(range(8)))
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        env["NCCL_RAS_ADDR"]=f"127.0.0.1:{sock.getsockname()[1]}"
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NCCL_DEBUG='WARN',TORCH_NCCL_ASYNC_ERROR_HANDLING='0' if cfg['graph_train'] else '1')
    cmd=[os.environ['TRAIN'],'-m','torch.distributed.run','--standalone','--nproc_per_node=8','src/train06.py',str(file)]
    filename=LOG/(root.name+'.log')
    with filename.open('a') as stream:
        print('launch',now(),cmd,file=stream,flush=True)
        subprocess.run(cmd,env=env,stdout=stream,stderr=stream,check=True)
    return read(root/'done.json')

def dry(stage,*,graph=True,micro=None,recompute=None,workers=2):
    sizing=read(C/f'{stage}_sizing.json')
    pick=sizing['runs'][-1]
    assert pick['fit']
    source=read(C/f"{'P0' if stage=='P1' else base()}_export.json")['sha256']
    label=f"dry_{stage}_{int(time.time())}"
    cfg=dict(stage=stage,dry=True,source=source,micro=micro or pick['micro'],recompute=pick['recompute'] if recompute is None else recompute,
        workers=workers,graph_train=graph,directory='training/'+label)
    report=launch(cfg)
    assert report['minimum_free_gib']>=4 and report['max_data_wait']<.05 and report['step']==50
    save(C/f'{stage}_dry.json',report)
    mb=cfg['micro']
    with (OUT/'audit_architecture.md').open('a') as f:
        print(f"""
## {stage} 试跑与正式配置

50 步稳定段采用第 16–50 步。{mb} × 累积 {16//mb} × 8 卡 = 128。每个 epoch 末批保留全部实际窗口，按全局有效数求均值。重计算 {cfg['recompute']}，训练图捕获 {graph}，DataLoader 每卡 {workers} 进程、pin_memory、persistent_workers、预取 4。每次更新仅末微批同步，第 2、13、25、50 步跨卡梯度范数一致。试跑 {report['sec_step']:.4f} 秒/步，分配峰值 {report['peak_alloc_gib']:.2f} GiB，预留峰值 {report['peak_reserved_gib']:.2f} GiB，最小实测余量 {report['minimum_free_gib']:.2f} GiB，各卡最大数据等待 {report['max_data_wait']:.3%}。记录在 checks/{stage}_dry.json。训练按相同配置重置到第 0 步。
""",file=f)
    return report

def full(stage,resume=False):
    t=read(C/f'{stage}_dry.json')
    return launch(dict(t['config'],dry=False,resume=resume,directory=f'training/{stage}'))

if __name__=='__main__':
    if sys.argv[1]=='dry': dry(sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
    else:
        assert sys.argv[1] in ('full','resume')
        full(sys.argv[2],sys.argv[1]=='resume')

