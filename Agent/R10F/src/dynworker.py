"""One resident R10F model. Accept only complete immutable B4 wave IDs on a private pipe."""
import os,sys,signal,time,traceback
from multiprocessing.connection import Connection
import dynproto as dy
import workerf as base
from devices import require,rendering,now
from common import LOG

def serve(case,stage,attempt,control,journal,worker_key=None):
    import torch
    g=int(os.environ['R08_GPU'])
    journal.event('verify_protocol')
    pl=dy.verified()
    actual=dy.physical(pl,g,worker_key)
    sign=dy.signature()
    journal.event('check_device',physical=actual,protocol_sha256=pl['protocol_sha256'],dynamic_sha256=sign)
    require(g)
    rendering()
    from inference import Resident
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    meta=dy.spec(case,pl)
    p=pl['protocol']
    assert os.environ['CUDA_VISIBLE_DEVICES']==actual['uuid']
    assert int(os.environ['MUJOCO_EGL_DEVICE_ID'])==actual['egl']
    assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==actual['uuid']
    assert meta==dy.read(dy.RESULTS/case/'spec.json')
    if stage=='formal':
        gate=dy.read(dy.C/f'repeat_{case}.json')
        restart=dy.read(dy.C/f'restart_{case}.json')
        assert gate['status']=='PASS' and gate['spec']==meta and gate['differences']==0
        assert restart['status']=='PASS' and restart['repeat_sha256']==dy.digest(dy.C/f'repeat_{case}.json')
        if case in dy.HISTORY:assert dy.read(dy.C/f'reuse_{case}.json')['reused'] is False
    if stage=='transfer':assert case=='F3_42'
    journal.event('load_model',physical=actual)
    policy=Resident(case,dy.model_path(meta['model']),8,8,5,noise_seed=meta['noise_seed'])
    server=base.make_server(policy)
    assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    assert not any(any(k in name.lower() for k in ('lora','future_head','aux_head'))
                   for name,_ in policy.net.named_parameters())
    with base.clients(journal) as (pipes,procs):
        info=dict(worker_pid=os.getpid(),clients=[proc.pid for proc in procs],attempt=attempt,
                  started=now(),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  physical=actual,dynamic_sha256=sign,signature=meta)
        journal.event('ready',physical=actual,clients=info['clients'])
        control.send(('ready',g))
        while True:
            try:w=control.recv()
            except EOFError as exc:raise SystemExit(75) from exc
            assert type(w)==int
            if w==-1:break
            assert 0<=w<len(p['waves'])
            if stage=='transfer':
                target=dy.transfer_path(case,g,w)
            else:
                assert stage=='formal' or w in p['repeat']
                target=dy.wave_path(case,stage,w)
            assert not target.exists(),target
            wave=p['waves'][w]
            logical=p['topology'][wave['worker']]
            assert w==wave['wave'] and wave['gpu']==logical['gpu']
            journal.event('wave_start',wave=w,slots=wave['slots'],logical=logical,physical=actual)
            print(now(),case,stage,'start',w,'logical',logical['gpu'],'physical',g,flush=True)
            t0=time.monotonic()
            callback=base.save_inputs if case=='F3_42' and stage in ('repeatA','repeatB') and w==0 else None
            rows=base.execute(server,meta,logical,wave,pipes,callback,torch.cuda.synchronize,journal)
            for row in rows:row['physical']=actual
            entry=dict(rows=rows,sha256=dy.canonical(rows),execution=dict(info,topology=logical),
                       end=now(),wave_s=time.monotonic()-t0,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                       reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
            dy.validate_placement(entry,meta,pl,w,g)
            dy.atomic(target,entry)
            journal.event('committed',wave=w,sha256=entry['sha256'],logical=logical,physical=actual)
            control.send(('completed',w))
            print(now(),case,stage,'committed',w,'steps',[r['steps'] for r in rows],flush=True)

def main(case,stage,attempt,parent_pid,pipe_fd,worker_key=None):
    assert case in dy.CASES and stage in ('repeatA','repeatB','formal','transfer') and attempt.isdigit()
    g=int(os.environ['R08_GPU'])
    signal.signal(signal.SIGTERM,base.controlled_exit)
    base.follow_parent(int(parent_pid))
    folder=LOG/'eval'/case/stage/attempt
    journal=base.Journal(folder,g)
    if worker_key is not None:
        actual=dy.physical(dy.read(dy.PLAN),g,worker_key)
        assert stage!='transfer' or actual['worker']==g
        journal.path=folder/f'gpu{worker_key}_events.jsonl'
        journal.state['worker']=actual['worker']
    with Connection(int(pipe_fd)) as control:
        try:
            journal.event('startup',case=case,stage=stage,attempt=attempt,parent_pid=int(parent_pid))
            serve(case,stage,attempt,control,journal,worker_key)
            journal.event('complete')
        except BaseException as exc:
            journal.event('interrupted',exception=repr(exc),trace=traceback.format_exc())
            raise

if __name__=='__main__':main(*sys.argv[1:])
