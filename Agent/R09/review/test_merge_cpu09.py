"""CPU-only export regression. All synthetic artifacts live in a temporary runtime tree."""
import os
import sys
from pathlib import Path
import tempfile
import subprocess
import time
import hashlib
import json

import common
import torch
import numpy as np
import policy09 as policy
import state09 as state
import deploy09 as deploy

ROOT = common.OUT
SCOPE = ROOT / 'runtime'
ARM = 'CPU_SYNTHETIC'
SEED = 9021
THIS = Path(__file__).resolve()


def isolate(root):
    root = root.resolve()
    assert root.parent == SCOPE and root.name.startswith('merge_cpu_')
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ['TMPDIR'] = str(root)
    tempfile.tempdir = str(root)
    # Prefix only the output globals. Keep all source assets on their original read-only paths.
    for mod in (common, policy, state, deploy):
        mod.OUT = root
        mod.STORE = root / 'weights'
        mod.C = root / 'checks'
        mod.LOG = root / 'logs'
    def guard(event, args):
        if event == 'open':
            path, _, flags = args
            if isinstance(path, (str, bytes, os.PathLike)) and flags & (os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC):
                assert Path(os.fsdecode(path)).resolve().is_relative_to(root), path
        if event in ('os.remove','os.rename','os.mkdir','os.rmdir'):
            for path in args[:2] if event=='os.rename' else args[:1]:
                assert Path(os.fsdecode(path)).resolve().is_relative_to(root), path
    sys.addaudithook(guard)


def crash_mid_save(path):
    """Kill this disposable child during a real torch.save to the publisher's temporary file."""
    original_save = torch.save
    class Interrupted:
        def __init__(self, handle):
            self.file = handle
        def write(self, data):
            limit = 65536
            capacity = limit - self.file.tell()
            n = self.file.write(memoryview(data)[:capacity])
            if self.file.tell() >= limit:
                self.file.flush()
                os.fsync(self.file.fileno())
                os._exit(73)
            return n
        def flush(self):
            self.file.flush()
    def interrupted(obj, handle):
        return original_save(obj, Interrupted(handle))
    torch.save = interrupted
    state.publish(path,dict(step=common.STEPS+1, tensor=torch.arange(65536)))
    raise RuntimeError('Failed to interrupt while writing')


def launch(root, mode):
    return subprocess.run([sys.executable,'-B',str(THIS),mode,str(root)],
                          cwd=root,env=dict(os.environ,TMPDIR=str(root)),check=False).returncode


def verify_native(root):
    from loopedwam.models.elastic import load_elastic
    path = deploy.path_for(ARM)
    policy_net, data = load_elastic(path, common.VAE, device='cpu')
    student = policy_net.student_action.state_dict()
    parent = policy_net.parent.action_expert.state_dict()
    assert student.keys()==parent.keys()==data['student_action'].keys()
    for key, tensor in student.items():
        assert torch.equal(tensor, parent[key]) and torch.equal(tensor, data['student_action'][key])
    for key, tensor in policy_net.step_condition.state_dict().items():
        assert torch.equal(tensor, data['step_condition'][key])
    assert not torch.cuda.is_initialized()
    common.save(root/'native.json', dict(pid=os.getpid(), keys=len(student), step_condition=True))


def test(root):
    started = time.monotonic()
    h = common.digest(common.BASE)
    assert h == common.BASE_SHA
    orig = policy.payload()
    init = common.read(ROOT/'checks/initial.json')
    common.save(root/'checks/initial.json', init)
    common.save(root/'checks/calibration.json', {'lambda':0.123456, 'synthetic':True})
    common.save(root/'plans/manifest.json', dict(base_sha256=h, stats_sha256=common.OFFICIAL_STATS_SHA, synthetic=True))
    rng = torch.Generator().manual_seed(SEED)
    # Independent target list, no reliance on policy.TARGETS to discover missing entries.
    targets=[f'blocks.{i}.self_attn.{key}' for i in range(3,9) for key in ('q','k','v','o')]
    ema={}
    for key in targets:
        m,n = orig['student_action'][key+'.weight'].shape
        ema[key+'.A'] = 0.02 * torch.randn(32,n,generator=rng)
        ema[key+'.B'] = 0.001 * torch.randn(m,32,generator=rng)
    assert all(x.isfinite().all() and x.count_nonzero() for x in ema.values())
    assert sum(x.numel() for x in ema.values())==1572864
    contract = state.contract(ARM)
    obj = dict(step=common.STEPS,ema=ema,contract=contract)
    branch = root/'checkpoints'/ARM
    snapshot = branch/'ep3_ema.pt'
    entry = state.publish(snapshot,obj)
    state.publish(branch/f'step_{common.STEPS:05d}.pt',obj)
    common.save(root/f'checks/train_{ARM}.json',{'ema_sha256':state.hashstate(ema),'synthetic':True})
    print('Published two isolated synthetic records',flush=True)
    assert launch(root,'crash') == 73
    partial = list(branch.glob('ep3_ema.*.tmp'))
    assert len(partial)==1 and partial[0].stat().st_size == 65536
    assert common.read(snapshot.with_suffix('.json')) == entry and common.digest(snapshot)==entry['sha256']
    assert state.hashstate(state.verified(snapshot)['ema']) == state.hashstate(ema)
    print('Old publication recovered after interrupted 65536 byte write',flush=True)

    # Exercise orphan handling for a target that has no durable marker yet.
    dst = deploy.path_for(ARM)
    assert dst.is_relative_to(root)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(b'orphan-test-only')
    deploy.export(ARM)
    orphan=list(dst.parent.glob(dst.stem+'.orphan.*'))
    assert len(orphan)==1 and orphan[0].read_bytes()==b'orphan-test-only'
    published=common.read(dst.with_suffix('.json'))
    assert published['path']==str(dst) and published['bytes']==dst.stat().st_size
    assert published['sha256']==common.digest(dst) and not list(dst.parent.glob('*.tmp'))
    system_check = common.read(root/'checks'/f'matrices_{ARM}.json')
    assert system_check['status']=='PASS'
    print('Production export and matrix checks passed',flush=True)

    merged = torch.load(dst, map_location='cpu', mmap=True, weights_only=False)
    changes, max_diff, aliases, delta_norms = [],0.,0,[]
    for k, old in orig['student_action'].items():
        updated = merged['student_action'][k]
        alias = merged['mot']['mixtures.action.'+k]
        assert torch.equal(updated,alias)
        if torch.equal(updated,old):
            continue
        assert k.endswith('.weight') and k[:-7] in targets
        assert updated.data_ptr()==alias.data_ptr()
        aliases+=1
        a,b=ema[k[:-7]+'.A'],ema[k[:-7]+'.B']
        # Independent FP64 NumPy contraction also detects repeated merging across virtual calls.
        exact=np.einsum('ik,kj->ij', b.numpy(), a.numpy(),dtype=np.float64,optimize=False)
        actual=updated.numpy().astype(np.float64)-old.numpy()
        err=float(np.max(np.abs(actual-exact)))
        max_diff=max(max_diff,err)
        assert err<1.e-6 and float(np.linalg.norm(exact))>0.
        relative=float(np.linalg.norm(actual-exact)/np.linalg.norm(exact))
        assert relative<1.e-3
        delta_norms.append(dict(key=k,abs_max=err,rel_l2=relative))
        changes.append(k)
    assert set(changes)=={k+'.weight' for k in targets} and aliases==24
    assert common.digest(common.BASE)==h
    assert launch(root,'native')==0
    native=common.read(root/'native.json')
    assert native['pid'] != os.getpid()
    assert not torch.cuda.is_initialized()
    result=dict(status='PASS',device='CPU',gpu_initialized=False,scope='synthetic EMA export regression only',
        seed=SEED,source_sha256=h,elapsed_s=time.monotonic()-started,
        source_code={str(p):common.digest(p) for p in (THIS,Path(deploy.__file__),Path(state.__file__),Path(policy.__file__))},
        changed=aliases,unchanged_named_entries=system_check['unchanged'],dual_name_storage_aliases=aliases,
        all_action_aliases_equal=True,independent_fp64_abs_max=max_diff,residuals=delta_norms,
        synthetic_ema_digest=state.hashstate(ema),interrupted_bytes=partial[0].stat().st_size,
        prior_checkpoint_verified=True,orphan_recovered=True,temporary_export_sha256=published['sha256'],
        temporary_export_bytes=published['bytes'],native_loader=native)
    common.save(root/'result.json',result)


def main():
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if len(sys.argv)>1:
        mode,root=sys.argv[1],Path(sys.argv[2])
        isolate(root)
        if mode=='crash':
            crash_mid_save(root/'checkpoints'/ARM/'ep3_ema.pt')
        elif mode=='native':
            verify_native(root)
        else:
            assert mode=='test'
            test(root)
        return
    with tempfile.TemporaryDirectory(prefix='merge_cpu_',dir=SCOPE) as tmp:
        work=Path(tmp)
        assert launch(work,'test')==0
        result=common.read(work/'result.json')
    assert not work.exists()
    result['deleted_temporary_tree']=True
    result['command']='source env.sh && nice -n 10 "$TRAIN" review/test_merge_cpu09.py'
    evidence=ROOT/'review/merge_cpu09.json'
    if evidence.exists():
        evidence=evidence.with_name('merge_cpu09_'+str(time.time_ns())+'.json')
    common.save(evidence,result)
    print(evidence, result['status'],result['changed'], result['independent_fp64_abs_max'])

if __name__=='__main__':
    main()
