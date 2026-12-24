"""CPU-only F3 numeric parity of the call counter, independent of GPU G4."""
from protocolf import *
from inference import Resident
from workerf import CallTrace
import torch
assert not os.environ['CUDA_VISIBLE_DEVICES']
os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
pl=verified()
case='F3_42'
meta=spec(case,pl)
assert spec('C5_42',pl)['model_sha256']==read(C/'merge_C5.json')['sha256']
resident=Resident(case,model_path('F3'),8,8,5,noise_seed=42,device='cpu')
with torch.inference_mode():
    g=torch.Generator(device='cpu').manual_seed(42)
    images=torch.rand((4,3,224,448),generator=g)*2-1
    states=torch.rand((4,8),generator=g)
    prompts=read(DATA/'prompts.json')[:4]
    args=resident.inputs(images,states,prompts)
    ref=resident.plan(args)
    print('native',raw_sha(ref.numpy()),flush=True)
    trace=CallTrace(resident)
    trace.begin()
    observed=resident.plan(args)
    record=trace.finish()
    assert record==EXPECTED_TRACE
    assert torch.equal(ref,observed) and raw_sha(observed.numpy())==raw_sha(ref.numpy())
assert not torch.cuda.is_initialized()
atomic(C/'eval_observer_cpu.json',dict(status='PASS',case=case,model_sha256=meta['model_sha256'],
       kind='independent CPU FP32 synthetic B4, no trials',real_trials=0,trace=record,
       adapter_sha256=read(EVAL_PLAN)['adapter_sha256'],source=digest(Path(__file__)),
       ref=raw_sha(ref.numpy()),observed=raw_sha(observed.numpy())))
print('PASS CPU FP32 F3 observed and original B4 outputs match')
