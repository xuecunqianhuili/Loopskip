"""Engineering scope only. Compare the two CPU paths on the recovered native input."""
from pathlib import Path
import sys, os, time, traceback
import numpy as np
import torch
import simulator
import paths19 as q
import policy13
from loopedwam.data.text import DEFAULT_PROMPT

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
q.check(os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_initialized(), 'CPU isolated')
ROUTES_SRC = q.sha(q.__file__)

def read_input(d):
    if d == 'robotwin':
        from read_twin import engineering_input
        obs, text, scene = engineering_input()
        return 'twin', obs, text, scene, str(simulator.p.SOURCE/'selftest/000-000.json')
    if d == 'robocasa_gr1':
        from read_gr1 import load
        return load()
    raise ValueError(d)


@torch.inference_mode()
def run(d):
    bench, obs, text, scene, origin = read_input(d)
    weight = q.model(d)
    print(q.now(), 'input', d, origin, text, flush=True)
    policy = policy13.StaticPolicy(bench, weight['checkpoint'], weight['stats'], device='cpu')
    base = policy.base
    net = base.model
    q.verify_net(net,d)
    print(q.now(), 'official E initialized', flush=True)
    image, state = policy13.prepare(bench, obs, text, policy.device)
    proprio = base.normalizer['state'].forward(torch.as_tensor(state,dtype=torch.float32))
    context, mask = base.text(DEFAULT_PROMPT.format(task=text))
    print(q.now(), 'UMT5 encoded', flush=True)
    noise = torch.randn((1,32,net.parent.action_dim),generator=torch.Generator(device='cpu').manual_seed(42),
                        dtype=torch.float32)
    if bench == 'twin':
        q.check(q.describe(noise)['sha256']==simulator.p.NOISE,'R13 noise changed')
    latents = net.parent.encode_image(image.unsqueeze(0).float())
    sample = dict(first_frame_latents=latents,proprio=proprio.reshape(1,1,-1).float(),
                  context=context.unsqueeze(0).float(),context_mask=mask.unsqueeze(0).bool())
    print(q.now(), 'native VAE encoded', flush=True)
    report = dict(domain=d, status='RUNNING', scored=False, accepted_as_gpu_gate=False, device='cpu',
                  precision='BF16 image and UMT5, FP32 CPU inference without CUDA autocast',
                  B=1, H=32, E=policy13.SPECS[bench][2], seed=42, N=2, d=0.5, pid=os.getpid(),
                  threads=torch.get_num_threads(), torch=str(torch.__version__), source_sha256=ROUTES_SRC,
                  input_source=origin, scene=scene, instruction=text, model=weight, action_noise=q.describe(noise),
                  inputs={k:q.describe(v) for k,v in dict(**sample,image=image,state=state).items()}, paths={})
    for c in q.CASES:
        row=q.spec(c)
        report['paths'][c]=row
        traces={}
        for mode in ('explicit','traversal'):
            start = time.monotonic()
            audit=q.Audit(net,c)
            z=audit.run(lambda:q.solve(net,c,sample,noise,mode))
            trace=audit.freeze()
            physical=base.normalizer['action'].backward(z.float())[0].numpy()
            commands=policy13.package(bench,physical)
            trace.update(physical=q.describe(physical),commands=q.command(commands))
            traces[mode]=trace
            print(q.now(), c, mode, 'seconds',round(time.monotonic()-start,2), q.sig(trace), flush=True)
        row.update(evidence=traces['explicit'],checksums={k:q.sig(v) for k,v in traces.items()},
                   byte_equal=traces['explicit']==traces['traversal'],
                   reference='independent explicit slot list' if c=='BS2-42' else 'native '+str(q.SCHEDULE[c]))
        if not row['byte_equal']:
            row.update(mismatch=traces['traversal'])
        q.write(ROOT/(d+'.progress.json'),report)
        q.check(row['byte_equal'],f'CPU mismatch {c}')
    q.check(not torch.cuda.is_initialized(), 'CPU only')
    q.check(ROUTES_SRC == q.sha(q.__file__),'paths19.py changed while testing')
    report.update(status='CPU_ONLY',passed=True,finished=q.now())
    q.write(ROOT/(d+'.json'),report)
    q.write(ROOT/(d+'.progress.json'),report)

if __name__=='__main__':
    name=sys.argv[1]
    try:
        run(name)
    except Exception:
        q.write(ROOT/(name+'.error-'+str(os.getpid())+'.json'),
                dict(status='ERROR',domain=name,scored=False,traceback=traceback.format_exc(),time=q.now()))
        raise
