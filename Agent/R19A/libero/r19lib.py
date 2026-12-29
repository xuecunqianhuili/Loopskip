"""Official LIBERO preprocessing and CPU noise for R19A, shared by B1 and B4."""
from functools import cache
from pathlib import Path
from collections import Counter
import hashlib
import json
import os
import random
import sys
import numpy as np

D = Path(__file__).resolve().parent
A = D.parent
ROOT = D.parents[2]
OLD = ROOT/'Agent/R08B_32x10'
DATA = ROOT/'data/prepared/libero'
MODEL = ROOT/'checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt'
STATS = MODEL.with_name('dataset_stats.json')
VAE = ROOT/'checkpoints/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth'
NOISE_SHA = 'dbba7b13d98e941588338b7af192cdc03df9c52bb7eeeb656ac6fb5c91d850c5'
E_SHA = '1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8'
INPUT_MANIFEST = ROOT/'Agent/R14C/checks/bench/observations.json'
if not __debug__:
    raise RuntimeError('Assertions must be enabled')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def canonical(x):
    return sha(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',',':'), allow_nan=False).encode())


@cache
def configure():
    """Match R08B_32x10 numeric settings before constructing the resident policy."""
    import torch
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and os.environ['PYTHONHASHSEED']=='42'
    assert Path(sys.executable).samefile('/home/jmguo/miniconda3/envs/easywam/bin/python')
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


@cache
def text_source():
    from loopedwam.data.text import TextCache
    return TextCache(DATA/'text'),read(DATA/'prompts.json')[-1]


def prepare(obs_list):
    """One tensor per argument, always 1 or 4 rows. None means a terminated B4 slot."""
    import torch
    from loopedwam.data.text import DEFAULT_PROMPT
    from adapter.eval_libero import format_views
    assert len(obs_list) in (1,4)
    text,pad_prompt=text_source()
    images,states,ctx,mask=[],[],[],[]
    for obs in obs_list:
        if obs is None or obs.get('placeholder'):
            image=torch.zeros((3,224,448))
            state=np.zeros(8,np.float32)
            prompt=pad_prompt
        else:
            frames=obs['images']
            image=format_views((frames['agentview'],frames['wrist']))
            state=obs['states']
            prompt=DEFAULT_PROMPT.format(task=obs['task_description'])
        c,m=text(prompt)
        images.append(image)
        states.append(state)
        ctx.append(c)
        mask.append(m)
    z=torch.randn((1,32,7),device='cpu',dtype=torch.float32,
                  generator=torch.Generator(device='cpu').manual_seed(42)).repeat(len(images),1,1)
    return (torch.stack(images),torch.as_tensor(np.stack(states),dtype=torch.float32),
            torch.stack(ctx).float(),torch.stack(mask),z)


def commands(physical):
    from adapter.eval_libero import to_libero_actions
    if not isinstance(physical,np.ndarray):
        physical=physical.detach().cpu().numpy()
    assert physical.shape in ((1,32,7),(4,32,7)) and np.isfinite(physical).all()
    return np.stack([to_libero_actions(r) for r in physical])


def load_inputs():
    """Only the 120 archived raw observations, with R14C archive and per-input verification."""
    assert digest(INPUT_MANIFEST)=='68674a0e7f3fe615b1f0d7a66c38730013bd31e9ae9af5ff84e4e1e4dafb74ff'
    manifest=read(INPUT_MANIFEST)
    assert len(manifest['b1'])==120 and len(manifest['b4'])==48
    assert Counter(r['episode'] for r in manifest['b1'])=={0:40,17:40,34:40}
    by_wave={}
    for r in manifest['b4']:
        wave=r['wave']
        p=ROOT/'Agent/R14B/checks/first'/f'wave_{wave:03}.npz'
        assert digest(p)==r['inputs']
        with np.load(p,allow_pickle=False) as data:
            by_wave[wave]=list(zip(data['agentview'],data['wrist'],data['states'],map(str,data['tasks']),strict=True))
    obs=[]
    for i,r in enumerate(manifest['b1']):
        assert i==r['round']
        a,b,s,t=by_wave[r['wave']][r['slot']]
        rgb=sha(a.tobytes()+b.tobytes())
        assert a.shape==b.shape==(256,256,3) and a.dtype==b.dtype==np.uint8
        assert t==r['task'] and s.shape==(8,) and np.isfinite(s).all()
        assert rgb==r['first_frame']
        assert canonical([rgb,sha(np.asarray(s,'<f4').tobytes()),t,0,0.0])==r['input_sha256']
        obs.append(dict(images=dict(agentview=a,wrist=b),states=s,task_description=t,
                        physical_step=0,contact_delta=0.0))
    return obs


REUSE={'F60':'A0','U36':'A1'}
ARCHIVE_SHAS={'A0':'ff77df70108cd0f35618cb3d6a264790afabe4b78618b69fee84ed5f5aecd7a8',
              'A1':'34389f965a891b8d20a144774bb68d5fac6a296633680f64332a2e937371a3c8'}


def reuse_inputs(mask=0):
    """Rebuild the exact B4 real observations of R08B's native-equivalence gate."""
    p=OLD/'checks/b1_inputs.npz'
    assert digest(p)==read(OLD/'checks/b1_source.json')['archive']=='bb7d68eaddfc5c571d504762f24ab7af5f3019b9c2b1c546886ce3ee76c3a700'
    with np.load(p,allow_pickle=False) as src:
        frames=[dict(images=dict(agentview=a,wrist=b),states=s,task_description=str(t),
                     physical_step=0,contact_delta=0.0)
                for a,b,s,t in zip(src['a'],src['b'],src['c'],src['e'],strict=True)]
    assert len(frames)==4 and mask in (0,1,2)
    active=[[True]*4,[True,False,True,False],[False,True,False,True]][mask]
    return [x if keep else None for x,keep in zip(frames,active)]


def verify_reuse(case,raw,mask=0):
    """Require exact archived FP32 physical outputs and postprocessed commands."""
    from waves import bit_hash
    source=REUSE[case]
    p=OLD/f'checks/{source}/structure.json'
    assert digest(p)==ARCHIVE_SHAS[source]
    required=read(p)['examples'][mask]
    if not isinstance(raw,np.ndarray):
        raw=raw.detach().cpu().numpy()
    h=bit_hash(raw)
    c=bit_hash(commands(raw))
    assert h==required['output']==required['repeat'][0] and c==required['command'][0],(case,mask,h,c)
    return dict(source=str(p),source_sha256=digest(p),case=case,mask=required['mask'],
                raw_bit_hash=h,command_bit_hash=c,status='PASS')
