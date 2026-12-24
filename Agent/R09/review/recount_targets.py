"""Check auxiliary target map independently, using per-episode FP64 for diagnostics only."""
from common import *
import numpy as np
from collections import defaultdict

mapping=dict(np.load(OUT/'cache/mapping.npz',allow_pickle=False))
a=dict(np.load(DATA/'windows.npz',allow_pickle=False))
z=np.load(OUT/'cache/pooled.npy',mmap_mode='r')
scale=mapping['scale']
count=defaultdict(lambda:defaultdict(int))
ss=np.zeros(16,dtype=np.float64)
ss_target=np.zeros(16,dtype=np.float64)
n=0
cursor=0
for i,(ep,L) in enumerate(zip(read(DATA/'episodes.json'),a['episode_lengths'])):
    row=count[ep['suite']]
    L=int(L)
    m=L-8
    lo=cursor
    hi=cursor+L
    assert np.array_equal(mapping['target'][lo:hi],np.r_[np.arange(lo+8,hi),[-1]*8])
    assert np.all(mapping['episode_index'][lo:hi]==ep['episode_index'])
    assert np.all(mapping['global_episode'][lo:hi]==i)
    assert np.all(mapping['frame'][lo:hi]==np.arange(L))
    d=z[lo+8:hi].astype(np.float64)-z[lo:hi-8]
    ss+=np.sum(d*d,(0,1,3,4))
    ss_target+=np.sum((d/scale[None,None,:,None,None])**2,(0,1,3,4))
    cursor=hi
    n+=m
    row['episodes']+=1
    row['windows']+=L
    row['valid']+=m
    row['missing_t8_no_padding']+=1
    row['padding']+=7
assert n==264017 and cursor==SIZE
fp64=np.sqrt(ss/(n*32))
assert np.allclose(scale,fp64,atol=1e-7,rtol=1e-6)
report=dict(status='PASS',suites=count,windows=cursor,valid=n,missing_t8_no_padding=1712,padding=11984,
  zero_delta_normalized_mse=float(ss_target.sum()/(n*512)),rms_fp64_check=fp64.tolist(),
  max_abs_scale_error=float(np.max(np.abs(scale-fp64))),mapping_sha256=digest(OUT/'cache/mapping.npz'),
  pooled_sha256=digest(OUT/'cache/pooled.npy'))
save(OUT/'review/target_recount.json',report)
print('Independent recount PASS',report['max_abs_scale_error'])
