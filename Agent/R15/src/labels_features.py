"""Single observation-only FP32 feature path shared by labeling and deployment."""
from pathlib import Path
import importlib.util
from labels_index import R,check
import torch
f=R.parent/'R14A_F5/src/paths14.py'
check(f,'7075276e3fce1eeaf140bcf6aa589e9686380d66b13d19f3a1935d9cad7b35d7')
spec=importlib.util.spec_from_file_location('static_f5',f)
static_f5=importlib.util.module_from_spec(spec)
spec.loader.exec_module(static_f5)

def prefill(p,args,events=None):
    # Taps are after residual + FFN at original video slots 20 and 26.
    return static_f5.Resident.prefill(p,args,events=events,features=True)

def pool(frame):
    # Both cameras are present, all 392 real visual tokens are valid.
    b=len(frame.z)
    for k in ('video_loop_3','video_loop_4'):
        assert frame.features[k].shape==(b,392,1536)
    assert frame.features['text'].shape==(b,128,4096)
    assert frame.features['text_mask'].shape==(b,128)
    assert frame.features['text_mask'].dtype==torch.bool
    with torch.autocast('cuda',enabled=False):
        x=static_f5.pool(frame)
    assert x.dtype==torch.float32 and x.shape==(b,7176)
    return x
