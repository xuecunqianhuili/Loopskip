"""Run from a shell sourced with shared/env.sh and the desired benchmark after export."""
from common13 import *
from loopedwam.models.elastic import load_elastic
from loopedwam.data.normalizer import load_normalizers, MODES
p=D/'weights/F10850_merged.pt'
s=D/'weights/dataset_stats.json'
rec=read(C/'merge.json')
require(rec['step']==END and rec['status']=='PASS' and sha(p)==rec['sha256'] and sha(s)==rec['stats_sha256'],'deployment signature')
net,metadata=load_elastic(p,WAN/'Wan2.1_VAE.pth',device='cpu')
transforms=load_normalizers(s,MODES[BENCH])
print(BENCH,net.parent.action_dim,metadata['format_version'])
