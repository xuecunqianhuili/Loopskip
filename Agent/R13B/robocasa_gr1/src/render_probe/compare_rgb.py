"""Forensics on saved reproductions only. Never returns a frame to a policy."""
from pathlib import Path
import json,numpy as np,cv2,hashlib
d=Path('checks/scene_audit')
e=json.load(open(d/'003-001.json'))['data']['diagnostic']
matches={}
for p in sorted(d.glob("003-001-*.npy")):
    rgb=np.load(p,allow_pickle=False)
    assert hashlib.sha256(rgb.tobytes()).hexdigest()==p.stem[8:]
    img=cv2.resize(np.pad(cv2.resize(rgb[310:770,110:1130],(720,480),cv2.INTER_AREA),((120,120),(0,0),(0,0))), (256,256),cv2.INTER_AREA)
    h=hashlib.sha256(img.tobytes()).hexdigest()
    matches[h]=img
x,y=matches[e['expected']],matches[e['observed']]
out=dict(expected=e['expected'],observed=e['observed'],scored=False,source='diagnostic frames matching both signed policy input hashes',
         differences=[dict(y=int(i),x=int(j),F=x[i,j].tolist(),E=y[i,j].tolist()) for i,j in zip(*np.where(np.any(x!=y,axis=-1)))])
print(json.dumps(out,indent=2))
