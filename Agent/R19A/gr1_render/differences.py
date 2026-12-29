"""CPU-only numeric residuals for the original incident, no simulation or scoring."""
from pathlib import Path
from collections import Counter, defaultdict
import os
import hashlib
import json
import cv2
import numpy as np

R=Path(os.environ['D']).parent
orig=R/'checks/scene_audit'
diag=json.loads((orig/'003-001.json').read_bytes())['data']['diagnostic']
here=Path(__file__).resolve().parent
dest=here/'diagnosis'
dest.mkdir(exist_ok=True)

def sha(buffer):
    return hashlib.sha256(buffer).hexdigest()

def check(value,message):
    if not value:
        raise ValueError(message)

def publish(name,data):
    out=dest/name
    if out.exists():
        check(data==out.read_bytes(),'different output '+name)
    else:
        tmp=dest/(name+'.'+str(os.getpid())+'.tmp')
        tmp.write_bytes(data)
        os.link(tmp,out)
        tmp.unlink()
    return dict(path=str(out),sha256=sha(data))

def matrix(name,a):
    ok,buf=cv2.imencode('.png',a)
    check(ok,'PNG encoding failed')
    result=publish(name,buf.tobytes())
    result.update(shape=list(a.shape),dtype=str(a.dtype),array_sha256=sha(a.tobytes()))
    return result

check(cv2.__version__=='4.10.0','wrong OpenCV runtime')
frames=defaultdict(list)
cases=[]
for path in sorted(orig.glob('003-001-*.npy')):
    rgb=np.load(path,allow_pickle=False)
    raw_hash=sha(rgb.tobytes())
    check(path.stem=='003-001-'+raw_hash and rgb.shape==(800,1280,3) and rgb.dtype==np.uint8,'raw evidence')
    crop=rgb[310:770,110:1130]
    resized=cv2.resize(crop,(720,480),cv2.INTER_AREA)
    padded=np.pad(resized,((120,120),(0,0),(0,0)))
    image=cv2.resize(padded,(256,256),cv2.INTER_AREA)
    image_hash=sha(image.tobytes())
    check(image_hash in diag['policy_rgb_hist'],'unknown policy input')
    frames[image_hash].append(image)
    cases.append(dict(file=str(path),file_sha256=sha(path.read_bytes()),raw=raw_hash,crop=sha(crop.tobytes()),
        resized=sha(resized.tobytes()),padded=sha(padded.tobytes()),policy=image_hash))
check(len(cases)>0 and all(key in frames for key in (diag['expected'],diag['observed'])),'missing matched policy hashes')
for imgs in frames.values():
    check(all(np.array_equal(frame,imgs[0]) for frame in imgs),'policy hash conflict')
left,right=(frames[diag[k]][0] for k in ('expected','observed'))
delta=right.astype(np.int16)-left.astype(np.int16)
absmax=np.abs(delta).max(axis=-1).astype(np.uint8)
coords=np.argwhere(absmax)
observed=[dict(y=int(y),x=int(x),F=left[y,x].tolist(),E=right[y,x].tolist()) for y,x in coords]
reference=json.loads((R/'logs/scene_audit/policy_pixels.json').read_bytes())
check(reference['differences']==observed,'diagnostic disagreement')
files={'policy_absolute_difference':matrix('003-001_policy_absmax.png',absmax),
       'policy_coordinates':matrix('003-001_policy_locations.png',(absmax>0).astype(np.uint8)*255)}
# Every saved diagnostic raw frame contributes. Neither historical formal raw image is reconstructed.
arrays=np.stack([np.load(item['file'],allow_pickle=False) for item in cases])
spread=np.ptp(arrays,axis=0).max(axis=-1).astype(np.uint8)
files['diagnostic_raw_range']=matrix('003-001_diagnostic_range.png',spread)
files['diagnostic_raw_locations']=matrix('003-001_diagnostic_locations.png',(spread>0).astype(np.uint8)*255)
summary=dict(scene='003-001',initial_id=diag['initial_id'],scored=False,opencv=cv2.__version__,
    expected_policy_hash=diag['expected'],observed_policy_hash=diag['observed'],
    policy_differences=observed,number_of_saved_raw_samples=len(cases),unique_saved_policy_images=len(frames),
    saved_raw_varying_pixels=int((spread>0).sum()),saved_raw_max_delta=int(spread.max()),
    saved_raw_note='Max per-channel range across all available independent diagnostic arrays only. The formal raw pair was not saved.',
    maps=files,sources=cases)
publish('differences.json',(json.dumps(summary,sort_keys=True,indent=2)+'\n').encode())
print('raw arrays',len(cases),'diagnostic range pixels',summary['saved_raw_varying_pixels'],'policy differences',observed)
