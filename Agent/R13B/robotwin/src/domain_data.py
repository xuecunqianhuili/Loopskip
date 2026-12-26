"""RoboTwin native 50 Hz windows, no padding of future RGB labels.

read_many([(episode,t), ...]) preserves caller order, including duplicate requests.
Open one PyAV container per requested episode and camera, seek by stream PTS and
decode each requested time once per batch. All outputs are unnormalized.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import json,operator
import av
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parents[1]
ROOT=Path('/home/shared/RoboSIM/RoboTwin/robotwin2.0')
CAMS=('observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist')
H=32
EXEC=24

def video_path(e,k):
    return ROOT/f'videos/chunk-{e//1000:03d}'/k/f'episode_{e:06d}.mp4'

def rgb(path,indices,n):
    """Decode exact sample numbers, refusing missing, shifted and interpolated frames."""
    out={}
    with av.open(str(path),mode='r') as container:
        stream=container.streams.video[0]
        stream.codec_context.thread_count=1
        if stream.frames!=n or stream.average_rate!=50 or stream.time_base*12800!=1 or stream.start_time!=0:
            raise ValueError(f'unexpected video timeline {path}')
        it=None
        last=-5
        for t in sorted(set(indices)):
            if not 0<=t<n:raise IndexError(t)
            if it is None or t-last>2:
                container.seek(t*256,backward=True,any_frame=False,stream=stream)
                it=container.decode(stream)
            for frame in it:
                if frame.pts is None or frame.pts>t*256:raise ValueError(f'missing frame {path}:{t}')
                if frame.pts==t*256:
                    if frame.width!=640 or frame.height!=480:raise ValueError(f'resolution {path}')
                    out[t]=frame.to_ndarray(format='rgb24')
                    last=t
                    break
            else:
                raise ValueError(f'short stream {path}:{t}')
    return out

def pack(views):
    # experiments/robotwin/loopedwam_policy/deploy_policy.py: packed_image, before BF16.
    def resize(x,size):
        return np.asarray(Image.fromarray(x,mode='RGB').resize(size,resample=Image.Resampling.BILINEAR),np.uint8)
    top=resize(views[0],(320,256))
    bottom=np.concatenate([resize(v,(160,128)) for v in views[1:]],axis=1)
    return np.concatenate((top,bottom),axis=0)

class Dataset:
    def __init__(self):
        j=json.loads((OUT/'plans/index.json').read_text())
        self.lengths=np.asarray(j['lengths'],np.int64)
        self.starts=np.cumsum(self.lengths)-self.lengths
        self.strata=j['strata']
        self.prompts=j['prompts']
        self.revision=j['revision']
        self.actions=np.load(OUT/'data/action.npy',mmap_mode='r')
        self.states=np.load(OUT/'data/state.npy',mmap_mode='r')
        self.prompt_id=np.load(OUT/'plans/prompt_id.npy',mmap_mode='r')
        if self.actions.shape!=self.states.shape or self.actions.shape!=(int(self.lengths.sum()),14) or self.prompt_id.shape!=(len(self.actions),):
            raise ValueError('RoboTwin data/index mismatch')

    def __len__(self):
        return len(self.actions)

    def read_many(self,items):
        items=[(operator.index(e),operator.index(t)) for e,t in items]
        times=defaultdict(set)
        for e,t in items:
            if not 0<=e<len(self.lengths) or not 0<=t<int(self.lengths[e]):raise IndexError((e,t))
            times[e].add(t)
            if t+EXEC<self.lengths[e]:times[e].add(t+EXEC)
        images={}
        for e,want in times.items():
            views=[rgb(video_path(e,k),want,int(self.lengths[e])) for k in CAMS]
            for t in want:images[e,t]=pack([v[t] for v in views])
            del views
        out=[]
        for e,t in items:
            offset=int(self.starts[e]);end=offset+int(self.lengths[e]);anchor=offset+t
            actions=self.actions[np.minimum(np.arange(H)+anchor,end-1)]
            out.append(dict(image=images[e,t],future=images.get((e,t+EXEC)),state=self.states[anchor].copy(),
                            action=actions,prompt_id=int(self.prompt_id[anchor])))
        return out

    def read(self,ep_idx:int,t:int):
        return self.read_many([(ep_idx,t)])[0]
