"""Raw, unnormalized CPU reader for the pinned LoopedWAM GR1 demonstrations."""
from pathlib import Path
import json
import os
import runpy
import time

import av
import numpy as np
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parents[1]
W = BASE.parents[2] / 'third_git' / 'LoopedWAM'
OFFICIAL = runpy.run_path(str(W / 'src/loopedwam/data/robocasa_gr1.py'))
REV = OFFICIAL['DATASET_REVISION']
ROOT = BASE / 'data' / REV
VECTORS = BASE / 'data' / (REV + '.vectors.npy')
FOLDERS = OFFICIAL['GR1_FOLDERS']
SELECT = list(OFFICIAL['GR1_SELECT'])
CAMERA = 'observation.images.ego_view'
assert REV == 'ea7ac0b68f87da62f1e726771bba0fe74300802f' and len(SELECT)==29


def raw_vectors(path, local_episode, length, text_index):
    names = ['observation.state','action','annotation.human.coarse_action','task_index',
             'episode_index','timestamp','next.done','index']
    d = pq.read_table(path, columns=names, use_threads=False)
    cols = {name: d[name].to_numpy(zero_copy_only=False) for name in names}
    if (d.num_rows != length or not np.all(cols['episode_index']==local_episode)
            or not np.all(cols['task_index']==text_index)
            or not np.array_equal(cols['annotation.human.coarse_action'],cols['task_index'])
            or not np.allclose(cols['timestamp'],np.arange(length)/20,atol=2e-3,rtol=0)):
        raise ValueError(f'episode, prompt or clock mismatch in {path}')
    series=[]
    for name in names[:2]:
        x=np.stack(cols[name]).astype(np.float64,copy=False)
        if x.shape != (length,44) or not np.isfinite(x).all():
            raise ValueError(f'invalid {name} in {path}')
        series.append(x[:, SELECT])
    return np.stack(series, axis=1), cols


def rgb_at(path, frame_ids):
    """Seek to preceding keyframe and decode in presentation order. No resizing or padding."""
    wanted = set(map(int,frame_ids))
    first, last = min(wanted), max(wanted)
    images = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.codec_context.thread_count = 2
        if first:
            container.seek(int(first / (20 * stream.time_base)), stream=stream,
                           backward=True, any_frame=False)
        for frame in container.decode(stream):
            pos = frame.pts * frame.time_base * 20
            if pos.denominator != 1:
                raise ValueError(f'non-integral frame at {pos} in {path}')
            i = int(pos)
            if i in wanted:
                img = frame.to_ndarray(format='rgb24')
                if img.shape != (256,256,3) or img.dtype != np.uint8:
                    raise ValueError(f'bad image in {path}')
                images[i] = np.ascontiguousarray(img)
            if i >= last:
                break
    if images.keys() != wanted:
        raise ValueError(f'cannot decode {wanted - images.keys()} from {path}')
    return images


class Dataset:
    def __init__(self):
        index = json.loads((BASE/'plans/index.json').read_bytes())
        if index['revision'] != REV:
            raise ValueError('invalid index revision')
        self.revision = REV
        self.lengths = np.asarray(index['lengths'],dtype=np.int64)
        self.strata = index['strata']
        self.prompts = index['prompts']
        self.offsets = np.concatenate(([0], np.cumsum(self.lengths)))
        self.text = np.asarray(json.loads((BASE/'plans/episode_text.json').read_bytes()),dtype=np.int32)
        self.info = [json.loads((ROOT/f/'meta/info.json').read_bytes()) for f in FOLDERS]
        self._mmap = None
        if self.text.shape != (len(self.lengths),2) or len(self.strata) != len(self.lengths):
            raise ValueError('inconsistent episode lists')

    def __getstate__(self):
        return dict(self.__dict__,_mmap=None)

    def paths(self, ep_idx):
        task, i = divmod(int(ep_idx), 1000)
        if not 0 <= task < len(FOLDERS):
            raise IndexError(ep_idx)
        directory = ROOT / FOLDERS[task]
        info = self.info[task]
        fmt = dict(episode_chunk=i//int(info['chunks_size']), episode_index=i, video_key=CAMERA)
        return tuple(directory / info[k].format(**fmt) for k in ('data_path','video_path'))

    def read(self, ep_idx:int, t:int):
        ep_idx, t = int(ep_idx), int(t)
        if not 0 <= ep_idx < len(self.lengths) or not 0 <= t < self.lengths[ep_idx]:
            raise IndexError((ep_idx,t))
        length = int(self.lengths[ep_idx])
        parquet, video = self.paths(ep_idx)
        # Atomic downloader renames only verified files. Missing data must never substitute
        # an episode or frame. Bound waits so infrastructure failures surface to the caller.
        stop = time.monotonic() + float(os.getenv('GR1_WAIT_S','120'))
        while not (parquet.is_file() and video.is_file()):
            if time.monotonic() >= stop:
                raise FileNotFoundError(f'pending download for GR1 ep={ep_idx}: {parquet}, {video}')
            time.sleep(1)
        if self._mmap is None and VECTORS.is_file():
            self._mmap = np.load(VECTORS,mmap_mode='r',allow_pickle=False)
            if self._mmap.shape != (self.offsets[-1],2,29) or self._mmap.dtype != np.float32:
                raise ValueError('invalid vector cache')
        if self._mmap is None:
            vec = raw_vectors(parquet,ep_idx%1000,length,self.text[ep_idx,1])[0].astype(np.float32)
        else:
            vec = self._mmap[self.offsets[ep_idx]:self.offsets[ep_idx+1]]
        ids = [t,t+12] if t+12 < length else [t]
        frames = rgb_at(video,ids)
        action = np.ascontiguousarray(vec[np.minimum(t+np.arange(32),length-1),1])
        return dict(image=frames[t],future=frames.get(t+12),state=vec[t,0].copy(),
                    action=action,prompt_id=int(self.text[ep_idx,0]))
