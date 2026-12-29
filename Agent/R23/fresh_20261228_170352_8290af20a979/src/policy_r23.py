"""B1 adapter for the unmodified LoopedWAM-E RoboTwin policy.

Policy.predict executes one path. Only evaluate_routes, for offline labeling
and executor checks, permits more than one rollout on a prefill.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import torch
from loopedwam import policy as upstream
from loopedwam.models import elastic
from policy_routes import plan, ROUTES

WORK = Path(os.environ['WORK']).resolve()
ROOT = WORK / 'deps/LoopedWAM'
if not Path(upstream.__file__).resolve().is_relative_to(ROOT):
    raise ImportError(f'unexpected upstream path: {upstream.__file__}')
sys.path.insert(0, str(ROOT / 'experiments/robotwin'))
from loopedwam_policy import deploy_policy
sys.path.pop(0)
if not Path(deploy_policy.__file__).resolve().is_relative_to(ROOT):
    raise ImportError(f'unexpected deployment: {deploy_policy.__file__}')

LOCK = threading.RLock()
CAMERAS = ('head', 'left', 'right')


def _hash(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _noise():
    return torch.randn((1,32,14), generator=torch.Generator(device='cpu').manual_seed(42), dtype=torch.float32)


def _inputs(obs, instruction):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('expected an actual instruction')
    if obs.get('instruction', instruction) != instruction:
        raise ValueError('instruction mismatch')
    if 'observation' not in obs:
        obs = {'observation': {k+'_camera': {'rgb': obs[k]} for k in CAMERAS},
               'joint_action': {'vector': obs['state']}}
    raw = {k: np.asarray(obs['observation'][k+'_camera']['rgb']) for k in CAMERAS}
    if any(a.ndim != 3 or a.shape[-1] != 3 or a.dtype != np.uint8 for a in raw.values()):
        raise ValueError('expected native uint8 RGB')
    image = deploy_policy.packed_image(obs)
    state = np.asarray(obs['joint_action']['vector'], dtype=np.float32)
    if image.shape != (3,384,320) or image.dtype != torch.bfloat16:
        raise ValueError('bad packed image')
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError('bad qpos')
    return image, state, raw


def _features(sample, values):
    # GPU reduction over current visual tokens, valid text rows and current qpos.
    v = values[-1][0].float().mean(dim=0)
    t = sample['context'][0].float()[sample['context_mask'][0]].mean(dim=0)
    q = sample['proprio'][0,0].float()
    return torch.cat((v, t, q)).detach().cpu()


@dataclass
class Prepared:
    feature: torch.Tensor
    noise: torch.Tensor
    condition: tuple
    cache: tuple


class _Execution:
    def __init__(self, model, name='F60'):
        self.model, self.name = model, name
        self.slots, self.physical, self.d = [], [], []

    @contextmanager
    def observe(self):
        # For F60 call upstream action_core directly. For all other depths call
        # the exact same _block with the chosen original KV slot and block index.
        original_core, original_block = elastic.action_core, elastic._block
        indices = self.model.student.virtual_schedule()
        def block(mot, index, slot, *args, **kwargs):
            if mot is not self.model.student or indices[slot][1] != index:
                raise RuntimeError('mismatched student or virtual slot')
            out = original_block(mot, index, slot, *args, **kwargs)
            self.slots[-1].append(slot)
            self.physical[-1].append(index)
            return out

        def core(mot, tokens, freqs, tmod, context_mask, keys, values, mask, *, loops, text_kv, checkpoint_blocks=False):
            if loops != 4 or len(keys) != 30 or len(values) != 30:
                raise RuntimeError('unexpected cache or loop count')
            self.slots.append([])
            self.physical.append([])
            if self.name == 'F60':
                return original_core(mot, tokens, freqs, tmod, context_mask, keys, values, mask,
                                     loops=loops, text_kv=text_kv, checkpoint_blocks=checkpoint_blocks)
            x = tokens
            for slot in plan(self.name)[len(self.slots) - 1]:
                x = block(mot, indices[slot][1], slot, x, freqs, tmod, context_mask, keys, values, mask, text_kv)
            return x

        def step_condition(_module, args):
            self.d.append(args[0].detach())
        hook = self.model.step_condition.register_forward_pre_hook(step_condition)
        try:
            with patch.object(elastic, '_block', block), patch.object(elastic, 'action_core', core):
                yield
        finally:
            hook.remove()
        if tuple(map(tuple, self.slots)) != plan(self.name):
            raise RuntimeError(f'{self.name}: slot mismatch {self.slots}')
        self.d = [v.item() for v in self.d]
        if self.d != [0.5, 0.5]:
            raise RuntimeError(f'expected two step conditions d=0.5, got {self.d}')

    def report(self):
        return dict(route=self.name, slots=self.slots, physical=self.physical, calls=sum(map(len,self.slots)),
                    steps=len(self.slots), d=self.d)


class Policy:
    def __init__(self, checkpoint=None, wan=None, device='cuda:0', action_loops=4, steps=2,
                 t5_device='stream', router=None):
        if (int(action_loops), int(steps)) != (4,2):
            raise ValueError('this run requires --action-loops 4 --steps 2')
        checkpoint = Path(checkpoint or WORK / 'weights/robotwin50/LoopedWAM-E/policy.pt')
        wan = Path(wan or WORK / 'weights/Wan2.1-T2V-1.3B')
        self.device = torch.device(device)
        self.router = router
        torch.set_num_threads(2)
        with LOCK, torch.cuda.device(self.device):
            cfg = dict(ckpt_setting=checkpoint, dataset_stats=checkpoint.with_name('dataset_stats.json'),
                       wan=wan, vae=wan/'Wan2.1_VAE.pth', action_loops=action_loops, steps=steps, seed=42, replan_steps=24)
            header = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
            if header['format_version'] != elastic.ELASTIC_FORMATS['robotwin'] or not header['student_action'] or not header['step_condition']:
                raise RuntimeError('expected RoboTwin elastic student and step condition')
            del header
            # Exactly the native policy construction. The deployment FIFO stays
            # empty here. Its 24-action role belongs to the environment client.
            self.native = deploy_policy.get_model(cfg)
            self.base = self.native.policy
            self.model = self.base.model
            if not self.base.elastic or self.base.action_dim != 14 or any(p.requires_grad for p in self.model.parameters()):
                raise RuntimeError('expected frozen LoopedWAM-E, action dim 14')
            if (self.base.action_loops, self.base.steps, self.base.seed) != (4, 2, 42):
                raise RuntimeError('unexpected effective arguments')
            if t5_device == 'stream':
                from policy_t5 import stream_t5
                stream_t5(self.base.text, self.device)
            else:
                self.base.text.device = str(t5_device or self.device)
            self.info = dict(run_id=os.environ['RUN_ID'], pid=os.getpid(), gpu_uuid='GPU-'+str(torch.cuda.get_device_properties(self.device).uuid).removeprefix('GPU-'),
                             t5_device=t5_device, seed=42, action_loops=4, steps=2, d=.5, elastic=True, frozen=True,
                             checkpoint=str(checkpoint.resolve()), stats=str(cfg['dataset_stats'].resolve()),
                             vae=str(cfg['vae'].resolve()), wan=str(wan.resolve()), horizon=32, execute=24,
                             t5=str((wan/'models_t5_umt5-xxl-enc-bf16.pth').resolve()),
                             modules={k:str(Path(v.__file__).resolve()) for k,v in tuple(sys.modules.items())
                                      if k.startswith(('loopedwam','policy_')) and getattr(v,'__file__',None)})
            print('R23_POLICY_READY '+json.dumps(self.info), flush=True)

    def normalize_action(self, raw_array):
        return self.base.normalizer['action'].forward(torch.as_tensor(raw_array, dtype=torch.float32, device='cpu'))

    def denormalize_action(self, normalized):
        return self.base.normalizer['action'].backward(torch.as_tensor(normalized, dtype=torch.float32, device='cpu'))

    def predict(self, obs, instruction, record_dir=None):
        with LOCK, torch.cuda.device(self.device):
            return self._predict(obs, instruction, record_dir)

    def _predict(self, obs, instruction, record_dir):
        ts = time.time_ns()
        image, state, raw = _inputs(obs, instruction)
        execution = _Execution(self.model)
        decision = {}
        captured = {}
        orig_rollout, orig_prefill = self.model.rollout, self.model.prefill

        def rollout(sample, schedule, noise):
            if captured or schedule != (4, 4):
                raise RuntimeError('unexpected number of rollouts or schedule')
            captured.update(sample, noise=noise)
            out = orig_rollout(sample, schedule, noise)
            captured['normalized_actions'] = out
            return out

        def prefill(sample):
            if 'prefills' in captured:
                raise RuntimeError('repeated prefill')
            result = orig_prefill(sample)
            captured['prefills'] = 1
            if self.router is not None:
                feature = captured['feature'] = _features(sample, result[3])
                with torch.autocast('cuda', enabled=False):
                    execution.name, detail = self.router(feature)
                if execution.name not in ROUTES and execution.name != 'BS2-42':
                    raise ValueError(f'forbidden route: {execution.name}')
                decision.update(detail)
            return result

        with patch.object(self.model, 'rollout', rollout), patch.object(self.model, 'prefill', prefill), execution.observe():
            actions = self.base(image, state, instruction)
        model_end = time.time_ns()
        prompt = upstream.DEFAULT_PROMPT.format(task=instruction)
        ids, mask = self.base.text.tokenizer([prompt], return_mask=True, add_special_tokens=True)
        mask = mask.bool()
        if captured.pop('prefills') != 1 or not torch.equal(captured['noise'].cpu(), _noise()):
            raise RuntimeError('expected one prefill and CPU seed 42 noise')
        if not torch.equal(captured['context_mask'].cpu(), mask):
            raise RuntimeError('T5 mask mismatch')
        if actions.shape != (32,14) or not np.isfinite(actions).all():
            raise ValueError('invalid qpos action chunk')
        tensors = {k:v.detach().cpu().contiguous() for k,v in captured.items()}
        tensors.update(image=image.cpu(), token_ids=ids, state=torch.from_numpy(state.copy()),
                       actions=torch.from_numpy(actions.copy()))
        digest = {k:_hash(v) for k,v in tensors.items()}
        digest.update({k:_hash(v) for k,v in raw.items()})
        meta = {**execution.report(), 'run_id':os.environ['RUN_ID'], 'pid':os.getpid(), 'gpu_uuid':self.info['gpu_uuid'],
                'sha256':digest, 'instruction':instruction, 'prompt':prompt, 'valid_token_ids':ids[mask].tolist(),
                'mask':mask[0].tolist(), 'proprio':tensors['proprio'].flatten().tolist(), 'prefills':1, 'seed':42,
                'decision':decision, 'action_loops':4, 'start_ns':ts, 'model_end_ns':model_end,
                'wall_ms':(model_end-ts)/1e6, 'peak_bytes':torch.cuda.max_memory_allocated(self.device),
                'peak_reserved_bytes':torch.cuda.max_memory_reserved(self.device)}
        if record_dir is not None:
            dest = Path(record_dir).resolve()
            if not dest.is_relative_to(WORK):
                raise ValueError('record_dir outside WORK')
            dest.mkdir(parents=True, exist_ok=True)
            meta['record_dir'] = str(dest)
            with (dest/'policy.pt').open('xb') as f:
                torch.save(tensors, f)
            with (dest/'policy.json').open('x') as f:
                json.dump(meta, f, ensure_ascii=False)
        return actions, meta

    @torch.inference_mode()
    def prepare(self, obs, instruction):
        """Only for offline labels. Same B1 image, noise, T5 and video prefill."""
        with LOCK, torch.cuda.device(self.device):
            image, state, _ = _inputs(obs, instruction)
            proprio = self.base.normalizer['state'].forward(torch.as_tensor(state))
            ctx, mask = self.base.text(upstream.DEFAULT_PROMPT.format(task=instruction))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                noise = _noise().to(self.device)
                sample = dict(first_frame_latents=self.model.parent.encode_image(image[None].float()),
                              proprio=proprio.reshape(1,1,-1).to(self.device),
                              context=ctx[None].to(self.device, torch.float32),
                              context_mask=mask[None].to(self.device, torch.bool))
                c,m,k,v,a = self.model.prefill(sample)
                condition = self.model.conditioning(self.model.student_action, c, m)
                return Prepared(_features(sample,v), noise, condition, (k,v,a))

    @torch.inference_mode()
    def evaluate_routes(self, prepared, routes, trace=None):
        """Offline label generation on fixed conditions. [R,32,14] normalized."""
        out = []
        with LOCK, torch.cuda.device(self.device), torch.autocast('cuda', dtype=torch.bfloat16):
            times, deltas = self.model.parent.infer_action_scheduler.build_inference_schedule(
                2, self.device, torch.float32, shift_override=1.)
            for name in routes:
                execution = _Execution(self.model,name)
                z = prepared.noise
                with execution.observe():
                    for j in range(2):
                        v = self.model.velocity(z, (times[j]/1000).expand(1), prepared.condition, prepared.cache,
                                                loops=4, d=.5, native_timestep=times[j].expand(1))
                        z = z + v*deltas[j]
                if trace is not None:
                    trace.append(execution.report())
                out.append(z[0].float().cpu())
        result = torch.stack(out)
        if not torch.isfinite(result).all():
            raise ValueError('non-finite offline labels')
        return result
