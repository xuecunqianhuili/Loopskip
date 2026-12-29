"""Read-only diagnostics for an already reset R13 GR1 object. Importing this module
does not initialize an environment, renderer, array library or model.
"""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDEX = HERE.parents[2] / 'gr1_render/v1/reset_index.json'
INDEX_SHA = '136dce2d5b9d0bbc95171dd27d673dfc316f984c314bd3044efa7aecb0409ec0'


@lru_cache(maxsize=1)
def index():
    blob = INDEX.read_bytes()
    if hashlib.sha256(blob).hexdigest() != INDEX_SHA:
        raise ValueError('unexpected reset index')
    items = {r['id']: r for r in json.loads(blob)}
    if len(items) != 1200:
        raise ValueError('reset index cardinality')
    return items


def vector(a):
    return list(map(float, a))


def unit(q):
    n = math.hypot(*q)
    if n == 0 or not math.isfinite(n):
        raise ValueError('invalid quaternion')
    return [x / n for x in q]


def degrees(cosine):
    return math.degrees(math.acos(min(1., max(-1., cosine))))


def pose(xyz, wxyz):
    """Body frame +Z in world coordinates, using MuJoCo wxyz order."""
    q = vector(wxyz)
    w, x, y, z = unit(q)
    axis = [2 * (x*z + w*y), 2 * (y*z - w*x), 1 - 2 * (x*x + y*y)]
    return dict(xyz_m=vector(xyz), wxyz=q, z_axis=axis, z_vertical=axis[2], tilt_deg=degrees(axis[2]))


def change(before, after):
    def dot(a, b):
        return sum(m*n for m, n in zip(a, b))
    return dict(delta_xyz_m=[b-a for a,b in zip(before['xyz_m'], after['xyz_m'])],
                delta_axis_deg=degrees(dot(before['z_axis'], after['z_axis'])),
                delta_rotation_deg=2 * degrees(abs(dot(unit(before['wxyz']), unit(after['wxyz'])))))


def snapshot(raw, cell, trial):
    """Call after env.reset(seed=0), before any external control.

    raw = env.envs[0].unwrapped.env. No reset, render, forward, model call, PRNG
    draw, update or disk write. Compare both match flags before using the pose.
    """
    key = f'{cell:03d}-{trial:03d}'
    frozen = index()[key]
    ref = frozen['nonimage']
    state = raw.sim.get_state()
    data = raw.sim.data
    h = hashlib.sha256()
    h.update(state.flatten().tobytes())
    h.update(data.ctrl.tobytes())
    initial_id = h.hexdigest()
    rng = hashlib.sha256(json.dumps(raw.rng.bit_generator.state, sort_keys=True).encode()).hexdigest()
    objects = {}
    for name, bid in sorted(raw.obj_body_id.items()):
        obj = raw.objects[name]
        placement = raw.object_placements.get(obj.name)
        actual = pose(data.body_xpos[bid], data.body_xquat[bid])
        free = {}
        for joint in obj.joints:
            qpos = data.get_joint_qpos(joint)
            if getattr(qpos, 'size', 0) != 7:
                continue
            qvel = vector(data.get_joint_qvel(joint))
            free[str(joint)] = dict(qpos=vector(qpos), qvel=qvel,
                                    speed_m_s=math.hypot(*qvel[:3]), spin_rad_s=math.hypot(*qvel[3:6]))
        sample = pose(*placement[:2]) if placement is not None else None
        objects[str(name)] = dict(body_id=int(bid), root_body=str(obj.root_body),
                                  sampled=sample, actual=actual, free_joints=free,
                                  from_sample=change(sample, actual) if sample else None)
    return dict(id=key, task=frozen['task'], scene_seed=int(raw.seed), scene_seed_match=raw.seed == 0,
                initial_id=initial_id, initial_id_match=initial_id == ref['initial_id'],
                rng_sha256=rng, rng_match=rng == ref['rng_sha256'], sim_time_s=float(state.time),
                control_hz=float(raw.control_freq), model_dt_s=float(raw.model_timestep),
                ncon=int(data.ncon), objects=objects)
