"""Historical CPU evidence only. No Dev200 scene or gate access."""
from simulator import p


def engineering_input(name='000-000'):
    """Engineering only. Recover R13B's exact first input with no policy calls."""
    import numpy as np
    p.check(name in ('000-000','003-000'), 'initial engineering inputs only')
    cell = int(name.split('-')[0])
    _, rows = p.layout()
    row = rows[cell*100]
    source = p.A/'checks/twin_initial'/row['task']/row['condition']
    paths = list(source.glob('*/input.json'))
    p.check(len(paths) == 1 and p.sha(paths[0]) == paths[0].parent.name, 'unverified R13A capture')
    old = p.raw(paths[0])
    scene = p.signed(p.SOURCE/'selftest'/(name+'.json'))
    p.validate_scene(row,scene)
    p.check(old['task'] == row['task'] and old['condition'] == row['condition'] and
            all(scene[k] == v for k,v in old['info'].items()), 'wrong engineering reset')
    with np.load(paths[0].with_suffix('.npz'),allow_pickle=False) as x:
        obs = dict(observation={k:dict(rgb=x[k]) for k in scene['fields']['observation']},
                   joint_action=dict(vector=x['state']))
    def describe(v):
        if isinstance(v,dict):
            return {k:describe(value) for k,value in v.items()}
        return [v.dtype.str, list(v.shape), p.sha256(v.tobytes()).hexdigest()]
    p.check(describe(obs) == scene['fields'], 'recovery camera or state bytes mismatch')
    return obs, scene['instruction'], scene


