"""Complement the native actor/qpos fingerprint with articulated root world poses."""
import math
def roots(env):
    poses=[]
    for art in env.scene.get_all_articulations():
        q=art.get_root_pose()
        v=[float(x) for x in (*q.p,*q.q)]
        if len(v)!=7 or not all(map(math.isfinite,v)):raise ValueError('invalid articulation root')
        poses.append(v)
    if not poses:raise ValueError('missing articulation roots')
    return sorted(poses)
def path(p,k):return p.OUT/'root_poses'/(k+'.json')
def address(p,k,scene):
    return dict(key=k,seed=scene['scene_seed'],native=scene['initial_id'],observation=scene['initial_obs'])
def read(p,k,scene):
    data=p.signed(path(p,k))
    poses=data['roots']
    p.check(data==dict(**address(p,k,scene),roots=poses) and poses and poses==sorted(poses)
            and all(len(v)==7 and all(math.isfinite(x) for x in v) for v in poses),'root evidence mismatch '+k)
    return poses
def canonical(poses):
    # Quaternion signs alone do not change a physical orientation.
    values=[]
    for v in poses:
        q=v[3:]
        if max(q,key=abs)<0:q=[-x for x in q]
        values.append(v[:3]+q)
    return sorted(values)
def distinct(p,a,b,prev,scene):
    p.check(prev['scene_seed']!=scene['scene_seed'],'repeated seed')
    if prev['initial_id']==scene['initial_id']:
        p.check(canonical(read(p,a,prev))!=canonical(read(p,b,scene)) and prev['initial_obs']!=scene['initial_obs'],
                'duplicate physical scene '+b)
