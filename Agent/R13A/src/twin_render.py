"""Bind SAPIEN render and planning to the selected UUID, retain native RT settings."""
import os,json,hashlib,subprocess
from pathlib import Path

def bind():
    import sapien
    import sapien.core as core
    gpu=int(os.environ['R13_GPU'])
    gpu_id=os.environ['CUDA_VISIBLE_DEVICES']
    m=next(row for row in json.loads((Path(os.environ['OUT'])/'checks/devices.json').read_text()) if row['id']==gpu)
    if m['uuid']!=gpu_id or m['vk']!=int(os.environ['R13_VK']): raise RuntimeError('stale UUID or Vulkan map')
    d=sapien.Device('cuda:0')
    print('SAPIEN binding',d.name,d.pci_string,d.cuda_id,d.can_render(),gpu_id,flush=True)
    if d.cuda_id!=0 or not d.can_render() or d.pci_string.lower()[-7:]!=m['pci'][-7:]:
        raise RuntimeError(f'SAPIEN mismatch {d} vs {m}')
    class BoundRenderer(core.SapienRenderer):
        def __init__(self):
            sapien.pysapien.render.SapienRenderer.__init__(self,d)
    def bound_scene(self,config):
        sapien.physx.set_scene_config(config)
        scene=sapien.Scene([sapien.physx.PhysxCpuSystem(),sapien.render.RenderSystem(d)])
        actual=scene.render_system.device
        if actual.pci_string!=d.pci_string:
            raise RuntimeError('renderer PCI mismatch')
        return scene
    core.SapienRenderer=BoundRenderer
    core.Engine.create_scene=bound_scene
    return m

def probe():
    import sapien.core as s
    bind()
    s.render.set_global_config(max_num_materials=50000,max_num_textures=50000)
    e=s.Engine()
    e.set_renderer(s.SapienRenderer())
    s.render.set_camera_shader_dir('rt')
    s.render.set_ray_tracing_samples_per_pixel(32)
    s.render.set_ray_tracing_path_depth(8)
    s.render.set_ray_tracing_denoiser('oidn')
    scene=e.create_scene(s.SceneConfig())
    scene.add_ground(0)
    scene.set_ambient_light([.5]*3)
    c=scene.add_camera("rt_probe",320,240,.8,.01,10)
    c.set_pose(s.Pose([0,0,1],[.7071068,0,.7071068,0]))
    scene.step()
    scene.update_render()
    c.take_picture()
    frame=c.get_picture('Color')
    print('device',scene.render_system.device,'shape',frame.shape,'range',frame.min(),frame.max(),'SHA256',hashlib.sha256(frame.tobytes()).hexdigest())
    subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv','--id='+os.environ['R13_GPU']])
if __name__=='__main__':
    probe()
