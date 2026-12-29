"""Identify the Vulkan device from the renderer itself, cross-check via PCI."""
import json
import os
import subprocess

import numpy as np


def _pci(text):
    parts = text.lower().replace("pci:", "").split(":")
    return (int(parts[-2], 16), int(parts[-1].split(".")[0], 16))


def check_device(scene):
    import sapien
    render = scene.render_system.device
    cuda = sapien.Device('cuda:0')
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=pci.bus_id,index,uuid", "--format=csv,noheader"], text=True
    )
    devices = { _pci(pci): (idx, uuid) for pci, idx, uuid in
                (line.strip().split(', ') for line in output.splitlines()) }
    idx, uuid = devices[_pci(render.pci_string)]
    data = dict(render_name=render.name, render_pci=render.pci_string, render_cuda_id=render.cuda_id,
                cuda_pci=cuda.pci_string, index=int(idx), uuid=uuid,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                shader=sapien.render.get_camera_shader_dir(),
                samples=sapien.render.get_ray_tracing_samples_per_pixel(),
                path_depth=sapien.render.get_ray_tracing_path_depth(),
                denoiser=str(sapien.render.get_ray_tracing_denoiser()), pid=os.getpid())
    if _pci(render.pci_string) != _pci(cuda.pci_string) or render.cuda_id != 0:
        raise RuntimeError(f"Mismatch between Vulkan and CUDA: {data}")
    return data


def bind_renderer():
    import sapien
    sapien.render.set_global_config(max_num_materials=50000, max_num_textures=50000)
    device = sapien.Device("cuda:0")
    if not device.can_render():
        raise RuntimeError(f"Vulkan unavailable for {device}")
    return sapien.render.SapienRenderer(device)


if __name__ == "__main__":
    import sapien
    import sapien.core as sp
    print(sapien.__file__, sapien.__version__, flush=True)
    print(sapien.render.get_device_summary(), flush=True)
    renderer = bind_renderer()
    engine = sp.Engine()
    engine.set_renderer(renderer)
    sapien.render.set_camera_shader_dir("rt")
    sapien.render.set_ray_tracing_samples_per_pixel(32)
    sapien.render.set_ray_tracing_path_depth(8)
    sapien.render.set_ray_tracing_denoiser("oidn")
    scene = engine.create_scene(sp.SceneConfig())
    print(json.dumps(check_device(scene), ensure_ascii=False), flush=True)
    scene.set_ambient_light([0.7,0.7,0.7])
    box = scene.create_actor_builder()
    box.add_box_visual(half_size=[.1, .1, .1], material=[.8, .1, .05])
    actor = box.build_static()
    actor.set_pose(sp.Pose([1., 0., 0.]))
    camera = scene.add_camera('probe', 320, 240, np.deg2rad(37.), .1, 100.)
    scene.update_render()
    camera.take_picture()
    rgb = (camera.get_picture("Color")[...,:3]*255).clip(0,255).astype(np.uint8)
    print(json.dumps(dict(shape=rgb.shape, mean=rgb.mean(), std=rgb.std(), center=rgb[120,160].tolist())))
    assert rgb.std() > 1 and rgb[120,160,0] > rgb[120,160,2]
