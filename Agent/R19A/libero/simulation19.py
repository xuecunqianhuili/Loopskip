"""RUN-only LIBERO harness. One dedicated child and one private socket pair per slot."""
import asyncio
import ctypes as c
import json
import os
from contextlib import contextmanager
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback
import uuid

from paths import need, SUITES

OUT = Path(__file__).resolve().parent
ORIGIN = OUT.parents[1] / "R08B_32x10"
HARNESS = Path('/home/shared/RoboSIM/vla-evaluation-harness')
COMMIT = 'a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
LIBERO = (ORIGIN / '../../simulator/LIBERO').resolve()
EASY = Path('/home/jmguo/miniconda3/envs/easywam/bin/python')
OFFICIAL = dict(zip(SUITES, ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'), strict=True))


def names():
    from libero.libero import benchmark
    need(Path(benchmark.__file__).resolve().is_relative_to(LIBERO), 'wrong LIBERO source')
    result = {}
    for suite, code in OFFICIAL.items():
        tasks = benchmark.get_benchmark_dict()[code](task_order_index=0)
        need(tasks.n_tasks == 10, 'official task count')
        for idx in range(10):
            obj = tasks.get_task(idx)
            need(obj.name and obj.language and obj.bddl_file == obj.name + '.bddl', 'task metadata')
            result[suite, idx] = obj.name
    return result


def _verify_source():
    cmd = ['git', '-c', 'safe.directory=' + str(HARNESS), '--no-optional-locks', f'--git-dir={HARNESS}/.git', f'--work-tree={HARNESS}']
    version = subprocess.check_output(cmd + ['rev-parse', 'HEAD'], cwd=HARNESS, text=True).strip()
    need(version == COMMIT, 'harness revision')
    subprocess.run(cmd + ['diff', '--quiet', '--no-ext-diff', 'HEAD', '--', 'src'],
                   cwd=HARNESS, check=True)


class _EGL:
    """Look up the UUID before creating any display, then verify the actual current GL context."""
    def __init__(self, expected):
        self.lib = c.CDLL('libEGL.so.1')
        self.lib.eglGetProcAddress.restype = c.c_void_p
        self.lib.eglGetProcAddress.argtypes = [c.c_char_p]
        self.expected = expected
        devices = (c.c_void_p * 64)()
        count = c.c_int()
        query = self.fn(b'eglQueryDevicesEXT', c.c_uint, c.c_int, c.c_void_p, c.c_void_p)
        need(query(len(devices), devices, c.byref(count)) and 0 < count.value < len(devices),
             'EGL enumeration failed')
        binary = self.fn(b'eglQueryDeviceBinaryEXT', c.c_uint, c.c_void_p, c.c_int,
                         c.c_int, c.c_void_p, c.c_void_p)
        ordinal = []
        for i in range(count.value):
            buf, size = (c.c_ubyte * 16)(), c.c_int()
            if binary(devices[i], 0x335C, 16, buf, c.byref(size)) and size.value == 16:
                if 'GPU-' + str(uuid.UUID(bytes=bytes(buf))) == expected:
                    ordinal.append(i)
        need(len(ordinal) == 1, 'expected a unique EGL UUID')
        self.ordinal = ordinal[0]
        os.environ['MUJOCO_EGL_DEVICE_ID'] = str(self.ordinal)

    def fn(self, name, returns, *args):
        addr = self.lib.eglGetProcAddress(name)
        need(addr, name)
        return c.CFUNCTYPE(returns, *args)(addr)

    def current(self, bench):
        need(bench.egl is not None and bench.egl.context is not None, 'missing EGL context')
        bench.egl.make_current()
        buf = (c.c_ubyte * 16)()
        self.fn(b'glGetUnsignedBytevEXT', None, c.c_uint, c.c_void_p)(0x9597, buf)
        uid = 'GPU-' + str(uuid.UUID(bytes=bytes(buf)))
        need(uid == self.expected, 'active GL UUID')
        need(int(bench._env.env.sim._render_context_offscreen.con.offSamples) == 0,
             'multisampling enabled')
        return uid


def _snapshot(bench):
    import mujoco
    import numpy as np
    import torch
    from waves import bit_hash

    domain = bench._env.env
    m, d = domain.sim.model._model, domain.sim.data._data
    mask = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    vector = np.empty(mujoco.mj_stateSize(m, mask), dtype=d.qpos.dtype)
    mujoco.mj_getState(m, d, vector, mask)
    # Keep native field shapes and dtypes as well as the authoritative integration vector.
    fields = 'qpos qvel act qacc_warmstart ctrl qfrc_applied xfrc_applied eq_active mocap_pos mocap_quat userdata plugin_state'
    state = {k: np.array(getattr(d, k), copy=True) for k in fields.split()}
    state.update(time=d.time, mask=mask, integration=vector)
    model = {k: np.array(getattr(m, k), copy=True) for k in
             'body_pos body_quat geom_pos geom_quat geom_rgba site_pos site_quat site_rgba cam_pos cam_quat'.split()}
    robots = []
    for robot in domain.robots:
        osc = robot.controller
        need(osc.interpolator_pos is None and osc.interpolator_ori is None, 'unexpected interpolator')
        commands = {k: np.array(getattr(osc, k), copy=True) for k in
                    'goal_pos goal_ori initial_joint kp kd'.split()}
        commands['gripper'] = np.array(robot.gripper.current_action, copy=True)
        robots.append(commands)
    sites = {}
    for obj in [*domain.fixtures_dict.values(), *domain.objects_dict.values()]:
        for key, pair in obj.object_properties.get('vis_site_names', {}).items():
            name, visible = pair
            sites[obj.name + '/' + key] = (name, visible)
    need(domain.timestep == 30 and not bench.actions, 'settling count')
    task = dict(name=bench.task_name, language=bench._task['name'], suite=bench.suite,
                goal=domain.parsed_problem['goal_state'], sites=sites, timestep=domain.timestep,
                time=domain.cur_time, done=domain.done, prev_grip=bench.prev_grip.copy())
    rng = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state().numpy())
    # Compact field hashes cross the pipe. The outer hash is computed identically by waves.run_wave.
    return {k: bit_hash(v) for k, v in dict(physics=state, model=model, task=task,
                                            controllers=robots, rng=rng).items()}


async def _serve(conn, slot, device, proof):
    uid = device['uuid']
    egl = _EGL(uid)
    from adapter.harness import WAMBenchmark
    from adapter.eval_libero import MAX_STEPS
    from libero.libero import benchmark
    import numpy as np
    import torch
    import vla_eval.benchmarks.base as base
    import vla_eval.benchmarks.libero.benchmark as libero_bench

    modules = (base, libero_bench, benchmark, sys.modules[WAMBenchmark.__module__])
    roots = (HARNESS / 'src', HARNESS / 'src', LIBERO, ORIGIN / 'src/adapter')
    files = [Path(mod.__file__).resolve() for mod in modules]
    need(all(path.is_relative_to(root) for path, root in zip(files, roots, strict=True)), 'import mismatch')
    need(issubclass(WAMBenchmark, libero_bench.LIBEROBenchmark), 'benchmark class')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    need(not torch.cuda.is_initialized(), 'simulator initialized CUDA')
    info = dict(pid=os.getpid(), parent=os.getppid(), group=os.getpgrp(), slot=slot, uuid=uid,
                index=device['index'], egl=egl.ordinal, cores=sorted(os.sched_getaffinity(0)),
                commit=COMMIT, imports=list(map(str, files)), python=sys.executable)
    print(json.dumps(info), file=proof, flush=True)
    conn.send(('ready', info))
    bench = None
    ended = True
    try:
        while True:
            op, data = conn.recv()
            if op == 'close':
                return
            if op == 'reset':
                entry = data
                need(entry['slot'] == slot and entry['uuid'] == entry['egl'] == uid, 'wrong slot/device')
                need(entry['task_id'] in range(10) and entry['init_state'] in range(50), 'task/init index')
                if bench is not None:
                    bench.cleanup()
                    bench = None
                random.seed(42)
                np.random.seed(42)
                torch.manual_seed(42)
                code = OFFICIAL[entry['suite']]
                cap = MAX_STEPS[code]
                bench = WAMBenchmark(suite=code, task_id=entry['task_id'], seed=42, prefix=10,
                                     max_steps=cap, videos=0, video_root=OUT / 'recordings', fast_render=True)
                task, = bench.get_tasks()
                need(len(bench.initial_states) >= 50 and task['task_obj'].name == entry['task_name'], 'task')
                await bench.start_episode(dict(task, episode_idx=entry['init_state']))
                actual = egl.current(bench)
                state = _snapshot(bench)
                obs = await bench.get_observation()
                need(obs['physical_step'] == 0 and obs['states'].shape == (8,), 'reset observation')
                need(not torch.cuda.is_initialized(), 'simulator CUDA')
                print(json.dumps(dict(wave=entry['wave'], slot=slot, gl_uuid=actual,
                                      state=state, r08_flat_hash=bench.initial_hash)), file=proof, flush=True)
                ended = False
                conn.send((op, (state, obs)))
            elif op == 'step':
                need(not ended and bench is not None and len(bench.actions) < cap, 'terminal/over budget')
                need(data.shape == (7,) and data.dtype == np.float32 and np.isfinite(data).all(), 'command')
                await bench.apply_action({'actions': data})
                done = bool(bench._last_result.done)
                ended = done or len(bench.actions) == cap
                obs = await bench.get_observation() if not ended and len(bench.actions) % 10 == 0 else None
                conn.send((op, (obs, done)))
            else:
                raise ValueError(op)
    finally:
        if bench is not None:
            bench.cleanup()


def _child(fd, parent):
    # A dead driver must not leave a renderer occupying the device.
    need(c.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0 and os.getppid() == parent, 'parent')
    with Connection(fd) as conn:
        try:
            device, slot, group = conn.recv()
            need(os.getpgrp() == group and device['uuid'] == device['egl_uuid'], 'parent group/device')
            need(os.getenv('CUDA_VISIBLE_DEVICES') == '' and os.getenv('PYTHONHASHSEED') == '42', 'child env')
            core = device['cores'][slot + 1]
            os.sched_setaffinity(0, {core})
            need(os.sched_getaffinity(0) == {core}, 'CPU affinity')
            loc = OUT / 'checks/egl'
            loc.mkdir(exist_ok=True)
            with (loc / f'{time.time_ns()}-{os.getpid()}-{slot}.jsonl').open('x') as proof:
                asyncio.run(_serve(conn, slot, device, proof))
        except BaseException:
            try:
                conn.send(('error', traceback.format_exc()))
            except (EOFError, OSError):
                pass
            raise


class Slot:
    def __init__(self, device, slot):
        self.pending = 'ready'
        self.slot = slot
        self.device = device
        self.conn, child = Pipe()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                   WAM_REUSE_ASSETS='1', WAM_FAST_RENDER='1', WAM_EVAL_GRAPHS='0')
        env.pop('MUJOCO_EGL_DEVICE_ID', None)
        with child:
            self.process = subprocess.Popen(
                [str(EASY), '-Bu', str(Path(__file__).resolve()), str(child.fileno()), str(os.getpid())],
                cwd=OUT, pass_fds=(child.fileno(),), env=env, stdin=subprocess.DEVNULL)
        try:
            self.conn.send((device, slot, os.getpgrp()))
        except BaseException:
            self.close()
            raise

    def _send(self, op, data):
        need(self.pending is None, 'concurrent command on the same slot')
        self.pending = op
        self.conn.send((op, data))

    def _recv(self, op):
        need(self.pending == op, 'unexpected slot operation')
        if not self.conn.poll(300):
            raise TimeoutError(f'slot {self.slot} {op}')
        tag, payload = self.conn.recv()
        if tag == 'error':
            raise RuntimeError(payload)
        need(tag == op, 'slot response mismatch')
        self.pending = None
        return payload

    def reset_async(self, entry):
        self._send('reset', entry)

    def reset_result(self):
        return self._recv('reset')

    def reset(self, entry):
        self.reset_async(entry)
        return self.reset_result()

    def step_async(self, cmd):
        self._send('step', cmd)

    def step_result(self):
        return self._recv('step')

    def step(self, cmd):
        self.step_async(cmd)
        return self.step_result()

    def close(self):
        try:
            if self.pending is None:
                self.conn.send(('close', None))
        except (BrokenPipeError, OSError):
            pass
        self.conn.close()
        try:
            self.process.wait(timeout=3 if self.pending is None else 0.1)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


@contextmanager
def Four(device):
    need(Path.cwd() == OUT and Path(sys.executable).samefile(EASY), 'working directory or env')
    need(device['uuid'] == device['egl_uuid'] == os.environ['CUDA_VISIBLE_DEVICES']
         and device['uuid'].startswith('GPU-'), 'parent CUDA binding')
    need(len(device['cores']) == len(set(device['cores'])) == 5, 'five assigned cores required')
    need(Path(os.environ['LIBERO_CONFIG_PATH']).resolve().is_relative_to(OUT), 'LIBERO config path')
    need((Path(os.environ['LIBERO_CONFIG_PATH']) / 'config.yaml').is_file(), 'LIBERO config missing')
    _verify_source()
    workers = []
    try:
        for slot in range(4):
            workers.append(Slot(device, slot))
        for worker in workers:
            info = worker._recv('ready')
            need(info['pid'] == worker.process.pid and info['slot'] == worker.slot
                 and info['group'] == os.getpgrp() and info['uuid'] == device['uuid'], 'slot identity')
        yield workers
    finally:
        for worker in workers:
            worker.close()


if __name__ == '__main__':
    _child(int(sys.argv[1]), int(sys.argv[2]))
