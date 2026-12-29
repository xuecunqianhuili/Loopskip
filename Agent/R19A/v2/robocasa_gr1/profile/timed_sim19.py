"""Optional timing for one non-scoring isolated GR1 simulator. No policy or simulation imports."""
import sys
import os
import runpy
import json
import hashlib
from functools import wraps
from importlib.machinery import PathFinder
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
AGENT = HERE.parents[3]
PINNED = {
    'sim_entry.py':'57e489bd7c1f23daa5f9cc4aedcce8adaf966e4cff585c5d5ed44fe7ae34f02d',
    'precision.py':'828f174df43d820dab1f2ae70d13062ad39527de12b211bfc003c571b8f1b468',
    'sim_env.sh':'8e1c534d6032bcca0db5ab8c260c9a0c97cbbd497bb574a01d21f3dd2fa06709',
    'bridge.py':'965c34dd196ccc9491709e34b7a6764767cd658cd0e0e86698aa665333c1283d',
    'gr1_sim.py':'e93769b1e0a1571798880b20e08b8b6cf9ff698bdfc1fee666844e5e464264ce',
}
CALLS = ('mj_step','mj_step1','mj_step2','mjr_render','mjr_readPixels')

def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)

def check_file(path, expected):
    require(path.resolve(strict=True)==expected and
            hashlib.sha256(path.read_bytes()).hexdigest()==PINNED[expected.name], 'unrecognized '+expected.name)

def check_command(args):
    require(len(args)==10 and args[1]=='--non-scoring', 'requires explicit --non-scoring and the original GR1 arguments')
    entry, fd, bench, task, mode, end, start, kind = args[2:]
    require(bench=='gr1' and mode=='tabletop' and kind=='full' and fd.isdecimal() and
            task.startswith('gr1_unified/') and 0<=int(start)<int(end)<=50, 'expected GR1 full simulation')
    out = Path(os.environ['OUT']).resolve()
    a = AGENT/'R13A'
    require(Path.cwd()==out==Path(os.environ['D']).resolve() and out.is_relative_to(AGENT/'R19A') and
            os.environ['BENCH']=='robocasa_gr1' and Path(os.environ['A']).resolve()==a and
            'R13_RENDER_AUDIT' not in os.environ, 'wrong simulator scope')
    require(Path(entry)==out/'src/bridge.py', 'expected original entry')
    r13 = AGENT/'R13B/robocasa_gr1/official_e_fp32/eval'
    check_file(Path(entry),r13/'sim_entry.py')
    check_file(out/'src/gr1_env.sh',r13/'sim_env.sh')
    check_file(out/'eval/precision.py',r13/'precision.py')
    for file in ('bridge.py','gr1_sim.py'):
        check_file(a/'src'/file,a/'src'/file)
    return a/'src/bridge.py'

class Timings:
    def __init__(self):
        self.counts = {}
        self.phase = 'other'
        self.undo = []
        self.prepared = False
        self.connected = False

    def record(self, key, elapsed):
        pair = self.counts.get(key)
        if pair is None:
            self.counts[key] = [1,elapsed]
        else:
            pair[0] += 1
            pair[1] += elapsed

    def patch(self, obj, name, replacement):
        original = getattr(obj,name)
        local = name in vars(obj)
        setattr(obj,name,replacement)
        self.undo.append((obj,name,original,local,replacement))

    def restore(self):
        for obj,name,original,local,replacement in reversed(self.undo):
            # The signed client loader restores its native _client itself.
            if getattr(obj,name) is replacement:
                if local:
                    setattr(obj,name,original)
                else:
                    delattr(obj,name)
        self.undo.clear()

    def wrap_phase(self, cls, attr, phase):
        fn = getattr(cls,attr)
        @wraps(fn)
        def wrapped(*args,**kw):
            prev = self.phase
            self.phase = phase
            t = perf_counter_ns()
            try:
                return fn(*args,**kw)
            finally:
                self.phase = prev
                self.record(phase,perf_counter_ns()-t)
        self.patch(cls,attr,wrapped)

    def wrap_native(self, mj, name):
        fn = getattr(mj,name)
        @wraps(fn)
        def wrapped(*args,**kw):
            t = perf_counter_ns()
            try:
                return fn(*args,**kw)
            finally:
                elapsed = perf_counter_ns()-t
                self.record(self.phase+'.'+name,elapsed)
        self.patch(mj,name,wrapped)

    def watch_connection(self, link):
        # Only this bridge's instance. Do not inspect the action, observation or response.
        send, recv = link.send, link.recv
        pending = 'other'
        @wraps(send)
        def timed_send(message):
            nonlocal pending
            pending = message[0] if isinstance(message,tuple) and message and message[0] in ('plan','commit','done') else 'other'
            t = perf_counter_ns()
            try:
                return send(message)
            finally:
                self.record('ipc.send_'+pending,perf_counter_ns()-t)
        @wraps(recv)
        def timed_recv():
            t = perf_counter_ns()
            try:
                return recv()
            finally:
                self.record('ipc.recv_'+pending,perf_counter_ns()-t)
        self.patch(link,'send',timed_send)
        self.patch(link,'recv',timed_recv)
        self.connected = True

    def install(self, transport, sim, modules):
        make_connection = transport.Connection
        prepare_mjcf = sim._client
        def connect(*args,**kwargs):
            link = make_connection(*args,**kwargs)
            self.watch_connection(link)
            return link
        @wraps(prepare_mjcf)
        def prepare(*args,**kwargs):
            # All native imports, EGL selection and the original rendering setup run first.
            client = prepare_mjcf(*args,**kwargs)
            mj = modules['mujoco']
            for name in CALLS:
                self.wrap_native(mj,name)
            self.wrap_phase(client.SeededSimulation,'setup_environment','setup')
            self.wrap_phase(client.gym.vector.SyncVectorEnv,'reset','reset')
            self.wrap_phase(client.gym.vector.SyncVectorEnv,'step','step')
            self.prepared = True
            return client
        self.patch(transport,'Connection',connect)
        self.patch(sim,'_client',prepare)

    def report(self, ok, wall_ns):
        return dict(scored=False,returned=ok,linked=self.connected,prepared=self.prepared,
                    pid=os.getpid(),wall_s=round(wall_ns/1e9,6),count_and_ms={
                        k:[n,round(ns/1e6,4)] for k,(n,ns) in sorted(self.counts.items())})

class BridgeHook:
    """Observe the original import after the R13B prepare_mjcf callback has been defined."""
    def __init__(self, expected, timers):
        self.expected, self.timers = expected, timers

    def find_spec(self, fullname, path=None, target=None):
        if fullname!='bridge':
            return None
        sys.meta_path.remove(self)
        spec = PathFinder.find_spec(fullname,path,target)
        require(spec and Path(spec.origin).resolve()==self.expected, 'wrong GR1 transport')
        original_exec = spec.loader.exec_module
        def execute(transport):
            spec.loader.exec_module = original_exec
            original_exec(transport)
            self.timers.install(transport,sys.modules['gr1_sim'],sys.modules)
        spec.loader.exec_module = execute
        return spec

def execute(args, expected, timers):
    require('bridge' not in sys.modules and 'gr1_sim' not in sys.modules, 'fresh process required')
    hook = BridgeHook(expected,timers)
    old_args, old_path = sys.argv, sys.path[:]
    try:
        # Match CPython's resolved script directory and original argv, including the symlink name.
        sys.path[0] = str(Path(args[0]).resolve().parent)
        sys.argv = list(args)
        sys.meta_path.insert(0,hook)
        runpy.run_path(args[0],run_name='__main__')
    finally:
        if hook in sys.meta_path:
            sys.meta_path.remove(hook)
        timers.restore()
        sys.argv = old_args
        sys.path[:] = old_path

def main():
    expected = check_command(sys.argv)
    timers = Timings()
    start = perf_counter_ns()
    ok = False
    try:
        execute(sys.argv[2:],expected,timers)
        ok = True
    finally:
        try:
            print('GR1_SIM_PROFILE',json.dumps(timers.report(ok,perf_counter_ns()-start),
                                               separators=(',',':')),flush=True)
        except OSError:
            pass

if __name__=='__main__':
    main()
