"""External, read-only GR1 sampler. Never enter the simulator or open its IPC socket."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
GR = Path(__file__).resolve().parent.parent
V2 = GR.parent
RESULTS = V2 / 'results/robocasa_gr1'
PROC = Path('/proc')
PINS = '30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658'
BRIDGE = '965c34dd196ccc9491709e34b7a6764767cd658cd0e0e86698aa665333c1283d'
HZ = os.sysconf('SC_CLK_TCK')
ROUTES = {'F60', 'U36', 'P42', 'BS2-42'}

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def sig(data):
    return sha(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())

def signed(blob):
    row = json.loads(blob)
    require(sig(row['data']) == row['sha256'], 'bad record digest')
    return row['data']

def pins():
    raw = (GR / 'protocol.json').read_bytes()
    require(sha(raw) == PINS and raw == (V2.parent / 'handoff/robocasa_gr1.protocol.json').read_bytes(),
            'unexpected GR1 protocol')
    cfg = json.loads(raw)
    env = cfg['environment']
    require(cfg['status'] == 'READY' and cfg['B'] == 1 and cfg['E'] == 12, 'GR1 scope')
    for ref in [*cfg['render_code'].values(), env['adapter'], env['launch'], env['usage']]:
        require(sha(Path(ref['path']).read_bytes()) == ref['sha256'], 'source pin changed')
    r13bridge = Path(env['adapter']['path']).with_name('bridge.py')
    require(sha(r13bridge.read_bytes()) == BRIDGE, 'R13A transport changed')
    layout = Path(cfg['layout']['path']).read_bytes()
    require(sha(layout) == cfg['layout']['sha256'], 'layout changed')
    tasks = {r['cell']:r['task'] for r in signed(layout)}
    require(len(tasks) == 24, 'layout cardinality')
    return cfg, tasks

def emit(event, **fields):
    print('GR1_OBS', json.dumps(dict(event=event, **fields), separators=(',', ':')), flush=True)

def stat(pid):
    return (PROC/str(pid)/'stat').read_text().rsplit(')',1)[1].split()

def cmd(pid):
    return [os.fsdecode(x) for x in (PROC/str(pid)/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')]

def find_worker(worker, cfg):
    # Identity must originate from A's live GR1 score ledger. Do not inspect unrelated processes.
    for path in (V2/'control/running').glob('robocasa_gr1-score-*.json'):
        try:
            receipt = json.loads(path.read_bytes())
        except FileNotFoundError:
            continue
        if receipt.get('worker_pid') != worker:
            continue
        job = receipt['job']
        require(job['stage'] == 'score' and job['domain'] == 'robocasa_gr1', 'wrong job')
        owner = receipt['pid']
        ws = stat(worker)
        require(stat(owner)[19] == str(receipt['birth']) and int(ws[1]) == owner, 'worker tree changed')
        require(cmd(worker) == receipt['cmd'] and (PROC/str(worker)/'cwd').resolve() == V2, 'worker arguments changed')
        dev = receipt['device']
        require(any(d['id'] == dev['id'] and d['uuid'] == dev['uuid'] for d in cfg['approved_devices']), 'device')
        items = job.get('items', [job])
        for it in items:
            require(it['domain']=='robocasa_gr1' and it['stage']=='score' and it['case'] in ROUTES and
                    0 <= it['cell'] < 24 and 0 <= it['start'] < it['stop'] <= 50, 'unexpected task')
        return owner, ws[19], dev, items, receipt['started']
    raise ValueError('no matching live A GR1 score worker')

def available_children(worker):
    children = set()
    for p in (PROC/str(worker)/'task').glob('*/children'):
        try:
            children.update(map(int, p.read_text().split()))
        except FileNotFoundError:
            continue
    return children

def identify_sim(pid, worker, cfg, tasks, items, dev):
    vals = stat(pid)
    args = cmd(pid)
    if int(vals[1]) != worker or len(args) != 10 or args[4] != 'gr1' or args[-1] != 'full':
        return None
    root = (PROC/str(pid)/'cwd').resolve()
    require(root.parent == V2/'tmp' and root.name.startswith('robocasa_gr1-'), 'wrong simulation root')
    require(args[:3] == [str(root/'env/gr1/bin/python'), '-u', str(root/'src/bridge.py')] and
            args[3].isdecimal() and args[6]=='tabletop', 'wrong launch arguments')
    for local, pin in [('src/bridge.py','sim_entry.py'),('src/gr1_env.sh','sim_env.sh'),('eval/precision.py','precision.py')]:
        require((root/local).resolve() == Path(cfg['render_code'][pin]['path']), 'unexpected simulator link')
    gpu, = json.loads((root/'checks/devices.json').read_bytes())
    require(gpu['uuid'] == dev['uuid'] and gpu['id'] == dev['id'], 'simulator device changed')
    cells = {it['cell'] for it in items if [tasks[it['cell']], 'tabletop',str(it['stop']),str(it['start'])] == args[5:9]}
    require(len(cells) == 1, 'unrecognized GR1 scene range')
    return vals[19], cells.pop()

def point(pid, birth, parent):
    s = stat(pid)
    if s[19] != birth or int(s[1]) != parent or s[0] == 'Z':
        raise ProcessLookupError
    root = PROC/str(pid)
    cpu, wait, _ = map(int,(root/'schedstat').read_text().split())
    io = dict(x.split(': ') for x in (root/'io').read_text().splitlines())
    wchan = (root/'wchan').read_text().strip() or '?'
    return dict(t=time.monotonic(), cpu_ticks=int(s[11])+int(s[12]), main_cpu=cpu, main_wait=wait,
                wchan=wchan, threads=int(s[17]), **{k:int(io[k]) for k in ('rchar','wchar','read_bytes','write_bytes')})

def summarize(seq):
    first, last = seq[0], seq[-1]
    delta = lambda k:last[k] - first[k]
    return dict(samples=len(seq), observed_s=round(delta('t'),3), cpu_s=round(delta('cpu_ticks')/HZ,3),
                main_cpu_s=round(delta('main_cpu')/1e9,3), main_runqueue_s=round(delta('main_wait')/1e9,3),
                max_threads=max(x['threads'] for x in seq),
                wait_sites=Counter(x['wchan'] for x in seq).most_common(3),
                io_MiB={k:round(delta(k)/2**20,3) for k in ('rchar','wchar','read_bytes','write_bytes')})

def row_timing(blob, signature, worker, dev, case, name, started):
    data = signed(blob)
    require(data['sig']==signature and data['domain']=='robocasa_gr1' and data['route']=='E-'+case and
            data['id']==name and data['hardware']['uuid']==dev['uuid'] and data['producer_pid']==worker and
            data['finished_s']>=started, 'row belongs to a different job')
    plans = data['plans']
    require(0 < len(plans) == data['queries'] == data['graph_replays'] and
            all(p['t5_calls']==1 for p in plans) and sum(x['seconds'] for x in plans)==data['planning_s'],
            'query counts or planning time')
    return dict(case=case, trial=name, steps=data['steps'], queries=len(plans),
                setup_s=round(data['setup_s'],3), simulation_and_ipc_s=round(data['simulation_wait_s'],3),
                planning_s=round(data['planning_s'],3), queue_in_planning_s=round(sum(x.get('queue_s',0) for x in plans),3),
                episode_s=round(data['episode_s'],3))

def rows(items):
    for x in items:
        for n in range(x['start'], x['stop']):
            name = f"{x['cell']:03}-{n:03}"
            yield RESULTS/x['case']/'rows'/(name+'.json'), (x['case'],name)

def observe(worker, duration):
    cfg, tasks = pins()
    owner, birth, dev, items, started = find_worker(worker,cfg)
    pending = {path:key for path,key in rows(items) if not path.exists()}
    def poll_rows():
        for path,(case,name) in tuple(pending.items()):
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                continue
            manifest = json.loads((RESULTS/case/'signature.json').read_bytes())
            require(manifest['protocol']==PINS and manifest['case']==case, 'manifest mismatch')
            emit('committed', **row_timing(data,sig(manifest),worker,dev,case,name,started))
            del pending[path]
    start = time.monotonic()
    emit('start', worker=worker, gpu=dev['id'], max_s=duration, lanes=len(items), pending=len(pending))
    active, sampled = {}, {}
    next_scan = start
    while time.monotonic()-start < duration:
        try:
            state = stat(worker)
            if state[19] != birth or int(state[1]) != owner or state[0]=='Z':
                break
            if time.monotonic() >= next_scan:
                next_scan = time.monotonic()+1
                for pid in available_children(worker) - set(active):
                    try:
                        identity = identify_sim(pid, worker, cfg, tasks, items, dev)
                    except (FileNotFoundError,ProcessLookupError):
                        continue
                    if identity:
                        active[pid] = identity
                poll_rows()
                if not pending:
                    break
        except (FileNotFoundError,ProcessLookupError):
            break
        for pid,(stamp,cell) in tuple(active.items()):
            try:
                readout = point(pid, stamp, worker)
            except (FileNotFoundError,ProcessLookupError):
                del active[pid]
                continue
            sampled.setdefault((pid,stamp,cell),[]).append(readout)
        time.sleep(0.25)
    poll_rows()
    for (pid,stamp,cell), seq in sampled.items():
        emit('sim', pid=pid, birth=stamp, cell=cell, **summarize(seq))
    emit('end', worker=worker, simulators=len(sampled), pending=len(pending), elapsed_s=round(time.monotonic()-start,3))

def self_test():
    cfg, tasks = pins()
    require(len(tasks)==24 and cfg['renderer'].startswith('MuJoCo 3.2.6'), 'protocol')
    case, name = 'P42','018-001'
    root = RESULTS/case
    blob = (root/'rows'/(name+'.json')).read_bytes()
    r = signed(blob)
    p = sig(json.loads((root/'signature.json').read_bytes()))
    args = p,r['producer_pid'],r['hardware'],case,name,0
    result = row_timing(blob,*args)
    require(result['queries']==60 and result['steps']==720,'historical row shape')
    try:
        row_timing(blob,p,-1,*args[2:])
    except ValueError:
        pass
    else:
        raise ValueError('foreign PID accepted')
    a = dict(t=0,cpu_ticks=0,main_cpu=0,main_wait=0,wchan='0',threads=1,
             rchar=0,wchar=0,read_bytes=0,write_bytes=0)
    b = dict(a,t=2,cpu_ticks=HZ,main_cpu=900000000,main_wait=250000000,rchar=2**20)
    z = summarize([a,b])
    require(z['cpu_s']==1 and z['main_runqueue_s']==0.25 and z['io_MiB']['rchar']==1,'sample math')
    emit('self_test', status='PASS', protocol=PINS[:12], tasks=len(tasks), archive=name)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--worker-pid',type=int)
    group.add_argument('--self-test',action='store_true')
    parser.add_argument('--seconds',type=int,default=180)
    options = parser.parse_args()
    try:
        if options.self_test:
            self_test()
        else:
            require(options.worker_pid>1 and 1<=options.seconds<=3600,'duration or worker PID')
            observe(options.worker_pid, options.seconds)
    except (OSError,ValueError,KeyError,IndexError,TypeError) as exc:
        emit('observer_stopped', reason=str(exc)[:160])
        raise SystemExit(2)
