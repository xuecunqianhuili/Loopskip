"""Read-only 30 s host, process tree and NVML sample. Run with python -B."""
import ctypes as ct
import json, os, statistics, sys, time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
import devices19 as nv
from base19 import A, now, sha, write

PROC = Path('/proc')
HZ = os.sysconf('SC_CLK_TCK')
MIB = 2**20
SAMPLES, PERIOD = 16, 2
mean = statistics.mean

def numbers(path):
    return {x[0].rstrip(':'):int(x[1]) for line in path.read_text().splitlines()
            if len(x:=line.split()) > 1 and x[1].isdigit()}

def stat(path):
    return path.read_text().rsplit(')',1)[1].split()

def host():
    lines = (PROC/'stat').read_text().splitlines()
    ticks = [int(v) for v in lines[0].split()[1:9]]
    fields = numbers(PROC/'stat')
    mem = numbers(PROC/'meminfo')
    psi = {}
    for kind in ('cpu','memory','io'):
        for line in (PROC/'pressure'/kind).read_text().splitlines():
            psi[kind+'_'+line.split()[0]] = int(line.split('total=')[1])
    disks = {}
    for line in (PROC/'diskstats').read_text().splitlines():
        a = line.split()
        if (Path('/sys/block')/a[2]).is_dir() and not a[2].startswith(('loop','ram')):
            disks[a[2]] = dict(read_sectors=int(a[5]),write_sectors=int(a[9]),
                                inflight=int(a[11]),busy_ms=int(a[12]),weighted_ms=int(a[13]))
    fs = {}
    for path in ('/','/home','/dev/shm'):
        s = os.statvfs(path)
        fs[path] = dict(free_MiB=s.f_bavail*s.f_frsize/MIB,
                        used_MiB=(s.f_blocks-s.f_bfree)*s.f_frsize/MIB,
                        total_MiB=s.f_blocks*s.f_frsize/MIB,free_inodes=s.f_favail)
    return dict(ticks=ticks,psi_us=psi,mem_MiB={k:mem[k]/1024 for k in
                ('MemTotal','MemAvailable','Cached','Buffers','Shmem','Dirty','Writeback','SwapTotal','SwapFree')},
                load=list(os.getloadavg()),runnable=fields['procs_running'],blocked=fields['procs_blocked'],
                disk=disks,fs=fs)

def watts(i):
    h = ct.c_void_p()
    lib = nv.library()
    nv.check_nv(lib.nvmlDeviceGetHandleByIndex_v2(i,ct.byref(h)))
    value = ct.c_uint()
    nv.check_nv(lib.nvmlDeviceGetPowerUsage(h,ct.byref(value)))
    return value.value/1000

def snapshot():
    start = time.monotonic()
    sample = dict(time=now(),t=start,host=host(),gpus=[],pids={})
    roots = {}
    by_parent = defaultdict(list)
    stats = {}
    # Use a single process tree for this sample. The start tick distinguishes recycled PIDs.
    for p in PROC.iterdir():
        if not p.name.isdigit():continue
        try:s = stat(p/'stat')
        except OSError:continue
        pid = int(p.name)
        stats[pid] = s
        by_parent[int(s[1])].append(pid)
    for path in (A/'control/running').glob('robocasa_gr1-*.json'):
        try:r = json.loads(path.read_bytes())
        except FileNotFoundError:continue
        supervisor, worker = r['pid'], r.get('worker_pid')
        if supervisor not in stats or stats[supervisor][19]!=r['birth']:continue
        if worker not in by_parent[supervisor]:continue
        j = r['job']
        roots[worker] = dict(group='gr1_model',stage=j['stage'],device=r['device']['id'],
                             worker_pid=worker,resident=bool(j.get('resident')),lanes=len(j.get('items',[j])))
    for d in nv.inventory():
        processes = []
        for z in d['jobs']:
            i = z['pid']
            if z['owner']=='R19B':role = 'R19B'
            elif z['owner']=='R19A' and 'robocasa_gr1' in z['cmd'] and 'G' in z['kind']:role = 'gr1_sim'
            else:role = 'other_gpu'
            roots.setdefault(i,dict(group=role))
            processes.append(dict(pid=i,kind=z['kind'],MiB=int(z['memory'].split()[0])))
        sample['gpus'].append(dict(id=d['id'],uuid=d['uuid'],util_pct=d['util'],power_W=watts(d['id']),
                                   free_MiB=d['free_mib'],used_MiB=d['used_mib'],processes=processes))
    # The simulator is a direct child of the score worker. Include its startup before EGL attaches.
    for i, root in list(roots.items()):
        if root['group']!='gr1_model':continue
        for child in by_parent[i]:
            try:args = (PROC/str(child)/'cmdline').read_bytes()
            except OSError:continue
            if b'/bridge.py' in args or b'/replay_reset.py' in args or b'R19A-sim' in args:
                roots[child] = dict(root,group='gr1_sim')
    pending = [(i,i,r) for i,r in roots.items()]
    while pending:
        i, root, meta = pending.pop()
        if i not in stats or i in sample['pids']:continue
        s = stats[i]
        p = PROC/str(i)
        x = dict(meta,root_pid=root,ppid=int(s[1]),birth=int(s[19]),state=s[0],cpu_ticks=int(s[11])+int(s[12]),
                 major_faults=int(s[9]),threads=int(s[17]),rss_MiB=round(int(s[21])*os.sysconf('SC_PAGE_SIZE')/MIB,2))
        try:
            io = numbers(p/'io')
            x['io'] = {k:io[k] for k in ('read_bytes','write_bytes','rchar','wchar')}
        except OSError:pass
        if meta['group'].startswith('gr1_'):
            active = Counter()
            try:
                for tid in (p/'task').iterdir():
                    try:active[stat(tid/'stat')[0]] += 1
                    except OSError:pass
            except OSError:pass
            x['thread_states'] = dict(active)
        sample['pids'][i] = x
        pending.extend((j,root,meta) for j in by_parent[i] if j not in roots)
    for d in sample['gpus']:
        for x in d['processes']:
            x['group'] = roots[x['pid']]['group']
    sample['read_s'] = time.monotonic()-start
    return sample

def summarize(samples):
    a,b = samples[0],samples[-1]
    elapsed = b['t']-a['t']
    t = [z-y for y,z in zip(a['host']['ticks'],b['host']['ticks'])]
    out = dict(elapsed_s=elapsed,host_busy_pct=100*(1-(t[3]+t[4])/sum(t)),
               iowait_pct=100*t[4]/sum(t),psi_pct={k:(v-a['host']['psi_us'][k])/1e4/elapsed
               for k,v in b['host']['psi_us'].items()},mean_load1=mean(x['host']['load'][0] for x in samples),
               min_mem_available_GiB=min(x['host']['mem_MiB']['MemAvailable'] for x in samples)/1024,
               max_shm_used_MiB=max(x['host']['fs']['/dev/shm']['used_MiB'] for x in samples),
               disk={},groups={},gpu=[])
    for name,last in b['host']['disk'].items():
        first = a['host']['disk'].get(name)
        if not first:continue
        out['disk'][name] = dict(busy_pct=(last['busy_ms']-first['busy_ms'])/10/elapsed,
            read_MiB_s=(last['read_sectors']-first['read_sectors'])/2048/elapsed,
            write_MiB_s=(last['write_sectors']-first['write_sectors'])/2048/elapsed)
    for d in a['gpus']:
        seq = [x['gpus'][d['id']] for x in samples]
        assert all(dev['uuid']==d['uuid'] for dev in seq)
        out['gpu'].append(dict(id=d['id'],uuid=d['uuid'],mean_util_pct=mean(x['util_pct'] for x in seq),
              mean_power_W=mean(x['power_W'] for x in seq),min_free_MiB=min(x['free_MiB'] for x in seq),
              max_contexts_by_group={r:max(sum(p['group']==r for p in dev['processes']) for dev in seq)
                                     for r in ('gr1_model','gr1_sim','R19B','other_gpu')}))
    for role in sorted({p['group'] for x in samples for p in x['pids'].values()}):
        lists = [[p for p in x['pids'].values() if p['group']==role] for x in samples]
        diffs = Counter()
        for x,y in zip(samples,samples[1:]):
            for i,v in y['pids'].items():
                u = x['pids'].get(i)
                if not u or u['group']!=role or v['group']!=role or v['birth']!=u['birth']:continue
                diffs['ticks'] += v['cpu_ticks']-u['cpu_ticks']
                diffs['major_faults'] += v['major_faults']-u['major_faults']
                diffs['intervals'] += 1
                if 'io' not in u or 'io' not in v:continue
                diffs['io_intervals'] += 1
                for k,n in v['io'].items():diffs[k]+=n-u['io'][k]
        z = dict(mean_processes=mean(map(len,lists)),mean_cores=diffs['ticks']/HZ/elapsed,
                 mean_threads=mean(sum(p['threads'] for p in l) for l in lists),
                 mean_rss_sum_GiB=mean(sum(p['rss_MiB'] for p in l) for l in lists)/1024,
                 major_faults=diffs['major_faults'],matched_intervals=diffs['intervals'],
                 readable_io_intervals=diffs['io_intervals'])
        if role.startswith('gr1_'):
            z['mean_runnable_threads']=mean(sum(p['thread_states'].get('R',0) for p in l) for l in lists)
        if diffs['io_intervals']:
            z['visible_MiB_s']={k:diffs[k]/MIB/elapsed for k in ('read_bytes','write_bytes','rchar','wchar')}
        out['groups'][role] = z
    return out

if __name__=='__main__':
    assert HERE==A/'robocasa_gr1'
    start = time.monotonic()
    self_cpu = time.process_time()
    rows = []
    for i in range(SAMPLES):
        time.sleep(max(0,start+PERIOD*i-time.monotonic()))
        rows.append(snapshot())
    result = dict(start=rows[0]['time'],end=rows[-1]['time'],hz=HZ,cpu_count=os.cpu_count(),
                  affinity=sorted(os.sched_getaffinity(0)),period_s=PERIOD,script_sha256=sha(__file__),
                  inventory_sha256=sha(A/'src/devices19.py'),self_cpu_s=time.process_time()-self_cpu,
                  notes=['NVML power and utilization cover the whole physical GPU, including other contexts.',
                         'Process totals track GPU PID trees plus recorded GR1 workers. Adjacent matching PIDs and birth ticks only.',
                         'RSS double counts shared pages. Process IO may be unavailable. rchar and wchar include cached IO.',
                         'Thread states and runnable counts are instantaneous. CPU usage in logical cores. PSI is wall time.'],
                  summary=summarize(rows),samples=rows)
    dest=HERE/'profile'/('system_'+str(time.time_ns())+'.json')
    write(dest,result,seal=True)
    print(dest)
    print(json.dumps(result['summary'],indent=1))
