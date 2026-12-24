"""Fixed B1 cross-over measurements. All per-layer profilers run after timing, in isolation."""
import argparse, contextlib, csv, fcntl, hashlib, inspect, io, json, os, random, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
from common import OUT, C, digest, read, canonical, OFFICIAL_STATS_SHA
from devices import MAP, env_for, now, require

C3 = OUT.parent / 'R09/weights/C_ep3_merged.pt'
C3_SHA = '97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
ROUTES = 'SCAB'
DEPTH = dict(S=150, C=60, A=36, B=30)
PAIRS = ('CS', 'AC', 'BA', 'AS', 'BS')
RESULTS = OUT / 'results'
PROFILE = OUT / 'review' / 'profiler'
FIELDS = ('wall_ms','vae_event_ms','prefill_event_ms','action_event_ms','denorm_event_ms','model_event_ms',
          'input_host_ms','model_host_ms','output_host_ms')
NROUNDS, WARMUP = 10, 20


def commit(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(data, bytes):
        data = (json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode()
    if path.exists():
        assert path.read_bytes() == data, f'Incompatible B1 record {path}'
        return
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    assert tmp.read_bytes() == data
    os.link(tmp, path)
    tmp.unlink()
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def inputs():
    observations, meta = [], []
    for wave in (0, 62, 248):
        phase = 'repeatA' if wave!=248 else 'repeatB'
        npz = C / f'b1_{wave}.npz'
        source = C / f'repeat/C3_S42/{phase}/wave_{wave:03d}.json'
        rows = read(source)['rows']
        with np.load(npz, allow_pickle=False) as arr:
            pairs = zip(*(arr[k] for k in ('agentview','wrist','states','tasks')), rows, strict=True)
            for slot, (a, w, s, t, row) in enumerate(pairs):
                assert (row['wave'], row['slot']) == (wave, slot)
                assert a.shape == w.shape == (256, 256, 3) and a.dtype == w.dtype == np.uint8
                assert s.shape == (8,) and np.isfinite(s).all() and t
                sha = hashlib.sha256(a.tobytes()+w.tobytes()).hexdigest()
                assert sha == row['first_frame_sha256']
                assert hashlib.sha256(np.asarray(s,dtype='<f8').tobytes()).hexdigest() == row['proprio_sha256'][0]
                observations.append((a,w,s,str(t)))
                meta.append(dict(phase=phase, wave=wave, slot=slot, suite=row['suite'], task_id=row['task_id'],
                                 episode=row['episode'], frame_sha256=sha, task=str(t),
                                 state_sha256=hashlib.sha256(s.tobytes()).hexdigest(), npz=str(npz),
                                 source_sha256=digest(source), npz_sha256=digest(npz)))
    assert len(observations) == 12
    observations, meta = observations[:9]+observations[-1:], meta[:9]+meta[-1:]
    assert len({r['frame_sha256'] for r in meta}) == 10 and len({r['suite'] for r in meta}) == 4
    return observations, meta


def snapshot(g):
    import psutil
    def query(kind, fields):
        cmd = ['nvidia-smi','-i', MAP[g]['visible'], '--query-'+kind+'='+fields, '--format=csv,noheader,nounits']
        return subprocess.check_output(cmd, text=True, timeout=20).strip()
    values = query('gpu','uuid,utilization.gpu,utilization.memory,memory.used,memory.free,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw').split(', ')
    assert values[0] == MAP[g]['visible'] and len(values) == 9
    apps = [s.split(', ',2) for s in query('compute-apps','pid,used_memory,process_name').splitlines()]
    co = [dict(pid=int(pid), used_MiB=mem, process=name) for pid,mem,name in apps if int(pid) != os.getpid()]
    return dict(utc=now(), pid=os.getpid(), gpu=g, cpu_load=list(os.getloadavg()), cpu_util_pct=psutil.cpu_percent(),
                cpu_affinity=sorted(os.sched_getaffinity(0)), other_processes=co,
                exclusive_sample=not co and any(int(p[0]) == os.getpid() for p in apps),
                **dict(zip(('uuid','utilization_pct','memory_util_pct','used_MiB','free_MiB',
                            'sm_MHz','memory_MHz','temp_C','power_W'), values, strict=True)))


def summary(values):
    v = np.asarray(values, dtype=np.float64)
    assert len(v) and np.isfinite(v).all()
    return dict(mean=float(v.mean()), p50=float(np.percentile(v,50)), p95=float(np.percentile(v,95)))


def measure(policy, obs, stamps):
    import torch
    from paths11 import DEFAULT_PROMPT
    from adapter.eval_libero import to_libero_actions, format_views
    a, w, s, t = obs
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    x = format_views((a,w))
    args = policy.inputs(x[None], torch.as_tensor(s)[None], [DEFAULT_PROMPT.format(task=t)])
    t1 = time.perf_counter_ns()
    pred = policy.plan(args, stamps)
    t2 = time.perf_counter_ns()
    cmd = to_libero_actions(pred[0].cpu().numpy())
    torch.cuda.synchronize()
    t3 = time.perf_counter_ns()
    assert cmd.shape == (8,7) and np.isfinite(cmd).all()
    from paths11 import PLANS
    plan = PLANS[policy.route]
    assert [s for s,_ in policy.calls] == plan['slots']*plan['N']
    times = [stamps[i].elapsed_time(stamps[j]) for i,j in ((0,1),(1,2),(2,3),(3,4),(0,4))]
    return dict(zip(FIELDS, ((t3-t0)*1e-6,*times,(t1-t0)*1e-6,(t2-t1)*1e-6,(t3-t2)*1e-6), strict=True),
                cmd_sha256=hashlib.sha256(cmd.tobytes()).hexdigest(), t0_ns=t0, t3_ns=t3,
                action_blocks=len(policy.calls), calls_sha256=canonical(policy.calls))


def order(index):
    return ROUTES if index % 2 == 0 else ROUTES[::-1]


def one_round(index, obs, sig, policy, stamps, g):
    import torch
    rows, telemetry = [], {}
    for route in order(index):
        policy.set_route(route)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        window = telemetry[route] = dict(before=snapshot(g))
        for i, item in enumerate(obs):
            rows.append(dict(route=route, index=i, round=index+1, **measure(policy,item,stamps)))
        window.update(after=snapshot(g), peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                      peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
        print(now(), 'B1', index+1, route, round(mean(d['wall_ms'] for d in rows[-10:]),3), 'ms', flush=True)
    return dict(signature=sig, round=index+1, order=order(index), measurements=rows,
                telemetry=telemetry, pid=os.getpid(), rows_sha256=canonical(rows))


def aggregate(rounds, sig):
    assert len(rounds) == NROUNDS
    rows, rounds_paired, strata, outputs = [], [], defaultdict(list), {}
    for index,r in enumerate(rounds):
        assert (r['signature'],r['order'],r['round']) == (sig,order(index),index+1)
        samples = r['measurements']
        check = [(route,i,index+1) for route in order(index) for i in range(10)]
        assert r['rows_sha256'] == canonical(samples)
        assert [(d['route'],d['index'],d['round']) for d in samples] == check
        for d in samples:
            assert all(np.isfinite(d[k]) and d[k] >= 0 for k in FIELDS)
            assert d['action_blocks']==DEPTH[d['route']]
            assert d['wall_ms'] == (d['t3_ns']-d['t0_ns'])*1e-6
            assert abs(d['wall_ms']-sum(d[k] for k in FIELDS[-3:])) < 1e-6
            ident = (d['route'],d['index'])
            assert outputs.setdefault(ident,d['cmd_sha256']) == d['cmd_sha256'], ident
            window = r['telemetry'][d['route']]
            shared = not all(window[k]['exclusive_sample'] for k in ('before','after'))
            strata['shared' if shared else 'exclusive_sample'].append(d)
        m = {k:mean(d['wall_ms'] for d in samples if d['route'] == k) for k in ROUTES}
        rounds_paired.append(dict(round=index+1, order=order(index), mean_wall_ms=m,
                                  delta_ms={x+'-'+y:m[x]-m[y] for x,y in PAIRS}, A_to_B_saved_ms=m['A']-m['B'],
                                  A_to_B_saved_pct=100*(1-m['B']/m['A'])))
        rows.extend(samples)
    by_route = {route:[x for x in rows if x['route']==route] for route in ROUTES}
    stats = {route:{k:summary([d[k] for d in samples]) for k in FIELDS} for route,samples in by_route.items()}
    wall = {r:s['wall_ms']['mean'] for r,s in stats.items()}
    for r,s in stats.items():
        s.update(n=len(by_route[r]), speedup_vs_S=wall['S']/wall[r], action_blocks=DEPTH[r],
                 peak_allocated_GiB=max(x['telemetry'][r]['peak_allocated_GiB'] for x in rounds),
                 peak_reserved_GiB=max(x['telemetry'][r]['peak_reserved_GiB'] for x in rounds))
    strat = {k:{r:dict(n=len(v),wall_ms=summary([d['wall_ms'] for d in v])) for r in ROUTES
                if (v:=[d for d in subset if d['route']==r])} for k,subset in strata.items()}
    comparisons = {}
    for x,y in PAIRS:
        delta = [a['wall_ms']-b['wall_ms'] for a,b in zip(by_route[x],by_route[y],strict=True)]
        comparisons[x+'-'+y] = dict(delta_ms=summary(delta), faster_rounds=sum(r['delta_ms'][x+'-'+y]<0 for r in rounds_paired),
                                    x_faster_inputs=sum(d<0 for d in delta))
    return dict(routes=stats, shared='shared' in strata, strata=strat, paired_rounds=rounds_paired, paired=comparisons,
                A_to_B_saved_ms=wall['A']-wall['B'], A_to_B_saved_pct=100*(1-wall['B']/wall['A']))


def write_csv(path, records):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    commit(path, f.getvalue().encode())


@contextlib.contextmanager
def audit_hooks(policy):
    from unittest.mock import patch
    import torch
    import paths11
    from loopedwam.models import elastic
    from loopedwam.data import text
    counts = Counter()
    layers = []
    def wrapped(owner,name,label):
        original = getattr(owner,name)
        def audited(*args, **kwargs):
            counts[label] += 1
            block = label == 'action_block'
            if block:
                beg,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                layers.append((args[1],args[2],beg,end))
            with torch.profiler.record_function('R11/'+label):
                if block: beg.record()
                result = original(*args, **kwargs)
                if block: end.record()
            return result
        return patch.object(owner,name,audited)
    with contextlib.ExitStack() as stack:
        for obj,name,label in (
            (policy,'inputs','inputs'), (policy,'prefill','prefill'), (policy,'act','act'),
            (policy.net.parent,'encode_image','vae'), (policy.net.parent.mot,'prefill_video_cache_tensor','visual_once'),
            (type(policy.text),'__call__','cached_text_lookup'), (text,'read_text','text_read_miss'),
            (text,'encode_prompts','text_encoding'), (elastic,'cache_text_kv','action_text_kv'),
            (paths11,'velocity','velocity'), (elastic,'_block','action_block'),
        ):
            stack.enter_context(wrapped(obj,name,label))
        yield counts,layers


def profile_metrics(trace, layers):
    """Associate CUDA activities to CPU zones by correlation IDs and same-thread containment."""
    import bisect
    events = json.loads(trace)['traceEvents']
    active = [e for e in events if e.get('ph')=='X' and 'dur' in e]
    zones = defaultdict(list)
    def span(e):
        return e['ts'], e['ts']+e['dur']
    for e in active:
        if e.get('cat') == 'user_annotation' and e['name'].startswith('R11/'):
            zones[e['name'][4:]].append((e['tid'],*span(e)))
    blocks = sorted(zones['action_block'],key=lambda x:x[1])
    assert len(blocks)==len(layers)
    starts = [e[1] for e in blocks]
    parents = {}
    def scope(e):
        lo,hi=span(e)
        i = bisect.bisect_right(starts,lo)-1
        if i>=0 and blocks[i][0]==e['tid'] and hi<=blocks[i][2]+.01:
            return 'action_block', i
        for name in ('velocity','act','visual_once','vae','prefill','inputs','request'):
            if any(t==e['tid'] and a<=lo and b+.01>=hi for t,a,b in zones[name]):
                return name,None
        return 'outside',None
    def inside(e):
        return e.get('cat') in ('cuda_runtime','cuda_driver')
    cpu = defaultdict(lambda: [0,0.])
    kernels = defaultdict(lambda: [0,0.])
    copies = defaultdict(lambda: [0,0.,0])
    syncs = defaultdict(lambda: [0,0.])
    block_cuda_us = [0.]*len(blocks)
    for e in active:
        name = e['name']
        if inside(e):
            section,i = scope(e)
            corr = e.get('args',{}).get('correlation')
            if corr is not None: parents[corr] = (section,i)
            if 'synchronize' in name.lower():
                agg = syncs[section+'/'+name]
                agg[0]+=1; agg[1]+=e['dur']/1e3
        if inside(e) or name in ('aten::to','aten::_to_copy','aten::copy_','aten::item','aten::_local_scalar_dense'):
            agg = cpu[name]
            agg[0]+=1; agg[1]+=e['dur']/1e3
    for e in active:
        args = e.get('args',{})
        section,i = parents.get(args.get('correlation'),('unattributed',None))
        if e.get('cat') == 'kernel':
            agg=kernels[section]
            agg[0]+=1; agg[1]+=e['dur']/1e3
            if i is not None: block_cuda_us[i]+=e['dur']
        elif e.get('cat') == 'gpu_memcpy':
            agg=copies[section+'/'+e['name']]
            agg[0]+=1; agg[1]+=e['dur']/1e3; agg[2]+=int(args.get('bytes',0))
    details=[]
    for i,(physical,slot,beg,end) in enumerate(layers):
        details.append(dict(call=i+1,physical=physical,slot=slot,span_event_ms=beg.elapsed_time(end),
                            host_span_ms=(blocks[i][2]-blocks[i][1])/1e3,
                            kernels_ms=block_cuda_us[i]/1e3 if 'action_block' in kernels else None))
    return dict(cpu_inclusive_count_ms=dict(cpu), gpu_kernel_count_ms=dict(kernels),
                device_copy_count_ms_bytes=dict(copies), synchronization_count_ms=dict(syncs),
                host_inclusive_ms={name:sum(y-x for _,x,y in vals)/1e3 for name,vals in zones.items()},
                blocks=details, cupti_kernel_records=sum(v[0] for v in kernels.values()))


def profile(policy, route, observation, signature, expected):
    import torch, gzip
    filename = PROFILE / f'{route}.json'
    if filename.exists():
        entry=read(filename)
        assert entry['signature']==signature and digest(entry['trace'])==entry['trace_sha256']
        return entry
    print(now(),'profiling',route,flush=True)
    policy.set_route(route)
    stamps = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    assert measure(policy, observation, stamps)['cmd_sha256'] == expected
    with audit_hooks(policy) as (counts,layers):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            with torch.profiler.record_function('R11/request'):
                output = measure(policy,observation,stamps)
    assert output['cmd_sha256']==expected
    assert len(layers)==DEPTH[route] and counts['visual_once']==counts['vae']==1
    assert [(a,b) for a,b,_,_ in layers] == [(p,s) for s,p in policy.calls]
    tmp = OUT / 'tmp' / f'{route}_{os.getpid()}.trace.json'
    prof.export_chrome_trace(str(tmp))
    raw = tmp.read_bytes()
    result = profile_metrics(raw,layers)
    trace=PROFILE / (route+'.trace.'+hashlib.sha256(raw).hexdigest()[:16]+'.json.gz')
    commit(trace,gzip.compress(raw,compresslevel=2,mtime=0))
    tmp.unlink()
    result.update(route=route,signature=signature,trace=str(trace),trace_sha256=digest(trace),profiler_source_sha256=digest(Path(__file__)),
                  calls=dict(counts),sample_index=0,output=output)
    commit(filename,result)
    return result


def report(bench, profiles):
    r=bench['routes']
    wall={k:v['wall_ms']['mean'] for k,v in r.items()}
    act={k:v['action_event_ms']['mean'] for k,v in r.items()}
    mode='共享' if bench['shared'] else '采样时未见其他计算进程'
    text=['# 单请求性能审计', '',
          f"C3，动作噪声 42，物理卡 {bench['gpu']}（{mode}）。每路预热 20 次，交错测量 10 轮，每轮同序 10 个观测。"
          '端到端从双相机缩放前计至同步取回物理动作并转换夹爪后。模型内分段用同流 CUDA Event，含调度空隙和共享等待，不能当作纯内核执行时间。',
          '', '| 路径 | 墙钟均值 / p95 ms | VAE ms | 视觉及条件 ms | 动作 ms | 反归一化 ms | S 同场倍速 | 线性估计 ms | 实测减估计 ms |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for route in ROUTES:
        m=r[route]
        approx=wall['S']-act['S']+act['S']*DEPTH[route]/DEPTH['S']
        text.append(f"| {route} | {wall[route]:.2f} / {m['wall_ms']['p95']:.2f} | {m['vae_event_ms']['mean']:.2f} | "
                    f"{m['prefill_event_ms']['mean']:.2f} | {act[route]:.2f} | {m['denorm_event_ms']['mean']:.3f} | "
                    f"{m['speedup_vs_S']:.3f} | {approx:.2f} | {wall[route]-approx:+.2f} |")
    text += ['',f"实测 S 比预估 373 ms 相差 {wall['S']-373:+.2f} ms，动作段占其墙钟均值 {100*act['S']/wall['S']:.1f}%。"
             '线性估计保持 S 的非动作耗时，按动作块次数缩放动作段。每个去噪步的时间嵌入、动作编解码、调度以及每次规划的固定预处理、视觉和数据传输不会全部随块数变化。'
             '逐层 CPU 发射和并发负载也会影响实测。', '',
             f"A 到 B 仅减少 6 次动作块调用。按 A 动作段线性缩放预计节省 {act['A']/6:.2f} ms，"
             f"实测动作段节省 {act['A']-act['B']:+.2f} ms，端到端节省 {bench['A_to_B_saved_ms']:+.2f} ms"
             f"（{bench['A_to_B_saved_pct']:+.2f}%），B 在 {bench['paired']['B-A']['faster_rounds']}/10 轮更快。"
             f"同场均值{'达到' if bench['A_to_B_saved_pct']>=5 else '未达到'} 5% 工程门槛。"
             '此项比较仅讨论额外跳层。', '',
             '## 独立 profiler 样本','',
             '各路在计时结束后单独采一条相同输入。区间标签与事件会增加 CPU 开销，以下耗时只用于定位。'
             '内核按运行时调用的 correlation ID 归因，累计时间与端到端不可相加。', '',
             '| 路径 | 动作块数 | 动作块主机区间合计 ms | 动作块内核数 / ms | 每块内核 ms | 块内同步次数 | CUDA 发射次数 / CPU ms | 视觉预填充 | 文本命中 / 读盘 / 编码 | H2D / D2H 次数 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,p in profiles.items():
        c=p['calls']
        launch=[v for label,v in p['cpu_inclusive_count_ms'].items() if label.startswith('cudaLaunchKernel')]
        sync=sum(v[0] for label,v in p['synchronization_count_ms'].items() if label.startswith('action_block/'))
        def memcpy(name):
            return sum(v[0] for label,v in p['device_copy_count_ms_bytes'].items() if name in label)
        n,ms = p['gpu_kernel_count_ms'].get('action_block',(0,0))
        kg = f"{n} / {ms:.2f} | {ms/DEPTH[k]:.3f}" if n else "NA | NA"
        text.append(f"| {k} | {c['action_block']} | {p['host_inclusive_ms']['action_block']:.2f} | {kg} | "
                    f"{sync if p['cupti_kernel_records'] else 'NA'} | {sum(v[0] for v in launch)} / {sum(v[1] for v in launch):.2f} | "
                    f"{c['visual_once']} | {c['cached_text_lookup']-c.get('text_read_miss',0)} / {c.get('text_read_miss',0)} / "
                    f"{c.get('text_encoding',0)} | {memcpy('HtoD')} / {memcpy('DtoH')} |")
    text.extend(['', '视觉和文本计数来自实际调用点。每个请求读取已有文本特征，再生成本帧的动作文本 K/V。'
                 '图像、本体、文本及其掩码、固定噪声由主机送入，动作返回主机。每路 JSON 的 device_copy_count_ms_bytes、'
                 'synchronization_count_ms 按执行区间列出传输和同步，blocks 包含每次动作块的物理 ID、原槽、主机区间、事件与内核时长。'
                 '无 CUPTI 归因时仅以事件区间辅助定位。', '',
                 '各轮配对差与显存、频率、利用率和其他进程记录见 [B1 数据](../../results/b1_C3_42.json) 及所列逐轮原件。'])
    commit(PROFILE / '审计.md', ('\n'.join(text)+'\n').encode())


def timing_source_sha256():
    # Historical signature covers acquisition, timing and execution order.
    return canonical({f.__name__:inspect.getsource(f) for f in (inputs,measure,snapshot,one_round,order)})


def observation_content(meta):
    # Per-wave wall times and topology signatures change on a replay.
    return [{k:v for k,v in row.items() if k!='source_sha256'} for row in meta]


def verify_file(path, check_profile=True):
    bench=read(path)
    assert bench['status']=='PASS'
    assert canonical(bench['protocol'])==bench['signature']
    assert bench['protocol']['timing_source_sha256']==timing_source_sha256()
    assert digest(path.with_suffix('.csv')) == bench['csv_sha256']
    for p,sha in bench['warmup_files'].items():
        assert digest(p)==sha
        warm=read(p)
        assert warm['signature']==bench['signature']
        assert all(len(warm['routes'][r])==WARMUP for r in ROUTES)
    for p,sha in bench['round_files'].items():
        assert digest(p)==sha
    rebuilt=aggregate([read(p) for p in bench['round_files']],bench['signature'])
    for k,v in rebuilt.items(): assert v==bench[k],k
    if check_profile and bench['weight']=='C3' and bench['seed']==42:
        for route in ROUTES:
            entry=read(PROFILE/f'{route}.json')
            assert entry['signature']==bench['signature'] and digest(entry['trace'])==entry['trace_sha256']
            assert len(entry['blocks'])==DEPTH[route]
        assert (PROFILE / '审计.md').exists()
    return bench


def main(a):
    import protocol11
    m=protocol11.verified()
    if a.seed==43: protocol11.locked(protocol11.SEL)
    obs, meta=inputs()
    model=protocol11.model_path(a.weight)
    if a.model: assert Path(a.model).resolve()==model.resolve()
    gate=read(C/f'gates_{a.weight}.json')
    assert gate['status']==gate['G1']==gate['G2']=='PASS'
    assert digest(OUT/'src/paths11.py')==gate['paths_sha256']
    assert gate['sha256']==digest(model)
    assert (m['timing']['warmup'],m['timing']['rounds'],m['timing']['each'])==(WARMUP,NROUNDS,len(obs))
    if a.weight=='C3': assert gate['sha256']==C3_SHA
    g=a.gpu
    label=f'{a.weight}_{a.seed}'
    target=RESULTS/f'b1_{label}.json'
    baseline=RESULTS/'b1_C3_42.json'
    if label!='C3_42':
        ref=read(baseline)
        assert ref['status']=='PASS' and ref['gpu']==g and ref['uuid']==MAP[g]['visible']
        assert observation_content(ref['protocol']['observations'])==observation_content(meta)
    protocol=dict(weight=a.weight,seed=a.seed,gpu=g,uuid=MAP[g]['visible'],model=str(model),
                  model_sha256=gate['sha256'],manifest_sha256=digest(protocol11.MAN),
                  protocol_sha256=m['protocol_sha256'],paths=m['paths'],noise_sha256=m['noise'][str(a.seed)],
                  input_stats=OFFICIAL_STATS_SHA,observations=meta,warmup_per_path=WARMUP,
                  rounds=NROUNDS,sequence=[order(i) for i in range(NROUNDS)],batch=1,cuda_graph=False,
                  precision='FP32 weights, BF16 autocast',timing_source_sha256=timing_source_sha256(),
                  boundaries='Synchronized wall, resize two RGB views to sign(1-2g) CPU output including CPU Gaussian and transfers',
                  units='ms',events='Same-stream device spans, no intermediate host barriers',
                  host='input/model/output are unbarriered host intervals, only the total wall is synchronized')
    sig=canonical(protocol)
    folder=OUT/'recordings/b1'/label
    round_paths=[folder/f'round_{i+1:02d}.json' for i in range(NROUNDS)]
    do_profile=label=='C3_42'
    if (OUT/'review/eight_gpu/results/b1_C3_42.json').exists():
        from audit_b1_11 import audit_reuse
        ref=verify_file(baseline)
        audit_reuse(ref)
        assert observation_content(ref['protocol']['observations'])==observation_content(meta)
        if do_profile:
            # The original JSON and profiler traces keep all original signatures.
            old=ref['protocol']
            for key in protocol.keys()-{'manifest_sha256','protocol_sha256','observations'}:
                assert protocol[key]==old[key], key
            print(now(),'retained physical GPU 0 B1 after input and archive verification',baseline)
            return
    if target.exists() and (not do_profile or (PROFILE/'审计.md').exists()):
        done=verify_file(target)
        assert done['signature']==sig
        print(now(),'verified B1',target)
        return
    if g not in protocol11.eligible(): raise SystemExit(75)
    import torch
    from paths11 import Resident,PLANS
    for r in ROUTES:
        assert dict(**PLANS[r],action_blocks=DEPTH[r])==m['paths'][r]
    assert not torch.cuda.is_initialized()
    require(g)
    assert torch.cuda.device_count()==1
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    policy=Resident(a.weight,model,noise_seed=a.seed)
    assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    assert all(p.dtype==torch.float32 for p in policy.net.parameters())
    stamps=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    if not all(p.exists() for p in round_paths):
        warm=dict(pid=os.getpid(),signature=sig,start=now(),routes={})
        for r in ROUTES:
            print(now(),'warmup',r,flush=True)
            policy.set_route(r)
            warm['routes'][r]=[measure(policy, obs[j%len(obs)], stamps) for j in range(WARMUP)]
        warm['end']=now()
        commit(folder/f"warmup_{os.getpid()}.json",warm)
    for i,p in enumerate(round_paths):
        if not p.exists():
            commit(p,one_round(i,obs,sig,policy,stamps,g))
        assert read(p)['signature']==sig
    rounds=[read(p) for p in round_paths]
    result=aggregate(rounds,sig)
    raw=target.with_suffix('.csv')
    write_csv(raw,[e for x in rounds for e in x['measurements']])
    warmup={str(q):digest(q) for q in sorted(folder.glob('warmup_*.json'))}
    assert {str(folder/f"warmup_{x['pid']}.json") for x in rounds} <= warmup.keys()
    result.update(signature=sig,protocol=protocol,round_files={str(p):digest(p) for p in round_paths},
                  csv_sha256=digest(raw),warmup_files=warmup,weight=a.weight,seed=a.seed,gpu=g,
                  uuid=MAP[g]['visible'],status='PASS')
    commit(target,result)
    print(now(),'B1 completed',label,{r:result['routes'][r]['wall_ms'] for r in ROUTES},flush=True)
    if do_profile:
        expected={d['route']:d['cmd_sha256'] for d in rounds[0]['measurements'] if d['index']==0}
        profiles={r:profile(policy,r,obs[0],sig,expected[r]) for r in ROUTES}
        report(result,profiles)
    verify_file(target)
    print(now(),'verified',target,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weight',choices=['C3','M1'],required=True)
    parser.add_argument('--seed',type=int,choices=(42,43),required=True)
    parser.add_argument('--gpu',type=int,choices=(0,),required=True)
    parser.add_argument('--model')
    args=parser.parse_args()
    os.environ.update(env_for([args.gpu]))
    with (OUT/'runtime/timing11.lock').open('a+') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(args)
