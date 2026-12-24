"""Independent CPU-only replay of paired B1 samples and physical block traces."""
import csv, bisect, gzip
from collections import Counter
import json
import math
from statistics import fmean
import sys
from pathlib import Path
from common import OUT, read, digest, canonical, save


ARCHIVE=OUT/'review/eight_gpu'


def locked_manifest(root):
    file=root/'plans/manifest.json'
    assert file.with_suffix('.sha256').read_text().split()==[digest(file),file.name]
    cfg=read(file)
    assert cfg['protocol_sha256']==canonical(cfg['protocol'])
    assert cfg['topology_sha256']==canonical(cfg['protocol']['topology'])
    return cfg


def replay_inputs(root, manifest, observation_list, check_origin):
    import numpy as np
    from hashlib import sha256
    ck=root/'checks'
    gate=read(ck/'G3_C3_S42.json')
    assert gate['status']=='PASS' and gate['differences']==0
    assert gate['spec']['protocol_sha256']==manifest['protocol_sha256']
    repeat=ck/'repeat_C3_S42.json'
    assert gate['repeat_sha256']==digest(repeat)
    commits={x['wave']:x['files'] for x in read(repeat)['waves']}
    keys=[]
    for wave,phase,slots in [(0,'repeatA',range(4)),(62,'repeatA',range(4)),(248,'repeatB',(0,3))]:
        source=ck/f'repeat/C3_S42/{phase}/wave_{wave:03d}.json'
        npz=ck/f'b1_{wave}.npz'
        fhash=digest(source)
        assert fhash in commits[wave]
        data=read(source)
        recorded=data.pop('entry_sha256')
        assert canonical(data)==recorded and canonical(data['rows'])==data['sha256']
        with np.load(npz,allow_pickle=False) as z:
            for slot in slots:
                o=observation_list[len(keys)]
                row=data['rows'][slot]
                if check_origin: assert o['source_sha256']==fhash
                assert o['npz']==str(OUT/f'checks/b1_{wave}.npz') and o['npz_sha256']==digest(npz)
                assert o['phase']==phase and o['wave']==wave and o['slot']==slot
                assert all(row[key]==o[key] for key in ('wave','slot','suite','task_id','episode'))
                assert o['task']==str(z['tasks'][slot])
                assert row['protocol_sha256']==manifest['protocol_sha256'] and row['model_sha256']==manifest['C3_sha256']
                frame=sha256(z['agentview'][slot].tobytes()+z['wrist'][slot].tobytes()).hexdigest()
                state=sha256(z['states'][slot].astype('<f8',copy=False).tobytes()).hexdigest()
                assert frame==o['frame_sha256']==row['first_frame_sha256']
                assert state==o['state_sha256']==row['proprio_sha256'][0]
                keys.append(dict(wave=wave,slot=slot,frame=frame,state=state,task=o['task'],source=fhash))
    assert len(keys)==len(observation_list)==10
    return keys


def audit_reuse(b,archive_only=False):
    import ast
    protocol=b['protocol']
    assert b['weight']=='C3' and b['seed']==42 and b['gpu']==0
    assert protocol['uuid']==b['uuid']
    old=locked_manifest(ARCHIVE)
    assert digest(ARCHIVE/'plans/manifest.json')==protocol['manifest_sha256']==read(OUT/'checks/change_request.json')['old_manifest']
    assert old['protocol_sha256']==protocol['protocol_sha256']
    assert old['C3_sha256']==protocol['model_sha256']==read(OUT/'checks/gates_C3.json')['sha256']
    assert old['protocol']['topology'][0]['uuid']==b['uuid']
    assert old['noise']['42']==protocol['noise_sha256']
    assert old['paths']==protocol['paths']
    origin=ARCHIVE/'src/timing11.py'
    text=origin.read_text().splitlines(keepends=True)
    functions={f.name:''.join(text[f.lineno-1:f.end_lineno]) for f in ast.parse(''.join(text)).body
               if isinstance(f,ast.FunctionDef) and f.name in ('inputs','measure','snapshot','one_round','order')}
    assert len(functions)==5 and canonical(functions)==protocol['timing_source_sha256']
    files=[OUT/f'results/b1_C3_42.{extension}' for extension in ('json','csv')]
    files.extend((OUT/'recordings/b1/C3_42').glob('*.json'))
    for k in 'SCAB':
        prof=OUT/f'review/profiler/{k}.json'
        assert read(prof)['profiler_source_sha256']==digest(origin)
        files.extend([prof,Path(read(prof)['trace'])])
    evidence={str(f.relative_to(OUT)):digest(f) for f in files}
    assert all(digest(ARCHIVE/name)==sha for name,sha in evidence.items())
    assert evidence['results/b1_C3_42.json']==read(ARCHIVE/'review/b1_C3_42_audit.json')['source_sha256']
    obs=protocol['observations']
    before=replay_inputs(ARCHIVE,old,obs,True)
    receipt=dict(original_manifest=protocol['manifest_sha256'],gpu=0,uuid=b['uuid'],verified_files=evidence,
                 archived_source=str(ARCHIVE),archived_observations=before,signature=b['signature'])
    if archive_only:
        receipt.update(status='ARCHIVE_PASS',current_inputs_checked=False)
        save(OUT/'review/b1_C3_42_archive.json',receipt)
        return receipt
    current=locked_manifest(OUT)
    assert current['prior_manifest']==protocol['manifest_sha256'] and current['excluded_gpus']==[7]
    assert {row['gpu'] for row in current['protocol']['topology']}==set(range(7))
    assert current['protocol']['topology'][0]['uuid']==b['uuid']
    for key in ('noise','paths','C3_sha256'):
        assert old[key]==current[key],key
    for key in ('H','E','env_seed','normalization','stats','gpu_graph','amp','weights','commit','version','dependencies',
                'vae','text','tasks_sha256','visual','action_dim','noise','camera','sdpa','Kv','state_dim','input_hw','sign'):
        assert old['protocol'][key]==current['protocol'][key],key
    for f in ('src/inference.py','src/paths11.py','src/adapter/eval_libero.py'):
        assert old['protocol']['code'][f]==digest(OUT/f)==digest(ARCHIVE/f)==current['protocol']['code'][f]
    after=replay_inputs(OUT,current,obs,False)
    for a,b2 in zip(before,after,strict=True):
        assert all(a[k]==b2[k] for k in ('wave','slot','frame','state','task'))
    receipt.update(status='PASS',current_inputs_checked=True,same_observations=10,current_observations=after,
                   current_manifest=digest(OUT/'plans/manifest.json'),closed_loop_episodes_reused=0)
    save(OUT/'review/b1_C3_42_reuse.json',receipt)
    return receipt


def verify(weight, seed, archive_only=False):
    assert weight in ('C3','M1') and seed in (42,43)
    uid=f'{weight}_{seed}'
    result_path=OUT/f'results/b1_{uid}.json'
    b=read(result_path)
    protocol=b['protocol']
    assert b['status']=='PASS' and b['signature']==canonical(protocol)
    assert weight==b['weight']==protocol['weight'] and seed==b['seed']==protocol['seed']
    assert b['uuid']==protocol['uuid'] and b['gpu']==protocol['gpu']
    assert protocol['batch']==1 and protocol['cuda_graph'] is False
    baseline=read(OUT/'results/b1_C3_42.json')
    archived=uid=='C3_42' and ARCHIVE.exists()
    assert not archive_only or archived
    assert protocol['model_sha256']==read(OUT/f'checks/gates_{weight}.json')['sha256']
    assert protocol['uuid']==baseline['uuid'] and b['gpu']==0
    if ARCHIVE.exists(): audit_reuse(baseline,archive_only)
    if not archived:
        m=locked_manifest(OUT)
        assert protocol['manifest_sha256']==digest(OUT/'plans/manifest.json')
        assert protocol['protocol_sha256']==m['protocol_sha256']
        assert protocol['noise_sha256']==m['noise'][str(seed)]
        assert protocol['paths']==m['paths']
        replay_inputs(OUT,m,protocol['observations'],True)
    for row,base in zip(protocol['observations'],baseline['protocol']['observations'],strict=True):
        assert all(row[k]==v for k,v in base.items() if k!='source_sha256')
    sequence='SCAB'
    a=[0,1,2]+list(range(15,30))
    slots={'S':list(range(30)),'C':list(range(30)),'A':a,'B':[x for x in a if x not in (21,23,25)]}
    phys=[0,1,2]+[3,4,5,6,7,8]*4+[9,10,11]
    traces={k:[(v,phys[v]) for v in slots[k]]*(5 if k=='S' else 2) for k in sequence}
    fields=['wall_ms','vae_event_ms','prefill_event_ms','action_event_ms','denorm_event_ms','model_event_ms',
            'input_host_ms','model_host_ms','output_host_ms']
    samples={k:{f:[] for f in fields} for k in sequence}
    dirs=OUT/f'recordings/b1/{uid}'
    raw=[]
    cmd={}
    peers=False
    diffs=[]
    def close(x,y): assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-9),(x,y)
    def check(x,report):
        y=sorted(x)
        close(fmean(y),report['mean'])
        for p,field in [(0.5,'p50'),(.95,'p95')]:
            f=p*(len(y)-1)
            j=int(f)
            close(y[j]+(y[j+1]-y[j])*(f-j),report[field])
    for path,h in b['warmup_files'].items():
        assert digest(path)==h
        warm=read(path)
        assert warm['signature']==b['signature']
        for k in sequence:
            assert len(warm['routes'][k])>=20
            assert all(d['action_blocks']==len(traces[k]) and d['calls_sha256']==canonical(traces[k]) for d in warm['routes'][k])
    for turn in range(1,11):
        f=dirs/f'round_{turn:02d}.json'
        assert digest(f)==b['round_files'][str(f)]
        r=read(f)
        assert r['signature']==b['signature'] and r['rows_sha256']==canonical(r['measurements'])
        assert str(dirs/f"warmup_{r['pid']}.json") in b['warmup_files']
        order=sequence if turn%2 else sequence[::-1]
        assert turn==r['round'] and r['order']==order and len(r['measurements'])==40
        for k in order:
            for when in ('before','after'):
                x=r['telemetry'][k][when]
                assert x['uuid']==b['uuid'] and x['pid']==r['pid'] and x['gpu']==b['gpu']
                assert len(x['cpu_load'])==3 and x['sm_MHz'] and x['utilization_pct']
                peers=peers or bool(x['other_processes']) or not x['exclusive_sample']
        prev=-1
        for i,d in enumerate(r['measurements']):
            k=order[i//10]
            assert (d['round'],d['route'],d['index'])==(turn,k,i%10)
            assert d['calls_sha256']==canonical(traces[k]) and d['action_blocks']==len(traces[k])
            assert cmd.setdefault((k,i%10),d['cmd_sha256'])==d['cmd_sha256']
            assert prev<d['t0_ns']<d['t3_ns']
            prev=d['t3_ns']
            close((d['t3_ns']-d['t0_ns'])/1e6,d['wall_ms'])
            close(sum(d[f] for f in fields[-3:]),d['wall_ms'])
            for name in fields:
                assert d[name]>=0
                samples[k][name].append(d[name])
            raw.append({name:str(v) for name,v in d.items()})
        pr=b['paired_rounds'][turn-1]
        assert pr['round']==turn and pr['order']==order
        means={k:fmean(samples[k]['wall_ms'][-10:]) for k in sequence}
        for x,y in ('CS','AC','BA','AS','BS'):
            close(means[x]-means[y],pr['delta_ms'][x+'-'+y])
        diffs.append(means['A']-means['B'])
        close(diffs[-1],pr['A_to_B_saved_ms'])
    assert b['shared']==peers and len(raw)==400
    assert digest(result_path.with_suffix('.csv'))==b['csv_sha256']
    with result_path.with_suffix('.csv').open() as fh: assert list(csv.DictReader(fh))==raw
    for k,cols in samples.items():
        assert b['routes'][k]['n']==len(cols['wall_ms'])==100
        for name,values in cols.items(): check(values,b['routes'][k][name])
        close(fmean(samples['S']['wall_ms'])/fmean(cols['wall_ms']),b['routes'][k]['speedup_vs_S'])
    close(fmean(diffs),b['A_to_B_saved_ms'])
    close(100*fmean(diffs)/fmean(samples['A']['wall_ms']),b['A_to_B_saved_pct'])
    for x,y in ('CS','AC','BA','AS','BS'):
        check([a-b for a,b in zip(samples[x]['wall_ms'],samples[y]['wall_ms'],strict=True)],b['paired'][x+'-'+y]['delta_ms'])
    if uid=='C3_42':
        for k in sequence:
            p=read(OUT/f'review/profiler/{k}.json')
            assert digest(p['trace'])==p['trace_sha256'] and p['signature']==b['signature']
            assert p['output']['cmd_sha256']==cmd[(k,0)]
            assert [(z['slot'],z['physical']) for z in p['blocks']]==traces[k]
            assert p['calls']['visual_once']==p['calls']['action_text_kv']==1
            assert p['calls']['action_block']==len(traces[k])
        audit_profile(b)
    result=dict(status='PASS',uid=uid,source_sha256=digest(result_path),script=digest(__file__),
                requests=len(raw),rounds=len(diffs),A_to_B_ms=fmean(diffs),
                wall_ms={k:fmean(v['wall_ms']) for k,v in samples.items()}, shared=peers)
    if archive_only:
        result['status']='ARCHIVE_PASS'
    else:
        save(OUT/f'review/b1_{uid}_audit.json',result)
    return result


def action_kernels(report):
    with gzip.open(report['trace']) as f:
        events=json.load(f)['traceEvents']
    blocks=sorted((e['ts'],e['ts']+e['dur'],e['tid']) for e in events
                  if e.get('cat')=='user_annotation' and e['name']=='R11/action_block')
    starts=[e[0] for e in blocks]
    cpu_op={e['args']['External id']:e['name'] for e in events
            if e.get('cat')=='cpu_op' and 'External id' in e.get('args',{})}
    ids=set()
    for e in events:
        if e.get('cat') not in ('cuda_runtime','cuda_driver') or 'correlation' not in e.get('args',{}): continue
        j=bisect.bisect_right(starts,e['ts'])-1
        if j>=0 and e['tid']==blocks[j][2] and e['ts']+e['dur']<=blocks[j][1]+.01:
            ids.add(e['args']['correlation'])
    count,us=Counter(),Counter()
    for e in events:
        if e.get('cat')=='kernel' and e['args'].get('correlation') in ids:
            op=cpu_op.get(e['args'].get('External id'),'unattributed')
            count[op]+=1
            us[op]+=e['dur']
    n,t=report['gpu_kernel_count_ms']['action_block']
    assert sum(count.values())==n and math.isclose(sum(us.values())/1000,t,rel_tol=1e-9)
    return {k:dict(count=count[k],ms=us[k]/1e3) for k in count}


def audit_profile(b):
    out=OUT/'review/profiler'
    reports={r:read(out/f'{r}.json') for r in 'SCAB'}
    table={k:action_kernels(v) for k,v in reports.items()}
    if (out/'action_kernels.json').exists(): assert read(out/'action_kernels.json')==table
    else: save(out/'action_kernels.json',table)
    t=[v[k] for p in b['round_files'] for v in read(p)['telemetry'].values() for k in ('before','after')]
    peers=[len(x['other_processes']) for x in t]
    sm=[int(x['sm_MHz']) for x in t]
    load=[x['cpu_load'][0] for x in t]
    cpu=[x['cpu_util_pct'] for x in t]
    util=[int(x['utilization_pct']) for x in t]
    rows=['# 单请求内核与调度复核','',
          '复算仅使用这次独立 profiler 已保存的原始 trace。将动作块主机区间中的 CUDA 运行时调用按 correlation ID 对应到内核，再按 External id 对应到 PyTorch 算子。每路使用同一个观测，内核时长是累加值。','',
          '| 路径 | 动作块内核数 | 内核累计 ms | copy_ 次数 / ms | addmm 次数 / ms | 高效注意力次数 / ms |',
          '|---|---:|---:|---:|---:|---:|']
    for k,v in reports.items():
        n,total=v['gpu_kernel_count_ms']['action_block']
        def cell(op):
            x=table[k]['aten::'+op]
            return f"{x['count']} / {x['ms']:.3f}"
        vals=' | '.join(cell(name) for name in ('copy_','addmm','_efficient_attention_forward'))
        rows.append(f"| {k} | {n} | {total:.3f} | {vals} |")
    def moving(key, pos):
        return [sum(v[pos] for name,v in r['device_copy_count_ms_bytes'].items() if key in name) for r in reports.values()]
    def per_path(key, pos):
        values=moving(key,pos)
        assert len(set(values))==1
        return values[0]
    s=b['routes']['S']
    diff=b['routes']['A']['action_event_ms']['mean']-b['routes']['B']['action_event_ms']['mean']
    kt=reports['A']['gpu_kernel_count_ms']['action_block'][1]-reports['B']['gpu_kernel_count_ms']['action_block'][1]
    synct=[r['synchronization_count_ms']['inputs/cudaStreamSynchronize'][1] for r in reports.values()]
    rows.extend(['','## 能解释的耗时','',
        f"S 在正常计时中的动作段为 {s['action_event_ms']['mean']:.2f} ms。独立采样显示每个动作块发起 {sum(x['count'] for x in table['S'].values())/150:.0f} 个内核，其中有 {table['S']['aten::copy_']['count']/150:.0f} 个归到 copy_。"
        '短内核数量多，包含设备内复制或类型转换。主机按顺序发射、框架开销与卡上竞争都可能扩大内核时长与流上事件区间之间的差距。'
        '采样本身增加了 CPU 开销，不能用两次独立测量相减来精确估计调度开销。','',
        f"A 到 B 的动作块内核数减少 {reports['A']['gpu_kernel_count_ms']['action_block'][0]-reports['B']['gpu_kernel_count_ms']['action_block'][0]}，独立样本的内核累计时间少 {kt:.2f} ms。"
        f"正常计时的动作段均值少 {diff:.2f} ms，端到端少 {b['A_to_B_saved_ms']:.2f} ms。"
        f"其余 {b['A_to_B_saved_ms']-diff:.2f} ms 来自动作段之外的计时差异，不宜归于省下的块。100 个配对请求中 B 有 {b['paired']['B-A']['x_faster_inputs']} 个更快。",'',
        f"每路检测到 {per_path('HtoD',0)} 次主机到设备传输，共 {per_path('HtoD',2):,} 字节。输入段 cudaStreamSynchronize 累计 {min(synct):.2f} 至 {max(synct):.2f} ms。"
        f"物理动作返回主机 {per_path('DtoH',0)} 次，共 {per_path('DtoH',2)} 字节。"
        f"VAE 区间有 {per_path('DtoD',0)} 次设备内 Memcpy，共 {per_path('DtoD',2):,} 字节。"
        '未观察到动作块逐层主机往返或逐层同步。算子 copy_ 内核与上述 CUDA Memcpy 分开计数。','',
        f"正常计时期间共 {len(t)} 个路径切换边界的状态样本，同卡其他计算进程 {min(peers)} 至 {max(peers)} 个，SM 频率 {min(sm)} 至 {max(sm)} MHz，"
        f"系统 1 分钟负载 {min(load):.1f} 至 {max(load):.1f}，CPU 利用率 {min(cpu):.1f}% 至 {max(cpu):.1f}%。"
        f"nvidia-smi 在采样点返回 GPU 利用率 {min(util)}% 至 {max(util)}%。"
        '这些采样发生在路径测量窗口外，不能据此推断窗口内的 GPU 占用率或独占状态。','',
        '同场配对结果与分段表见 [单请求性能审计](审计.md)，算子原始归因见 [action_kernels.json](action_kernels.json)。'])
    path=out/'调度复核.md'
    text='\n'.join(rows)+'\n'
    if path.exists(): assert path.read_text()==text
    else:
        tmp=path.with_suffix('.tmp')
        tmp.write_text(text)
        tmp.replace(path)


if __name__=='__main__': print(json.dumps(verify(sys.argv[1],int(sys.argv[2]),'--archive-only' in sys.argv[3:])))
