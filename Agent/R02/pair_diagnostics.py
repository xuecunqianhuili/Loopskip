"""R02 only. Reconcile native commits, task exports and policy traces by stable LIBERO state.

Run from R02/work after the selected campaign exports:
    python ../pair_diagnostics.py
No model loads, GPU calls, simulator imports or writes into any evaluation campaign.
"""
from __future__ import annotations
import csv,hashlib,json,math,os,sqlite3,sys,time
from collections import Counter,defaultdict
from datetime import datetime,timezone
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from bench_records import native,read,lines

HERE=Path(__file__).resolve().parent
RAW=HERE/'raw'
REFERENCE=HERE.parents[1]/'results/libero/baselines/loopedwam_e_ka4_n2'
SUITES={'libero_spatial':'Spatial','libero_object':'Object','libero_goal':'Goal','libero_10':'Long'}
POLICIES=('A','G6','Joint','JointFull')
COMPARISONS=(('A','G6'),('A','Joint'),('G6','Joint'),('Joint','JointFull'),('A','JointFull'),('G6','JointFull'))
PREFIXES=('main','ext','rescue','jointfull','pair')
STATE_KEYS=('suite','task','init')
SPEC_KEYS=('seed','settling','H','E','N','ema','fixed_noise','thresholds','precision','weights','sources')
FIELDS=('reference_match','reference_sha256','comparison','suite','task','init','initial_state_sha256','left','right','outcome',
    'left_success','right_success','left_steps','right_steps','left_eval_id','right_eval_id',
    'left_eid','right_eid','first_action_step','first_action_max_abs','initial_cmd_max_abs',
    'first_state_step','first_state_max_abs','first_image_step','first_input_state_step',
    'first_video_step','first_gears_step','first_gripper_step','first_grasp_step','first_goal_step',
    'first_object_step','first_object_max_abs','first_batch_step','first_planned_delta',
    'left_first_close','right_first_close','left_first_grasp','right_first_grasp',
    'left_tail_unexecuted','right_tail_unexecuted','left_plan_file','right_plan_file',
    'left_step_file','right_step_file','left_task_json','right_task_json')

def key(j):return tuple(j[k] for k in STATE_KEYS)
def code(state):return '/'.join(map(str,state))
def tag(j):return (j['policy'],*key(j))
def maxdiff(a,b):return float(np.max(np.abs(np.subtract(a,b))))
def arrsha(a):return hashlib.sha256(np.asarray(a,dtype='<f4').tobytes()).hexdigest()
def require(condition,reason):
    if not condition:raise ValueError(reason)

@lru_cache(None)
def official(suite,task):
    row=read(REFERENCE/suite/f'task{task}.json')
    require(row['suite']==suite and row['task']==task and row['seed']==42,'reference identity')
    states={e['episode']:e['initial_state_sha256'] for e in row['episodes']}
    require(sorted(states)==list(range(50)),'incomplete official hash ledger')
    return states

def collect(roots):
    planned=set(); candidates=defaultdict(list);errors=[];sources=[];profile=None
    for root in sorted(roots,key=lambda r:read(r/'plan.json')['start']):
        plan=read(root/'plan.json')
        for job in plan['jobs']:planned.add(tag(job))
        def issue(why,job=None,kind='audit'):
            errors.append(dict(name=root.name,eval_id=plan['eval_id'],job=job,kind=kind,reason=str(why)))
        try:
            plan,db,items,records,fail=native(root)
            require(plan['name']==root.name,'incorrect plan name')
            require(len(plan['jobs'])==len(set(map(tag,plan['jobs']))),'duplicate plan key')
            require(sorted(map(tag,plan['jobs']))==sorted(map(tag,plan['queue'])),'queue differs from plan')
            require((plan['seed'],plan['settling'],plan['H'],plan['E'],plan['N'])==(42,30,8,8,2)
                and plan['ema'] and plan['fixed_noise'] and plan['thresholds']==[.08,.16,.12],'protocol drift')
            config={k:plan[k] for k in SPEC_KEYS}
            if profile is None:profile=config
            require(config==profile,'frozen inference profile mismatch')
            sources.append(dict(name=root.name,eval_id=plan['eval_id'],database=str(db),native_valid=len(records),
                planned=len(plan['jobs']),native_errors=len(fail),done=sum(x['done'] for x in items),
                shards=plan['shards'],cap=plan['batch'],wait=plan['wait_ms']))
            lookup={j['name']:j for j in plan['jobs']}
            for error in fail:issue(error['failure_reason'],lookup.get(error['task_name']),'native')
            if not (root/'episodes.jsonl').is_file():
                if records:issue('no checked export for completed rows')
                continue
            episodes=lines(root/'episodes.jsonl')
            exported={x['eid']:x for x in episodes}
            require(len(exported)==len(episodes),'duplicate exported episode IDs')
            if set(exported)-{r['eid'] for r in records.values()}:issue('export row without native commit')
            for i,r in sorted(records.items()):
                j=plan['queue'][i]
                try:
                    e=exported[r['eid']]
                    require(e['eval_id']==plan['eval_id'] and e['sid']==r['sid'] and all(e[k]==v for k,v in j.items()),'export identity')
                    m=r['metrics']
                    require(e['steps']==r['steps'] and all(e[k]==m[k] for k in ('success','initial_state_sha256','action_sha256')),'export result')
                    e['reference_sha256']=official(j['suite'],j['task'])[j['init']]
                    e['reference_match']=e['reference_sha256']==e['initial_state_sha256']
                    require(Path(e['db']).resolve()==db,'wrong database')
                    for field,suffix in [('step_file','.steps.jsonl'),('plan_file','.plans.jsonl')]:
                        require(Path(e[field]).resolve()==root/'traces'/(r['eid']+suffix),'trace file mismatch')
                    require(Path(e['task_json']).resolve()==root/'tasks'/(j['name']+'.json'),'task file mismatch')
                    candidates[tag(j)].append(e)
                except Exception as exc:issue(repr(exc),j)
        except Exception as exc:issue(repr(exc))
    keep={};duplicate=[]
    for label,records in candidates.items():
        if len(records)>1:
            ids=[e['eval_id'] for e in records]
            conflicts=len({(e['success'],e['steps'],e['action_sha256'],e['initial_state_sha256']) for e in records})>1
            duplicate.append(dict(key=label,eval_ids=ids,conflict=conflicts))
            if conflicts:
                errors.append(dict(name='dedup',eval_id=','.join(ids),kind='audit',reason='conflicting repeated result',job=records[0]))
                continue
        keep[label]=records[0]
    return keep,planned,errors,sources,duplicate

def verify(e):
    task=read(Path(e['task_json']))
    require(all(task[k]==e[k] for k in ('name','eid','eval_id','policy','steps','initial_state_sha256','success')),'task export mismatch')
    steps=lines(Path(e['step_file']));plans=lines(Path(e['plan_file']))
    require(len(steps)==e['steps'] and [r['physical_step'] for r in plans]==list(range(0,len(steps),8)),'replanning mismatch')
    require(arrsha([r['action'] for r in steps])==e['action_sha256'],'command hash')
    require(plans[0]['contact_delta']==0 and len({x['noise_sha256'] for x in plans})==1,'reset/noise')
    con=sqlite3.connect(Path(e['db']).as_uri()+'?mode=ro',uri=True,timeout=30)
    try:
        rows=con.execute('select step_id,fields from step_rows where sid=? and eid=? order by step_id',(e['sid'],e['eid']))
        for i,(r,(k,fields)) in enumerate(zip(steps,rows,strict=True)):
            recorded=json.loads(fields)
            require(k==i==r['i'] and r['initial']==e['initial_state_sha256'],'physical-step metadata')
            require(recorded['state']==r['state'] and recorded['action']==r['action']==plans[i//8]['commands'][i%8],'queue/state mismatch')
            require(recorded['done']==r['done']==(i+1==len(steps) and e['success']),'termination mismatch')
    finally:con.close()
    for p in plans:
        i=p['physical_step']
        require(p['policy']==e['policy'] and p['eid']==e['eid'] and p['name']==e['name'],'wrong session plan')
        require(len(p['action_gears'])==2 and all(set(r['slots'])<=set(p['video_slots']) for r in p['routes']),'route/KV mismatch')
        if i:
            # The transport may serialize state at reduced precision. Compare to client numerical precision.
            require(maxdiff(p['states'],steps[i-1]['state'])<1e-6,'wrong replanning observation')
            expected=math.dist(steps[i-1]['state'][-2:],steps[i-2]['state'][-2:])
            require(abs(p['contact_delta']-expected)<1e-6,'gripper history mismatch')
        raw=np.asarray(p['denormalized'],dtype=np.float32)
        cmd=raw.copy()
        cmd[:,-1]=np.sign(-(2*cmd[:,-1]-1))
        require(cmd.shape==(8,7) and cmd.tolist()==p['commands'],'sign conversion')
    return dict(e=e,task=task,steps=steps,plans=plans)

def first(rows,fn):
    return next((i for i,s in enumerate(rows) if fn(s)),None)

def phase(episode):
    steps=episode['steps']; plans=episode['plans']
    return dict(first_close=first(steps,lambda s:s['action'][-1]>0),
        first_grasp=first(steps,lambda s:any(s['grasp'].values())),
        tail_unexecuted=8*len(plans)-len(steps))

def compare(a,b):
    u,v=a['e'],b['e']
    require(key(u)==key(v) and u['initial_state_sha256']==v['initial_state_sha256'],'paired identity')
    require(a['plans'][0]['states']==b['plans'][0]['states'] and a['plans'][0]['image']==b['plans'][0]['image'],'first input differs')
    outcome={ (True,True):'both_success',(False,True):'rescue',
              (True,False):'new_failure',(False,False):'both_fail'}[u['success'],v['success']]
    row=dict(reference_match=u['reference_match'],reference_sha256=u['reference_sha256'],comparison=u['policy']+'->'+v['policy'],left=u['policy'],right=v['policy'],
             outcome=outcome,initial_state_sha256=u['initial_state_sha256'],**{k:u[k] for k in STATE_KEYS})
    for side,ep in [('left',a),('right',b)]:
        info=ep['e']
        row.update({side+'_'+k:info[k] for k in ('success','steps','eval_id','eid','plan_file','step_file','task_json')})
        row.update({side+'_'+k:value for k,value in phase(ep).items()})
    row['initial_cmd_max_abs']=maxdiff(a['steps'][0]['action'],b['steps'][0]['action'])
    row['first_planned_delta']=maxdiff(a['plans'][0]['commands'],b['plans'][0]['commands'])
    for i,(x,y) in enumerate(zip(a['steps'],b['steps'])):
        for kind,field in [('action','action'),('state','state'),('grasp','grasp'),('goal','goals'),('object','objects')]:
            name='first_'+kind+'_step'
            if name in row or x[field]==y[field]:continue
            row[name]=i
            if kind in ('action','state'):row['first_'+kind+'_max_abs']=maxdiff(x[field],y[field])
            elif kind=='object':
                shared=x[field].keys() & y[field].keys()
                row['first_object_max_abs']=max((maxdiff(x[field][k],y[field][k]) for k in shared),default=None)
        if x['action'][-1]!=y['action'][-1]:row.setdefault('first_gripper_step',i)
    for x,y in zip(a['plans'],b['plans']):
        for kind,field in [('image','image'),('input_state','states'),('video','video_depth'),('gears','action_gears'),('batch','batch')]:
            if x[field]!=y[field]:row.setdefault('first_'+kind+'_step',x['physical_step'])
    return row

def event_changes(steps,fn):
    vals=[fn(s) for s in steps]
    return [i for i in range(1,len(steps)) if vals[i]!=vals[i-1]]

def clip(changes,n=3):
    return changes if len(changes)<=2*n else changes[:n]+changes[-n:]

def capture(ep,i):
    steps=ep['steps'];plans=ep['plans']
    if not (0<=i<len(steps)):return None
    s=steps[i]; p=plans[i//8]
    return dict(i=i,plan=p['physical_step'],offset=i%8,video=p['video_depth'],gears=p['action_gears'],
        cmd=s['action'],grip_raw=p['denormalized'][i%8][-1],state=s['state'],
        grasp=[k for k,v in s['grasp'].items() if v],goals=s['goals'],objects=s['objects'])

def describe(ep,emphasis):
    steps=ep['steps']; plans=ep['plans']; task=ep['task']
    initial=task.get('initial_objects',{})
    goals=task.get('goal_specs',[])
    targets={x for pred in goals for x in pred[1:]} | set(task.get('objects_of_interest',[]))
    grip=event_changes(steps,lambda x:x['action'][-1])
    grasp=event_changes(steps,lambda x:x['grasp'])
    goal=event_changes(steps,lambda x:x['goals'])
    pos={}
    for k,xyz in initial.items():
        track=[(s['i'],s['objects'][k]) for s in steps if k in s['objects']]
        if not track:continue
        highest,peak=max(track,key=lambda r:r[1][2])
        seen=[s['i'] for s in steps if s['grasp'].get(k)]
        if k not in targets and not seen:continue
        pos[k]=dict(initial=xyz,final=track[-1][1],peak_z_step=highest,lift=peak[2]-xyz[2],
                    max_displacement=max(math.dist(z,xyz) for _,z in track),
                    first_contact=seen[0] if seen else None,last_contact=seen[-1] if seen else None,
                    bilateral_contact_steps=len(seen))
    achieved=[]
    for j,spec in enumerate(goals):
        vals=[s['i'] for s in steps if j<len(s['goals']) and s['goals'][j] is True]
        achieved.append(dict(predicate=spec,first=vals[0] if vals else None,last=vals[-1] if vals else None,
            true_steps=len(vals),end=steps[-1]['goals'][j] if j<len(steps[-1]['goals']) else None))
    focus={0,len(steps)-1,plans[-1]['physical_step']}
    for indices in (grip,grasp,goal,emphasis):
        for i in clip(sorted(indices),2):
            focus.update([i-1,i,i+1,(i//8)*8])
    final=plans[-1]
    return dict(**ep['e'],**phase(ep),gripper_switch_steps=grip,grasp_switch_steps=grasp,
        goal_switch_steps=goal,goal_details=achieved,object_summary=pos,
        capture_errors=task.get('capture_errors',[]),first_image_sha256=plans[0]['image'],
        first_observation=plans[0]['states'],first_denoise=plans[0]['routes'],
        tail_plan=dict(step=final['physical_step'],executed=len(steps)-final['physical_step'],
            remaining_commands=final['commands'][len(steps)-final['physical_step']:]),
        keyframes=[capture(ep,i) for i in sorted(focus) if 0<=i<len(steps)])

def aggregate(roots):
    keep,planned,errors,sources,duplicates=collect(roots)
    matched=defaultdict(dict);pairs=[];cases=[];allnoise=set()
    states=sorted({k[1:] for k in planned})
    for state in states:
        group={}
        for policy in POLICIES:
            e=keep.get((policy,*state))
            if e is None:continue
            try:
                ep=verify(e)
                allnoise.add(ep['plans'][0]['noise_sha256'])
                group[policy]=ep
                matched[policy][state]=e
            except Exception as exc:
                errors.append(dict(kind='audit',eval_id=e['eval_id'],name=e['name'],job=e,reason=repr(exc)))
        relevant=defaultdict(set)
        contrasts=[]
        for a,b in COMPARISONS:
            if a not in group or b not in group:continue
            row=compare(group[a],group[b])
            pairs.append(row)
            if row['outcome']=='both_success':continue
            contrast=dict(comparison=row['comparison'],outcome=row['outcome'])
            for k,i in row.items():
                if not (k.startswith('first_') and k.endswith('_step')):continue
                contrast[k]=i
                relevant[a].add(i);relevant[b].add(i)
            contrast['first_action_max_abs']=row.get('first_action_max_abs')
            contrast['initial_cmd_max_abs']=row['initial_cmd_max_abs']
            contrasts.append(contrast)
        failed=[p for p,ep in group.items() if not ep['e']['success']]
        if failed:
            cases.append(dict(state=code(state),sha256=next(iter(group.values()))['e']['initial_state_sha256'],
                instruction=next(iter(group.values()))['task']['instruction'],
                failed=failed,missing=[p for p in POLICIES[:3] if p not in group],contrasts=contrasts,
                evidence={p:describe(ep,relevant[p]) for p,ep in group.items()}))
    if len(allnoise)>1:errors.append(dict(kind='audit',reason='Different fixed noise hashes across runs',job=None))
    suite_stats={}
    for p in POLICIES:
        suite_stats[p]={}
        for suite in (*SUITES,'all'):
            use=lambda k: suite=='all' or k[0]==suite
            vals=[r for state,r in matched[p].items() if use(state)]
            missing=[code(k[1:]) for k in sorted(planned) if k[0]==p and use(k[1:]) and k[1:] not in matched[p]]
            issue=[err for err in errors if err['job'] and err['job']['policy']==p and use(key(err['job']))]
            suite_stats[p][suite]=dict(planned=len(vals)+len(missing),valid=len(vals),success=sum(r['success'] for r in vals),
                fail=sum(not r['success'] for r in vals),missing=len(missing),missing_ids=missing,
                native_errors=sum(err['kind']=='native' for err in issue),audit_errors=sum(err['kind']=='audit' for err in issue))
    pair_stats={}
    for a,b in COMPARISONS:
        name=f'{a}->{b}'
        pair_stats[name]={}
        for suite in (*SUITES,'all'):
            use=lambda k:suite=='all' or k[0]==suite
            aa,bb=({k for k in matched[p] if use(k)} for p in (a,b))
            rows=[r for r in pairs if r['comparison']==name and use(key(r))]
            require(len(rows)==len(aa&bb),'pair count mismatch')
            counts=Counter(r['outcome'] for r in rows)
            pair_stats[name][suite]=dict(shared=len(rows),both_success=counts['both_success'],both_fail=counts['both_fail'],
                rescue=counts['rescue'],new_failure=counts['new_failure'],left_only=[code(k) for k in sorted(aa-bb)],
                right_only=[code(k) for k in sorted(bb-aa)],both_unavailable=[code(k) for k in states if use(k) and k not in aa|bb
                    and any((q,*k) in planned for q in (a,b))])
    refdiff={code(state):dict(reference=e['reference_sha256'],r02=e['initial_state_sha256']) for p in matched for state,e in matched[p].items() if not e['reference_match']}
    refstats={f'{p}->{q}':dict(Counter(r['outcome'] for r in pairs if r['comparison']==f'{p}->{q}' and r['reference_match'])) for p,q in COMPARISONS}
    return dict(reference_diffs=refdiff,reference_subset=refstats,as_of=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),sources=sources,
        official=str(REFERENCE),planned_states=len(states),planned_jobs=len(planned),
        valid=sum(map(len,matched.values())),distinct_noise=sorted(allnoise),duplicates=duplicates,
        errors=errors,by_policy=suite_stats,comparisons=pair_stats,
        complete_triplets=len(set(matched['A'])&set(matched['G6'])&set(matched['Joint'])),
        joint_alone_failed=[c['state'] for c in cases if not c['missing'] and
             all(c['evidence'][p]['success'] for p in ('A','G6')) and 'Joint' in c['failed']],
        all_three_failed=[c['state'] for c in cases if all(p in c['failed'] for p in POLICIES[:3])],
        cases=cases),pairs

def render(result):
    out=['# R02 闭环配对核查','',
        f"{result['as_of']}。仅含开发队列。按策略、套件、任务和初态去重，稳定后状态 SHA-256 逐一对照官方 E-Ka4。R02 内配对另核首帧及本体状态。仅计原生提交和导出、动作、物理步完全对应的局。不同时间的快照不累加。",'',
        f"已核对 {result['valid']}/{result['planned_jobs']} 局，完整 A/G6/Joint 三方 {result['complete_triplets']} 组。与 E-Ka4 哈希不一致的初态 {len(result['reference_diffs'])} 个，另见 reference_subset。存在重复键 {len(result['duplicates'])} 个，审计和框架异常共 {len(result['errors'])} 条。缺项按已派计划统计，异常计数含恢复前记录。",'',
        '|策略|套件|有效/计划|成功|失败|缺项|框架异常|审计异常|','|---|---|---:|---:|---:|---:|---:|---:|']
    for pol,tab in result['by_policy'].items():
        for suite,row in tab.items():
            out.append(f"|{pol}|{SUITES.get(suite,'合计')}|{row['valid']}/{row['planned']}|{row['success']}|{row['fail']}|{row['missing']}|{row['native_errors']}|{row['audit_errors']}|")
    out+=['','下表的新增失败表示左侧成功而右侧失败，挽回表示相反方向。仅左和仅右按有效哈希计，具体未配对 ID 见 pairs.json。JointFull 仅用于有条件复验。','',
        '|方向|配对|共成|共败|新增失败|挽回|仅左|仅右|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,tab in result['comparisons'].items():
        r=tab['all']
        out.append(f"|{name.replace('->','→')}|{r['shared']}|{r['both_success']}|{r['both_fail']}|{r['new_failure']}|{r['rescue']}|{len(r['left_only'])}|{len(r['right_only'])}|")
    out+=['','## 失败定位','',
        '步号从 0 开始。状态、物体位置和目标谓词对应动作执行之后。抓取指 robosuite 双指垫接触，不能单独证明物体已抬起。目标列依次给出谓词首次为真的步和末步值。未执行的动作前缀余量在任务提前结束时丢弃。原始同窗命令、物体坐标和夹爪位置见 pairs.json 的 cases。','']
    if not result['cases']:out.append('尚无已验证失败。')
    for case in result['cases']:
        out+=[f"### {case['state']}  {case['instruction']}",'',
              f"失败 {'、'.join(case['failed'])}。三方缺项 {'、'.join(case['missing']) or '无'}。状态哈希 {case['sha256'][:16]}。",'']
        for r in case['contrasts']:
            get=lambda k:r.get('first_'+k+'_step','—')
            out.append(f"- {r['comparison'].replace('->','→')} 首次分叉步为命令 {get('action')}、执行后状态 {get('state')}、图像 {get('image')}、视觉深度 {get('video')}、选挡 {get('gears')}、夹爪命令 {get('gripper')}、双指接触 {get('grasp')}、目标 {get('goal')}。首步命令最大差 {r['initial_cmd_max_abs']:.6g}。")
        for p,v in case['evidence'].items():
            tail=v['tail_plan']
            goals='，'.join(f"{' '.join(g['predicate'])} {g['first']}/{g['end']}" for g in v['goal_details'])
            out.append(f"- {p} {'成功' if v['success'] else '失败'}，{v['steps']} 步。首闭爪 {v['first_close']}，首双指接触 {v['first_grasp']}，夹爪换向 {len(v['gripper_switch_steps'])} 次。末计划起步 {tail['step']}，执行 {tail['executed']}/8。目标 {goals or '缺测'}。")
            for name,d in v['object_summary'].items():
                out.append(f"  - {name} 最大位移 {d['max_displacement']:.4f} m，最高点相对初始 Δz {d['lift']:.4f} m（步 {d['peak_z_step']}），双指接触 {d['bilateral_contact_steps']} 步。")
        out.append('')
    if result['errors']:
        out+=['## 未配齐或异常','']
        for item in result['errors'][:20]:out.append(f"- {item.get('name','—')}，{item.get('reason','—')}")
    return '\n'.join(out)+'\n'

def publish(result,rows):
    dest=RAW/'pair_history'/str(time.time_ns())
    dest.mkdir(parents=True)
    (dest/'pairs.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (dest/'pairs.md').write_text(render(result))
    with (dest/'paired_failures.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader();writer.writerows(rows)
    # Keep the final CSV usable without the server-side archive. After the
    # scheduler closes, publication must be an exact replay of the ledger.
    table=HERE/'paired_failures.csv'
    closed=(HERE/'seal').is_file()
    for target in (table,RAW/'pairs.json',RAW/'pairs.md'):
        data=dest/target.name
        if target.exists() and not target.is_symlink():
            if target==table and target.read_bytes()==data.read_bytes():
                continue
            raise FileExistsError(f'Preserving existing artifact {target}')
        tmp=target.with_name('.'+target.name+'.'+dest.name)
        if closed and target==table:
            if target.exists() and target.read_bytes()!=data.read_bytes():
                raise ValueError('Recomputed pairs differ from sealed CSV')
            tmp.write_bytes(data.read_bytes())
        else:
            tmp.symlink_to(os.path.relpath(data,target.parent))
        tmp.replace(target)
    return dest

def main():
    roots=[p.parent.resolve() for p in (RAW/'bench').glob('*/plan.json') if p.parent.name.startswith(PREFIXES)]
    result,rows=aggregate(roots)
    location=publish(result,rows)
    print(json.dumps(dict(location=str(location),valid=result['valid'],planned=result['planned_jobs'],
          triads=result['complete_triplets'],joint_alone_failed=result['joint_alone_failed'],
          all_three_failed=result['all_three_failed'],errors=len(result['errors']))))

if __name__=='__main__':main()
