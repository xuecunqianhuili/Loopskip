"""Only the supervisor can finalize. Preserve the full waves available at the cut."""
import os,time,json,sys,fcntl,traceback,subprocess as sp
from guard import P,ROOT,read,atomic,now,digest,log
from paths import need
from journal import locked_asset,encode,Journal
from runner import elapsed,D
from report_c import render
def live_gpu_jobs():
    # Only our job paths and private PGIDs. No claims about other users.
    groups={json.loads(x)['pid'] for x in P('logs/children.jsonl').read_text().splitlines() if json.loads(x)['script']=='run_c'}
    active=[]
    for p in P('/proc').glob('[0-9]*'):
        try:
            if p.stat().st_uid!=os.getuid() or os.getpgid(int(p.name)) not in groups:continue
            if (p/'cwd').resolve()!=ROOT:continue
            if (p/'stat').read_text().split()[2]!='Z':active.append(int(p.name))
        except (OSError,ProcessLookupError,PermissionError):pass
    return active
def seal(i,n):
    if n!=2000 or (P('results',i,'episodes.jsonl').is_file() and P('checks',i,'formal.json').exists()):return
    root=P('checkpoints')/i
    sig=read(root/'signature.json')
    need(sig==read(P('checks')/i/'gates.json')['signature'],'signature')
    plan=[json.loads(l) for l in P('plans/episodes.jsonl').read_text().splitlines()]
    with Journal(root,sig,plan).exclusive() as j:
        rows=[];nb=0;pad=0
        for k in range(500):
            c=j.checked(k,root/f'wave-{k:04d}.json')
            nb+=len(c['body']['batches']);pad+=sum(b['padding'] for b in c['body']['batches'])
            rows+= [dict(r,signature=sig,commit_hash=c['sha256']) for r in c['body']['results']]
        dst=P('results',i);dst.mkdir(exist_ok=True)
        locked_asset(dst/'episodes.jsonl',b''.join(encode(r)+b'\n' for r in rows))
        if not P('checks',i,'formal.json').exists():
            fields=['stabilized_state_hash','first_frame_hash']
            if i in ('D0','D1'):fields+=['planning_hashes','actions_hash','steps','terminal','success']
            from guard import B
            history=(B/'results'/sig['base']/'episodes.jsonl').read_text().splitlines()
            diff=[]
            for r,line in zip(rows,history,strict=True):
                y=json.loads(line)
                missing=[k for k in fields if y[k]!=r[k]]
                if missing:diff.append(dict(wave=r['wave'],slot=r['slot'],fields=missing))
            atomic(P('checks',i,'formal.json'),dict(reconstructed=True,utc=now(),rows=2000,batches=nb,pad=pad,hash=digest(dst/'episodes.jsonl'),differences=diff))
def run():
    v=read('STATUS.json')
    need(v['supervisor']['pid']==os.getppid() and read('runtime/permit.json')=={} and ROOT==P.cwd(),'supervisor')
    transfer=P('D3_supplement/transfer.json')
    if transfer.is_file() and read(transfer)['source']==os.getppid() and elapsed()<8400 and not live_gpu_jobs():
        need(read(transfer)['run_id']==D['run_id'] and read(transfer)['source']==v['supervisor']['pid'],'handoff ID')
        v.update(phase='handoff',state='WAITING_RESOURCE',episodes_hour=0,blocking='R08 训练完成，重新检查评测队列实际负载及余量',updated=now(),estimated_group_finish_utc=None,estimated_finish_utc=None)
        atomic('STATUS.json',v);log('status',v)
        return
    ids=['D0','D1','D2','D3']
    before=v['state'];counts={i:4*len(list(P('checkpoints',i).glob('wave-*.json'))) for i in ids}
    v.update(phase='CPU verification',by_config=counts,valid=sum(counts.values()),updated=now(),
             estimated_group_finish_utc=None,estimated_finish_utc=None,remaining_s=max(0,9000-elapsed()))
    atomic('STATUS.json',v)
    s=elapsed();partial={}
    try:
        for _ in range(10):
            if not live_gpu_jobs():break
            time.sleep(.5)
        need(not live_gpu_jobs(),'workers still present')
        for i in ids:
            seal(i,counts[i])
            if counts[i]<2000 and s>=8400:
                from partial_c import archive
                partial[i]=archive(i,counts[i])
        r=sp.run([sys.executable,'-Bu','src/stats_c.py'],timeout=max(1,8970-elapsed()))
        need(r.returncode==0,'aggregate validation')
        from verify_c import verify
        result=verify()
        result['window']=D
        result['original_timebox_status']=read('D3_supplement/first_window/STATUS.json')['state']
        result['supplement_hashes']={str(x):digest(x) for x in sorted(P('D3_supplement').glob('*.py'))}
        if result['all_four']:
            from verify_transition import verify as crosscheck
            independent=crosscheck()
            need(independent['passed'] and independent['checked_current']==8000,'transition proof')
            atomic('checks/transition_validation.json',independent)
            result['independent_transition_sha256']=digest('checks/transition_validation.json')
        if result['replay_drift'] or before=='REPLAY_MISMATCH':
            status='REPLAY_MISMATCH';reason='同配置存在未解释差异'
        elif result['passed'] and result['all_four'] and all(v==2000 for v in counts.values()):
            status='COMPLETE';reason=''
        elif ('R08' in v.get('blocking','') and elapsed()>=8400) or P('runtime/reservation_alarm.json').exists() or before=='BLOCKED_RESOURCE' or (not any(counts.values()) and P('logs/interrupt.jsonl').exists() and not P('logs/workers.jsonl').exists()):
            status='BLOCKED_RESOURCE';reason='R08 预约或资源条件不满足'
        else:status='TIMEBOX_PARTIAL';reason='剩余预算不足以验证完整四组' if elapsed()>=8400 else v.get('blocking','执行中断')
    except Exception as exc:
        traceback.print_exc()
        reason=str(exc)
        status='REPLAY_MISMATCH' if ('proof' in reason or 'pairing' in reason or 'G3' in reason or 'aggregate' in reason) else 'TIMEBOX_PARTIAL'
        result=dict(passed=False,all_four=False,error=reason,trace=traceback.format_exc())
    result.update(partial_archives=partial,outcome=status,stop_elapsed_s=s,verified_utc=now(),active_run_group_pids=live_gpu_jobs(),time_budget_s=9000)
    need(not result['active_run_group_pids'],'GPU group still alive')
    atomic('checks/final_validation.json',result)
    v.update(state=status,blocking=reason,phase='closed',updated=now(),elapsed_s=round(elapsed(),2),remaining_s=round(max(0,9000-elapsed()),1),
        last_progress=read('runtime/progress.json'),episodes_hour=0,completed_group_episodes=result.get('verified_episodes'),
        incomplete_groups=[i for i in ids if counts[i]<2000],permit_revoked=not read('runtime/permit.json'),
        remaining_gpu_s=0,verified_groups=result.get('validated_groups',[]),final_validation='checks/final_validation.json',active_workers=[])
    text=render(v)
    atomic('RETURN.md',text)
    v.update(return_sha256=digest('RETURN.md'),finished=now(),first_window_status='TIMEBOX_PARTIAL',first_window='D3_supplement/first_window/STATUS.json',elapsed_s_combined=round(v['elapsed_s']+read('D3_supplement/first_window/STATUS.json')['elapsed_s'],2))
    atomic('STATUS.json',v);log('status',v)
    print(status,now(),flush=True)
if __name__=='__main__':run()
