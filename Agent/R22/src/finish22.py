"""Update the human and machine handoff after both independent pairing passes."""
from common22 import *
import after22 as hand
from datetime import datetime,timezone

def summary_lines(stats):
    block=['## 正式闭环','',
           'Adaptive 和 Shuffle 各完成 24 项 × 50 局，每局跑足 60 次规划和 720 个控制步。R20 和 BS2-42 使用旧版验收记录。工程局不计分。','',
           '| 策略 | 成功 / 总数 | 成功率 | Close | Novel | 39 / 42 / 45 | 调用均值 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    groups=stats['strata']
    main=groups['All']
    for method in ('Adaptive','R20','Shuffle','BS2-42'):
        m=main['methods'][method]
        rates=[groups[k]['methods'][method]['rate'] for k in ('Close','Novel')]
        share=' / '.join(f'{x:.2%}' for x in m['proportions'])
        block.append(f"| {method} | {m['wins']:,} / {m['n']:,} | {m['rate']:.2%} | {rates[0]:.2%} | {rates[1]:.2%} | {share} | {m['mean']:.5f} |")
    block+=['','| Adaptive 相对 | 配对赢 / 输 | 差值（百分点） | 95% 区间（百分点） | 精确 McNemar p |',
            '|---|---:|---:|---:|---:|']
    for method in ('R20','Shuffle','BS2-42'):
        d=main['adaptive_vs'][method]
        lo,hi=d['ci95_pp']
        block.append(f"| {method} | {d['W']} / {d['L']} | {d['delta_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {d['p_exact']:.6g} |")
    c=main['controls']
    gaps=' / '.join(f'{x:.4f}' for x in c['gaps_pp'])
    verdict='符合均值与逐档占比容差。' if c['comparable'] else '超出预设容差，不能把全部差异归因于观测匹配。'
    da,ds=c['distances_to_42']
    block+=['',f"Adaptive 和 Shuffle 的均值各距 42 为 {da:.5f} 和 {ds:.5f}，相互差 {c['mean_gap']:.5f}，逐档相差 {gaps} 个百分点。均值容差为 0.10，逐档容差为 2 个百分点。"+verdict,
            '', '分组看平均调用时，'+ '，'.join(f"{group} 的 Adaptive 为 {groups[group]['methods']['Adaptive']['mean']:.4f}、Shuffle 为 {groups[group]['methods']['Shuffle']['mean']:.4f}" for group in ('Close','Novel'))+'。分组结果只作描述。',
            '',f"已复核 {stats['source']['unique_text_requests']:,} 次独立文本请求，累计 1,728,000 步正式控制。独占 B1 计时入口已保留，本次未做独占计时。",
            '区间按任务分层做 20,000 次配对重采样。详见[分层和逐项统计](results/formal.json)、[配对清单](results/formal_episodes.jsonl)与[双重验签](checks/full_eval.json)。','']
    return block

def close():
    binding=hand.authorize()
    done=read(hand.STATE)
    check(done['stage']=='complete' and hand.guard_reason() is None,'still running')
    receipt=read(hand.RECEIPT)
    stamp=receipt.pop('signature')
    check(stamp==done['signature']==sig(receipt) and receipt['monitor']==sha(hand.__file__),'formal signature')
    check(all(receipt.get(k)==v for k,v in binding.items()) and
          receipt['status']==receipt['publish']==receipt['verify']=='PASS','order or verification')
    check(receipt['groups']==list(hand.GROUPS) and receipt['each']==receipt['paired']==1200
          and receipt['episodes']==2400 and receipt['requests']==144000 and receipt['steps']==1728000,'totals')
    check(all(hand.inventory(g)==receipt['inventory'][g] for g in hand.GROUPS),'changed keys')
    deployment=hand.deploy_check()
    check(deployment==receipt['deployment'] and all(receipt[k]==v for k,v in hand.outputs(deployment).items()),'publication')
    stats=read(hand.SUMMARY)
    s=read('STATUS.json')
    check(s['collection']==binding['collection'] and s['ready_for_eval'] and not s['jobs']
          and s['stage'] in ('formal_done','complete') and s['remaining']==0,'controller status')
    base='state/formal_done-'+stamp+'.md'
    if not Path(base).exists():
        check(s['stage']=='formal_done','missing base')
        put(base,Path('RETURN.md').read_bytes(),True)
    date=datetime.fromtimestamp(done['updated'],timezone.utc).isoformat(timespec='seconds')
    check(stats['source']['unique_text_requests']==receipt['requests'],'cross-episode request count')
    main=stats['strata']['All']
    a=main['methods']['Adaptive']
    d=main['adaptive_vs']['R20']
    msg='READY_FOR_EVAL 已验收，正式 2,400 局已完成并通过配对复验。'
    lines=Path(base).read_text().splitlines()
    lines[2]='**完成**　'+date+'　'+msg
    lines=[v for v in lines if not v.startswith(('**正式评测**','总控 PID','另有 '))]
    verdict=('Adaptive 与 Shuffle 的平均调用均符合容差。' if main['controls']['means_within_limit'] else 'Adaptive 与 Shuffle 的均值比较超出 0.10 次的容差。')
    verdict+=('逐档占比符合容差。' if main['controls']['shares_within_limit'] else '两组逐档占比未通过 2 个百分点的容差检查。')
    lines[3:3]=['', f"**正式主比较**　Adaptive 成功 {a['wins']:,}/1,200（{a['rate']:.2%}），相对 R20 为 {d['delta_pp']:+.3f} 个百分点，精确 McNemar p = {d['p_exact']:.5g}，平均调用 {a['mean']:.6f}。"+verdict]
    i=lines.index('## 运行与证据')
    lines[i:i]=summary_lines(stats)
    i=lines.index('## 运行与证据')
    lines[i+1:i+1]=['','切换平级调度期间，旧总控仍向本轮空闲文本服务 PID 1422404 发送了 SIGTERM。后续接管保留正常作业。见[运行说明](RUNBOOK.md)和[调度巡检](logs/dispatch_reports.jsonl)。']
    dispatch=get('checks/dispatch_closed.json')
    if dispatch:
        digest=dispatch.pop('signature')
        check(digest==sig(dispatch) and dispatch['formal_signature']==stamp,'resource record binding')
        peaks=dispatch['sampled_peaks']
        lines[i+1:i+1]=['',f"采集和两组正式评测的实测并发峰值分别为 {peaks['collect']['active']}、{peaks['Adaptive']['active']}、{peaks['Shuffle']['active']} 路。收尾时本轮 GPU 工作者和预留均已清零。详见[逐卡余量、并发与 PID](checks/dispatch_closed.json)。"]
        s['dispatch_closed']='checks/dispatch_closed.json'
    lines+=['','[预算头](weights/heads.pt) · [输入统计和模型配置](weights/heads.json) · [部署签名](plans/deployment.json) · [工程验收](checks/ready.json)',
            '',f'正式验签摘要为 `{stamp}`。']
    text='\n'.join(v for k,v in enumerate(lines) if v or not k or lines[k-1])+'\n'
    s.update(stage='complete',message=msg,ts=done['updated'],time_utc=date,eta=None,
             formal='Adaptive + Shuffle',formal_verified=2400,formal_target=2400,
             formal_groups={g:1200 for g in hand.GROUPS},formal_signature=stamp,
             verified=dict(s['verified'],**{g:receipt['each'] for g in hand.GROUPS}),
             full_eval=hand.RECEIPT,aggregate=main,active_lanes=0,assigned_lanes=0,warming_lanes=0,
             target_lanes=0,retry_keys=0,unique_text_requests=stats['source']['unique_text_requests'],
             official_steps=receipt['steps'],controller_finished=True)
    put('RETURN.md',text)
    put('STATUS.json',s)
    check(Path('RETURN.md').read_text()==text and read('STATUS.json')==s,'readback')
    print(date,stamp,'completed',flush=True)

if __name__=='__main__':
    with lock('finish22') as acquired:
        check(acquired,'reporter already running')
        check(sys.argv[1:] in ([],['--follow']),'usage')
        if sys.argv[1:]:
            hand.authorize()
            while not Path(hand.RECEIPT).is_file() or get(hand.STATE).get('stage')!='complete':time.sleep(20)
        close()
