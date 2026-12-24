"""Read audited, aligned episode outcomes. No configuration is selected per episode."""
import csv
import math
import statistics
from common import OUT, SUITES
from evidence import CORE, table


def acceptance(x, verify):
    scores = x['scores']
    rows = list(csv.DictReader((OUT / 'per_episode_pairing.csv').open()))
    assert len(rows) == 2000
    assert all(row[f'{name}_hash'] == row['stabilized_state_hash']
               for row in rows for name in scores)
    assert all(pair['identity_checked'] and pair['unmatched'] == 0
               for contrast in x['pairs'].values() for pair in contrast.values())

    # A task-level view of discordant outcomes, including changes hidden by equal totals.
    changes = []
    for baseline in ('P1_N5', 'P1_N6'):
        for suite in SUITES:
            for task in range(10):
                sample = [r for r in rows if r['suite'] == suite and int(r['task_id']) == task]
                assert len(sample) == 50
                a, b = 'P2_N5_win', f'{baseline}_win'
                w = sum(r[a] > r[b] for r in sample)
                l = sum(r[a] < r[b] for r in sample)
                common_fail = sum(r[a] == r[b] == '0' for r in sample)
                changes.append(dict(baseline=baseline, suite=suite, task_id=task,
                                    W=w, L=l, net=w-l, both_fail=common_fail,
                                    both_win=50-w-l-common_fail))
        paired = x['pairs'][f'P2_N5 − {baseline}']
        for group in ('all', 'Long'):
            part = [d for d in changes if d['baseline'] == baseline
                    and (group == 'all' or d['suite'] == SUITES[-1])]
            for col in ('W', 'L', 'net', 'both_fail', 'both_win'):
                assert sum(d[col] for d in part) == paired[group][col]
    table(OUT / 'review' / 'P2_task_changes.csv', changes, verify)
    common = [dict(suite=r['suite'], task_id=int(r['task_id']), init_state=int(r['init_state']),
                   stabilized_state_hash=r['stabilized_state_hash'],
                   **{name+'_steps': int(r[name+'_steps']) for name in CORE})
              for r in rows if all(r[name+'_win'] == '0' for name in CORE)]
    if common:
        table(OUT / 'review' / 'joint_failures.csv', common, verify)

    loop = x['loop']
    physical = loop['physical']
    def reduced(a, b):
        return 1 - b/a if a else None
    def delta(key):
        return [physical[k][key]['mean'] for k in ('K1', 'K2')]
    def fm(k):
        return statistics.fmean(s[k+'_weighted_fm']['mean'] for s in loop['steps'])
    n_actions = loop['n'] * 32
    mse_drop = [a-b for a,b in [delta(dim+'_mse') for dim in ('translation','rotation','gripper','all')]]
    assert math.isclose(sum(weight*d for weight,d in zip((3,3,1),mse_drop)), 7*mse_drop[-1], abs_tol=1e-9)
    means = {name: r['total_ms']['mean'] for name,r in x['latencies']['batch1'].items()}
    shared = sum(bool(set(r[q]['pids']) - {r['resident_pid']})
                 for batch in ('batch1','batch4') for r in x['latencies'][batch].values()
                 for q in ('before','after'))
    totals = {key:scores[key]['successes'] for key in CORE}
    return dict(best_tied=[k for k,v in totals.items() if v==max(totals.values())],
                formal_episodes=sum(scores[k]['trials'] for k in CORE),
                formal_db_count=sum(scores[k]['sqlite_checked'] for k in CORE),
                shared_gpu_samples=shared,
                seconds_evaluation=sum(scores[k]['wall_s'] for k in CORE),
                common_failures=len(common), long_common_failures=sum(r['suite']==SUITES[-1] for r in common),
                changes=changes, action_count=n_actions,
                gripper_errors=[round(n_actions*a) for a in delta('gripper_command_mismatch')],
                gripper_mse_share=mse_drop[2]/(7*mse_drop[-1]) if mse_drop[-1] else None,
                relative_reduction={k:reduced(*delta(k)) for k in ('all_l1','all_mse','translation_mse','rotation_mse')},
                weighted_fm_reduction=reduced(fm('K1'),fm('K2')),
                latency_change={f'{a} − {b}': dict(ms=means[a]-means[b],relative=means[a]/means[b]-1)
                                for a,b in [('P2_N5','P1_N5'),('P2_N5','P1_N6'),('P2_N2','P1_N2')]})


def compare_paths(x):
    r = x['acceptance']
    pair = x['pairs']
    contrasts = list(r['latency_change'])
    lines = ['### 同一步数与相同动作块预算']
    for name in contrasts:
        full, long = pair[name]['all'], pair[name]['Long']
        cost = r['latency_change'][name]
        left, right = name.split(' − ')
        lines.append(f"- **{left} 对 {right}**　挽回 {full['W']} 局、新败 {full['L']} 局，"
                     f"净变化 {full['net']:+} 局（双侧 p={full['p']:.3f}），Long 净变化 {long['net']:+} 局。"
                     f"单请求延迟变化 {cost['ms']:+.2f} ms（{cost['relative']:+.2%}）。")
    a = pair[contrasts[0]]['all']
    both = a['both_fail']
    union = a['paired']-both
    lines.extend([f"**固定路径的能力缺口**　P1_N5 和 P2_N5 在 {both} 个相同初态上都失败。"
                  f"即便事后知道结局，每局只能在这两条已记录的完整轨迹中选一条时，最多覆盖 {union:,} 个成功初态（{union/20:.2f}%）。"
                  "这是对失败重叠的描述，不能作为模型成绩，也不能约束每次重规划都可切换策略的控制器。",
                  "P1 与官方的差异同时包含物理解绑和后训练。P2 保持 K=1 输出不变，K=2 同时包含第二轮计算、专属 LoRA 与额外训练。"
                  "本轮只验证了这一整套精修方案。单一训练种子与一次动态混批评测无法量化跨次运行的方差，也无法证明两条路径等效。"])
    return lines


def probe_findings(x):
    a = x['acceptance']
    e1, e2 = a['gripper_errors']
    b = a['relative_reduction']
    share = a['gripper_mse_share']
    part = (f"其中夹爪连续值占七维 MSE 总降幅的 {share:.2%}。" if share is not None and b['all_mse'] > 0 else '')
    return (f"**离线误差与闭环成功率**　五个时间点等权平均后，加权 FM 相对降幅为 {a['weighted_fm_reduction']:.2%}。"
            f"完整 ODE 的七维 L1、MSE 相对降幅分别为 {b['all_l1']:.2%}、{b['all_mse']:.2%}。"
            f"{part}平移、旋转 MSE 的相对降幅为 {b['translation_mse']:.2%}、{b['rotation_mse']:.2%}。"
            f"按环境阈值二值化后，{a['action_count']:,} 个动作位置中，夹爪与示范不一致的次数从 {e1} 变为 {e2}。"
            "这些窗口来自训练集，覆盖完整 32 步预测，闭环每次只执行前 10 步。")


def long_findings(x):
    r = x['acceptance']
    scores = x['scores']
    def count(k):
        return scores[k]['suites'][SUITES[-1]]['successes']
    failed = 500-count('P2_N5')
    critical = (4,6,8)
    losses = [50-scores['P2_N5']['suites'][SUITES[-1]]['per_task'][i] for i in critical]
    diff = count('P1_N6') - count('P1_N5')
    goals = scores['P1_N6']['suites'][SUITES[2]]['successes']-scores['P1_N5']['suites'][SUITES[2]]['successes']
    return (f"**失败集中在多物体操作。** P2_N5 全部 {2000-scores['P2_N5']['successes']} 个失败中，"
            f"Long 占 {failed} 个。双杯分盘（4）、白杯与布丁摆放（6）、双摩卡壶上炉（8）分别失败 "
            f"{losses[0]}、{losses[1]}、{losses[2]} 局，合计 {sum(losses)} 局。"
            f"P1 从 5 步增加到 6 步时，Long 变化 {diff:+} 局，Goal 变化 {goals:+} 局。"
            f"五组正式设置共同失败的 {r['common_failures']} 个初态中，{r['long_common_failures']} 个在 Long。"
            "下一轮可先复看这些轨迹，按首次抓取、物体放置和后续子任务定位出错环节。"
            "公开动作与超时只能描述现象，不能独立认定感知或控制是根因。"
            "逐局索引见 [共同失败初态](review/joint_failures.csv)，分任务挽回和新败见 [P2 配对明细](review/P2_task_changes.csv)。")
