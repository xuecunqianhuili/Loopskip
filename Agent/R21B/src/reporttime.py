"""Read the completed R21B B1 timing summary and emit Markdown. No GPU dependencies."""
import csv
from hashlib import sha256
import io
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median


RESULTS = Path(__file__).resolve().parents[1] / 'results'
ORDER = ('Adaptive', 'Shuffle', 'R17', 'BS2-42', 'R21', 'F60')
NAMES = {'Adaptive': 'R21B', 'Shuffle': 'R21B-Shuffle', **{k: k for k in ORDER[2:]}}
TITLE = '## 同卡交错 B1 计时'


def _interval(bounds, digits=2):
    lo, hi = map(float, bounds)
    if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
        raise ValueError('invalid interval')
    return f'[{lo:.{digits}f}, {hi:.{digits}f}]'


def _load():
    """Only the six-method formal comparison can populate the headline."""
    try:
        data = json.loads((RESULTS / 'latency.json').read_bytes())
        p = data['protocol']
        if (data['status'] != 'PASS' or p['stage'] != 'formal' or p['rounds'] != 120
                or p['bootstrap'] != 20000 or p['seed'] != 42
                or p['warmup'] != 20 or set(p['cases']) != set(ORDER)):
            return None, '六条路径的同场计时尚未全部通过核验。'
        for case in ORDER:
            row = data['cases'][case]
            counts = data['budgets'][case]
            allowed = {'60'} if case == 'F60' else {'39','42','45'}
            if (row['n'] != 120 or sum(counts.values()) != 120 or not set(counts) <= allowed
                    or any(not isinstance(v, int) or v < 0 for v in counts.values())):
                return None, '计时输入或调用次数记录不完整。'
            if not all(math.isfinite(row[k]) and row[k] > 0 for k in ('mean_ms', 'p50_ms', 'p95_ms')):
                raise ValueError('invalid latency')
            _interval(row['mean_ci95_ms'])
        for a, b in combinations(ORDER, 2):
            pair = data['extra'][a][b]
            if pair['n'] != 120:
                return None, '同输入配对尚未覆盖全部 120 组。'
            for key in ('mean_ms', 'ratio', 'saving_pct'):
                if not math.isfinite(pair[key]):
                    raise ValueError('invalid pair')
            for key in ('mean_ci95_ms', 'ratio_ci95', 'saving_ci95_pct'):
                _interval(pair[key])
        if not data['uuid'] or not isinstance(data['gpu'], int):
            raise ValueError('invalid device')
        return data, None
    except FileNotFoundError:
        return None, '尚未生成本轮正式计时汇总。'
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None, '本轮计时汇总缺失必要字段或数值异常，请核对原始轮次。'


def means():
    """Return unrounded milliseconds by internal case name, or {} while pending."""
    data, _ = _load()
    return {} if data is None else {k: data['cases'][k]['mean_ms'] for k in ORDER}


def _load_note(data):
    """A snapshot repeats across methods and up to five rounds. Count it only once."""
    try:
        content = (RESULTS / 'b1_samples.csv').read_bytes()
        if sha256(content).hexdigest() != data['tables']['b1_samples.csv']:
            return '逐输入负载记录的文件哈希与计时汇总不符，暂不引用负载数字。'
        snapshots = {}
        seen = set()
        for r in csv.DictReader(io.StringIO(content.decode('utf-8'))):
            round_no, case = int(r['round']), r['case']
            if (r['uuid'] != data['uuid'] or int(r['gpu']) != data['gpu']
                    or (round_no, case) in seen or case not in ORDER or not 0 <= round_no < 120):
                raise ValueError('unexpected sample')
            seen.add((round_no, case))
            key = (r['session'], int(r['load_round']))
            values = (int(r['utilization']), int(r['used_mib']), int(r['available_mib']),
                      frozenset(r['other_pids'].split()))
            if snapshots.setdefault(key, values) != values:
                raise ValueError('inconsistent snapshot')
        if len(seen) != 120 * len(ORDER):
            raise ValueError('incomplete sample matrix')
        util, used, free, peers = zip(*snapshots.values())
        n = len(snapshots)
        shared = sum(bool(pids) for pids in peers)
        return (f'按进程会话和负载采样轮次去重后共有 {n} 个设备快照，其中 {shared} 个检测到其他计算进程。'
                f'GPU 利用率中位数为 {median(util):.1f}%，范围 {min(util)}% 至 {max(util)}%。'
                f'全卡已用显存为 {min(used):,} 至 {max(used):,} MiB，最低可用显存为 {min(free):,} MiB。'
                '负载采样在计时区间外进行，快照仅反映采样时刻。')
    except (OSError, KeyError, ValueError, TypeError, AttributeError, csv.Error):
        return '逐输入设备快照缺失或不完整，无法量化同卡负载。'


def _table(headers, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'
    return '\n'.join([line(headers), line(['---'] * len(headers)), *(line(r) for r in rows)])


def timing():
    """Return a complete section for RETURN.md without generating any measurements."""
    data, issue = _load()
    if data is None:
        return (f'{TITLE}\n\n**B1_PENDING**　{issue}暂无法判断真实延迟是否改善。'
                '开发计时、历史毫秒数和闭环排队时间均不用于补表。'
                '封版后可在同卡环境运行 `python src/timeb.py` 续测，再用 '
                '`python src/timeb.py --verify` 从原始时钟读数复核。')

    p = data['protocol']
    effect = data['extra']['Adaptive']['R17']
    lo, hi = effect['mean_ci95_ms']
    interpretation = ('区间整体低于零，支持本次测量中 R21B 的平均延迟更低。' if hi < 0 else
                      '区间整体高于零，本次测量中 R21B 的平均延迟更高。' if lo > 0 else
                      '区间包含零，无法据此确认提速或延迟等效。')
    sections = [
        TITLE,
        f"R21B 相对 R17 的平均配对差为 **{effect['mean_ms']:+.2f} ms**，"
        f"95% 区间 {_interval(effect['mean_ci95_ms'])} ms。{interpretation}",
        f"本轮在 A800 GPU {data['gpu']}（`{data['uuid']}`）上复用 R21 的 120 个真实首帧输入。"
        '40 项任务各取初态 0、17、34。每路先预热 20 次，再对相同的 120 个输入各测一次。'
        '相邻两轮按正序和逆序交错，每两轮轮换起始路径。若进程恢复，先重新预热，只计已提交的完整轮次。',
        '每次独立提交一个请求，在起点前同步设备，从图像与状态预处理计到 CPU 控制命令返回和最终同步。'
        '计时涵盖文本查询、初噪、视觉、该路径的路由与分派、动作求解和后处理。'
        'Shuffle 在计时前生成逐局随机序列，在请求内读取首个档位。'
        '测量排除了仿真、共享服务的批处理排队和结果验签。同卡作业仍可能影响执行速度，'
        '因此结果代表当时负载下的单请求延迟，不能直接换算为独占设备时延或闭环吞吐。',
        _load_note(data),
    ]
    rows = []
    for k in ORDER:
        z, budgets = data['cases'][k], data['budgets'][k]
        tiers = ' / '.join(str(budgets.get(str(t), 0)) for t in (39, 42, 45)) if k != 'F60' else '—'
        cost = sum(int(t) * n for t, n in budgets.items()) / z['n']
        rows.append([NAMES[k], z['n'], tiers, f'{cost:.3f}',
                     f"{z['mean_ms']:.2f} {_interval(z['mean_ci95_ms'])}",
                     f"{z['p50_ms']:.2f}", f"{z['p95_ms']:.2f}"])
    sections.extend([
        _table(['路径', '输入数', '39 / 42 / 45 次数', '平均调用', '均值 ms [95% 区间]', 'p50 ms', 'p95 ms'], rows),
        '档位次数和平均调用仅统计本表的首帧输入。闭环预算另按所有活跃规划请求计算。F60 每次固定调用 60 个动作块。',
        '### 同输入配对差异',
        f"以下每对路径使用同一批 120 个输入。按输入整轮配对重抽 {p['bootstrap']:,} 次，"
        f"随机种子 {p['seed']}，取 2.5% 和 97.5% 分位数。各区间均为单项 95% 区间。"
        '延迟差取前者减后者，负值表示前者更快。加速比为后者均值除以前者均值，'
        '节时比例以后一条路径的均值为分母。',
    ])
    comparisons = []
    for a, b in combinations(ORDER, 2):
        z = data['extra'][a][b]
        comparisons.append([NAMES[a], NAMES[b],
                            f"{z['mean_ms']:+.2f} {_interval(z['mean_ci95_ms'])}",
                            f"{z['ratio']:.3f}× {_interval(z['ratio_ci95'], 3)}",
                            f"{z['saving_pct']:+.2f} {_interval(z['saving_ci95_pct'])}"])
    sections.extend([
        _table(['前者', '后者', '均值差 ms [95% 区间]', '加速比 [95% 区间]', '节时 % [95% 区间]'], comparisons),
        '可查阅[本轮汇总](results/latency.json)、[逐输入时钟及负载](results/b1_samples.csv)、'
        '[配对统计](results/b1_paired.csv)和[原始轮次](results/latency_raw/)。'
        '运行 `python src/timeb.py --verify` 可从原始轮次重新计算。',
    ])
    return '\n\n'.join(sections)
