"""Complete local report dependencies. Existing snapshot files and manifests are never overwritten."""
import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parents[1]
BASE = D/'review/first_1900'
RECEIPT = 'snapshot_extension.json'
LINK = re.compile(r'\[([^\]]+)\]\(([^)]+)\)')
SUITES = ('libero_spatial','libero_object','libero_goal','libero_10')
if not __debug__:
    raise RuntimeError('Enable Python assertions to verify snapshots')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    return sha(path.read_bytes())


def canonical(data):
    return sha(json.dumps(data, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False).encode())


def read(path):
    return json.loads(path.read_bytes())


def inside(base, rel):
    path = base/rel
    assert not Path(rel).is_absolute() and '..' not in Path(rel).parts, rel
    assert path.resolve() == path and path.is_relative_to(base), path
    return path


def put_new(path, data):
    """Stage and install by exclusive hard link. A concurrent install must be byte-identical."""
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent,prefix='.snapshot-add-')
        try:
            with os.fdopen(fd,'wb') as f:
                f.write(data)
                f.flush()
                os.fchmod(f.fileno(),0o400)
                os.fsync(f.fileno())
            assert Path(tmp).read_bytes() == data
            try:
                os.link(tmp,path)
            except FileExistsError:
                pass
        finally:
            os.unlink(tmp)
        fd = os.open(path.parent,os.O_DIRECTORY|os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    assert not path.is_symlink() and path.read_bytes() == data, f'Existing file differs: {path}'


def csv_bytes(header, rows):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf,fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def load_csv(path):
    with path.open(newline='',encoding='utf8') as fp:
        return list(csv.DictReader(fp))


def table_for(name,cases,signed):
    data = inside(D,f'results/{name}.csv').read_bytes()
    assert sha(data) == signed['tables'][name], name
    reader = csv.DictReader(io.StringIO(data.decode()))
    rows = [r for r in reader if r['case'] in cases]
    return csv_bytes(reader.fieldnames,rows), rows


def validate_group_data(cases, closed, rows, waves):
    counts = Counter(r['case'] for r in rows)
    devices = Counter(r['case'] for r in waves)
    assert counts == {c:2000 for c in cases} and devices == {c:500 for c in cases}
    for c in cases:
        evidence = closed['groups'][c]['evidence']
        ordered = sorted((r for r in rows if r['case']==c),
                         key=lambda r:(SUITES.index(r['suite']),int(r['task_id']),int(r['episode'])))
        assert canonical(ordered) == evidence['index'], (c,'index')
        files = {int(w['wave']):w['sha256'] for w in waves if w['case']==c}
        assert set(files) == set(range(500))
        assert canonical({f'wave_{i:03d}.json':h for i,h in files.items()}) == evidence['waves_sha256']
        assert all(r['wave_sha256']==files[int(r['wave'])] for r in ordered)
        assert len({(x['wave'],x['slot']) for x in ordered})==2000


def original(folder):
    path = folder/'snapshot.json'
    snap = read(path)
    assert folder.resolve()==folder and path.resolve()==path
    for rel, h in snap['files'].items():
        assert digest(inside(folder,rel)) == h, (folder,rel)
    report, = [f for f in snap['files'] if f.startswith('RETURN') and f.endswith('.md')]
    a = read(folder/'checks/acceptance_1900.json')
    closed = read(folder/'checks/closed_1900.json')
    assert digest(folder/'checks/closed_1900.json') == a['audit']
    assert closed['status']=='PASS' and a['cases']==closed['cases']
    assert digest(folder/'results/paired_1900.csv') == closed['paired_sha256']
    assert len(a['cases'])*40 == a['task_rows'] == closed['per_task_rows']
    assert {r['case'] for r in load_csv(folder/'results/summary.csv')} == set(a['cases'])
    return snap,report,a,closed


def check_links(folder, md, staged):
    counts = {}
    for rel in md:
        text = (staged[rel] if rel in staged else inside(folder,rel).read_bytes()).decode()
        refs = LINK.findall(text)
        for _,url in refs:
            target = (folder/rel).parent/url.split('#',1)[0]
            target = target.resolve()
            assert target.is_relative_to(D), (rel,url)
            if target.is_relative_to(folder):
                name = str(target.relative_to(folder))
                if name in staged or (url.endswith('/') and name+'/README.md' in staged):
                    continue
            assert target.exists(), (folder,rel,url)
        counts[rel] = len(refs)
    return counts


def extend(folder, dry_run=False, verify_only=False):
    snap,report,a,closed = original(folder)
    snapshot_sha = digest(folder/'snapshot.json')
    cases = a['cases']
    receipt = inside(folder,RECEIPT)
    if receipt.exists():
        x = read(receipt)
        assert x['status']=='PASS' and x['cases']==cases and x['snapshot_sha256']==snapshot_sha
        assert not set(snap['files']).intersection(x['files'])
        for rel, h in x['files'].items():
            assert digest(inside(folder,rel))==h, (folder,rel)
        assert check_links(folder,x['links'],{})==x['links']
        print('VERIFIED', folder.name, len(cases), 'cases,',len(x['files']),'additions',flush=True)
        return
    assert not verify_only, (folder,'missing extension receipt')
    staged = {}
    sources = {}
    def add(rel,data,source):
        assert rel not in staged and rel not in snap['files'] and rel not in (RECEIPT,'snapshot.json')
        target = inside(folder,rel)
        if target.exists():
            assert target.read_bytes()==data, (folder,'existing file differs',rel)
        staged[rel] = data
        sources[rel] = source

    stats_data = (D/'checks/rev_stats.json').read_bytes()
    signed = json.loads(stats_data)
    assert signed['status']=='PASS' and set(cases)<=set(signed['cases'])
    tables = {}
    for name in ('index','wave_devices','gpu_time','infrastructure'):
        data,rows = table_for(name,cases,signed)
        tables[name] = rows
        add('results/'+name+'.csv',data,dict(kind='filtered_closed_loop',rows=len(rows),
                                            source_sha256=signed['tables'][name]))
    validate_group_data(cases,closed,tables['index'],tables['wave_devices'])
    assert all(sum(int(r['waves']) for r in tables['gpu_time'] if r['case']==c)==500 for c in cases)
    per_task = load_csv(folder/'results/per_task_time.csv')
    task = {(r['case'],r['suite'],int(r['task_id'])):r for r in per_task}
    assert len(task)==len(per_task)==40*len(cases) and all(int(r['episodes'])==50 for r in per_task)
    for col in ('success_pct','planning_mean_s','episode_mean_s'):
        rows = [dict(suite=s,task_id=i,task_name=task[cases[0],s,i]['task_name'],
                     **{c:task[c,s,i][col] for c in cases}) for s in SUITES for i in range(10)]
        add(f'results/task_{col}.csv',csv_bytes(rows[0].keys(),rows),
            dict(kind='pivot_snapshot_task_table',source_sha256=snap['files']['results/per_task_time.csv']))

    # The interleaved timing experiment has its own signed population, separate from closed-loop episodes.
    profiled = 'checks/bench.json' in snap['files']
    timing_file = 'checks/bench.json' if profiled else 'checks/bench_b1.json'
    assert snap['files'][timing_file]==a['timing_receipt']
    timing = read(folder/timing_file)
    assert timing['status']=='PASS'
    for fname,h in timing['files'].items():
        rel = 'results/'+fname
        if rel in snap['files']:
            assert snap['files'][rel] == h
        else:
            data = inside(D,rel).read_bytes()
            assert sha(data)==h, (folder,rel)
            add(rel,data,dict(kind='signed_timing',receipt=timing_file,source_sha256=h))

    for rel in ('plans/frozen.json','plans/acceptance_1900.md','plans/scope_1900.json','plans/comparisons.json'):
        data = inside(D,rel).read_bytes()
        add(rel,data,dict(kind='frozen_plan',source_sha256=sha(data)))
    assert sha(staged['plans/frozen.json'])==closed['frozen_sha256']
    assert sha(staged['plans/comparisons.json'])==closed['comparisons_sha256']
    assert digest(D/'plans/update_1900.sha256')==a['plan']
    for line in (D/'plans/update_1900.sha256').read_text().splitlines():
        h,rel = line.split()
        assert snap['files'].get(rel) == h or sha(staged[rel]) == h

    cutoff = datetime.datetime.fromisoformat(snap['bjt'])
    for rel,field in [('logs/scope.jsonl','at'),('logs/bench.jsonl','utc')]:
        pieces = []
        with inside(D,rel).open('rb') as fp:
            for line in fp:
                if not line.endswith(b'\n'):
                    break
                row = json.loads(line)
                if datetime.datetime.fromisoformat(row[field]) > cutoff:
                    continue
                if field=='utc' and not profiled and row.get('phase','b1')!='b1':
                    continue
                pieces.append(line)
        add(rel,b''.join(pieces),dict(kind='log_as_of_snapshot',cutoff=snap['bjt'],rows=len(pieces)))

    for rel in ('review/closed_loop.md','review/timing.md','review/paths.md','review/runbook.md'):
        source = inside(D,rel)
        data = source.read_bytes()
        def adapt(match):
            title,url = match.groups()
            target = (source.parent/url).resolve()
            if not target.is_relative_to(D):
                return f'{title}（外部历史证据，路径为 `{url}`）'
            key = str(target.relative_to(D))
            if key in snap['files'] or key in staged:
                return match.group()
            if key.startswith('results/'):
                assert not profiled and key in ('results/module_latency.csv','results/action_steps.csv'), key
                return f'{title}（该快照尚未验收插桩计时）'
            assert key.startswith(('plans/','src/','checks/','logs/step0_','review/pathcheck_')) and target.exists(), key
            return '['+title+']('+os.path.relpath(target,(folder/rel).parent)+')'
        body = LINK.sub(adapt,data.decode())
        note = '> 归档补充说明。方法文档在归档后补入，文中原设计的 13 组不代表本版均已完成。闭环范围以[快照回执](../checks/acceptance_1900.json)为准。方法源码和入口证据引用 R14B 目录内的原文件。\n\n'
        add(rel,(note+body).encode(),dict(kind='method_copy_with_local_links',source_sha256=sha(data)))

    guide = ('# 本地快照目录\n\n本页是报告中首版快照导航的本地终点。\n\n'
             f'本次归档时间为 {snap["bjt"]}，已签入的闭环组为 '+ '、'.join(cases)+'。\n\n'
             '随附的逐局、波次和设备记录只覆盖这些组。计时表沿用当时已验收的完整交错序列，计时覆盖范围与闭环组独立。\n\n'
             '原件及其摘要见上两级目录的 `snapshot.json`，补入文件及其摘要见 `snapshot_extension.json`。\n')
    add('review/first_1900/README.md',guide.encode(),dict(kind='local_navigation'))
    md = [f for f in [*snap['files'],*staged] if f.endswith('.md')]
    links = check_links(folder,md,staged)
    proof = dict(status='PASS',snapshot_sha256=snapshot_sha,report=report,cases=cases,
                 script_sha256=digest(Path(__file__)),signed_timing=timing_file,source_rev_stats_sha256=sha(stats_data),
                 links=links,files={k:sha(v) for k,v in staged.items()},sources=sources)
    assert digest(D/'checks/rev_stats.json') == sha(stats_data), 'Signed source tables changed during audit'
    if dry_run:
        print('READY',folder.name,links[report],'report links,',len(staged),'additions',flush=True)
        return
    for rel,data in staged.items():
        put_new(inside(folder,rel),data)
    assert digest(folder/'snapshot.json')==snapshot_sha and original(folder)[0]==snap
    assert check_links(folder,md,{})==links
    put_new(receipt,(json.dumps(proof,indent=2,ensure_ascii=False)+'\n').encode())
    extend(folder,verify_only=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    for item in sorted(BASE.glob('*/snapshot.json')):
        if not item.parent.name.startswith('.'):
            extend(item.parent,args.dry_run,args.verify_only)
