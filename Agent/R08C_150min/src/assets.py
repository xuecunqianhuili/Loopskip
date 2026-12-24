"""Read-only RUN audit. No model, suite or package access at module import."""
import ast
import fcntl
import hashlib
import importlib
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys

from journal import decode, encode, hashobj, locked_asset, syncdir
from paths import need

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
UP = ROOT / 'third_git/LoopedWAM'
LIB = ROOT / 'simulator/LIBERO'
AUX = ROOT / 'checkpoints/Wan2.1-T2V-1.3B'
DATA = ROOT / 'data/prepared/libero'
R06 = ROOT / 'Agent/R06'
R08 = ROOT / 'Agent/R08'
P_SHA = '8841efab5eabb2052432a61943aaa47f4f2704fa59f02b60d882d06280dc02ad'
VAE_SHA = '38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981'
TEXT_SHA = '7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d'


def read(path):
    return decode(Path(path).read_bytes())


def permit():
    need(Path.cwd() == OUT and __debug__, 'cwd / optimizer')
    need(Path(sys.prefix).name == 'easywam', 'easywam required')
    ident = read('plans/identity.json')
    s = read('STATUS.json')
    need(s['state'] == 'RUN' and s['supervisor']['pid'] == os.getppid()
         and s['supervisor']['run_id'] == ident['run_id']
         and read('run.lock') == ident and Path(ident['root']) == OUT, 'RUN ownership')
    fd = int(sys.argv[1])
    need(os.path.samestat(os.fstat(fd), os.stat('run.lock')), 'wrong run.lock')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    need(sys.dont_write_bytecode, 'bytecode isolation')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        before = os.fstat(f.fileno())
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
        now = os.stat(path)
        need(os.path.samestat(before, now) and before.st_size == now.st_size
             and before.st_mtime_ns == now.st_mtime_ns and before.st_ctime_ns == now.st_ctime_ns,
             ('changed during audit', str(path)))
    return h.hexdigest()


def asset(path, expected):
    p = Path(path).resolve(strict=True)
    h = sha(p)
    need(h == expected, ('SHA256', str(path), h, expected))
    return dict(path=str(path), resolved=str(p), size=p.stat().st_size, sha256=h)


def git(repo, *args):
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR')}
    env.update(GIT_OPTIONAL_LOCKS='0', GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null',
               GIT_TERMINAL_PROMPT='0', GIT_NO_LAZY_FETCH='1')
    return subprocess.check_output(['git', '-c', 'safe.directory='+str(repo),
            '-c', 'core.fsmonitor=false', '-c', 'core.hooksPath=/dev/null',
            '--git-dir='+str(repo/'.git'), '--work-tree='+str(repo), *args],
            env=env, cwd=repo, text=True, stderr=subprocess.DEVNULL, timeout=60).strip()


def repository(repo, area):
    if not (repo/'.git').exists():
        return dict(root=str(repo), commit=None, version='source digests')
    commit = git(repo, 'rev-parse', 'HEAD')
    changes = git(repo, 'diff', '--no-ext-diff', '--no-textconv', '--no-renames',
                  '--name-status', commit, '--', area).splitlines()
    extra = git(repo, 'ls-files', '--others', '--exclude-standard', '--', area).splitlines()
    return dict(root=str(repo), commit=commit, changes=changes, untracked=extra)


def source(path):
    text = path.read_bytes()
    tree = ast.parse(text)
    entries = {n.name: n.lineno for n in tree.body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        entries.update({cls.name+'.'+n.name: n.lineno for n in cls.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))})
    return dict(file=str(path.resolve()), sha256=hashlib.sha256(text).hexdigest(), lines=entries)


def inspect_code(spec):
    harness = Path(spec['harness']['path']).resolve(strict=True)
    h = repository(harness, 'src')
    if (h['commit'] != spec['harness']['commit'] or h.get('changes')
            or any(f.endswith(('.py', '.so', '.yaml', '.json')) for f in h.get('untracked', []))):
        locked_asset('review/harness-diff-'+hashobj(h)+'.json', encode(h))
        raise ValueError('harness commit or src mismatch, see review/harness-diff-*.json')
    # Never initialize an EGL display or import robosuite in the supervisor.
    roots = {'vla_eval': harness/'src', 'libero.libero.benchmark': LIB,
             **{'loopedwam.'+mod: UP/'src' for mod in (
                 'models.elastic', 'models.scheduler', 'models.loop_mot',
                 'models.donors', 'data.text', 'data.normalizer')}}
    origins = {}
    for name, root in roots.items():
        mod = importlib.import_module(name)
        path = Path(mod.__file__).resolve()
        need(path.is_relative_to(root.resolve()), ('wrong import', name, str(path)))
        origins[name] = source(path)
    versions = {}
    for package in ('torch','numpy','torchvision','scipy','mujoco','robosuite','PyOpenGL',
                    'vla-eval','libero','transformers','triton','einops','safetensors'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    versions['vla_eval_import'] = getattr(sys.modules['vla_eval'], '__version__', None)
    import torch
    versions.update(torch_import=torch.__version__, cuda_build=torch.version.cuda)
    need(not torch.cuda.is_initialized(), 'GPU initialized during CPU asset audit')
    paths = {}
    for r in (UP/'src/loopedwam', LIB/'libero/libero', harness/'src/vla_eval'):
        for p in sorted(r.rglob('*.py')):
            paths[str(p)] = sha(p)
    references = {}
    for r, names in ((R06, ('inference.py', 'model06.py')),
                     (R08, ('inference.py', 'evaluate.py', 'adapter/eval_libero.py', 'adapter/harness.py')),
                     (OUT, ('adapter/eval_libero.py', 'p1_reference.py'))):
        for name in names:
            p = r/'src'/name
            if p.is_file():
                references[str(p)] = source(p)
    return dict(harness=h, upstream=repository(UP, 'src/loopedwam'),
                python=sys.version, executable=sys.executable, system=platform.platform(),
                versions=versions, imports=origins, sources=paths, references=references,
                r07_batch_probe=sha(ROOT/'Agent/R07/checks/batch_probe07.json'))


def conditions(stats):
    import torch
    from libero.libero import benchmark, get_libero_path
    from loopedwam.data.text import DEFAULT_PROMPT, prompt_path, read_text
    from loopedwam.data.normalizer import MODES, load_normalizers
    need(MODES['libero'] == 'min/max', 'normalization')
    norms = load_normalizers(stats, 'min/max')
    affine = {}
    for field, n in (('action',7), ('state',8)):
        scale, offset = norms[field].scale, norms[field].offset
        need(scale.numel() == offset.numel() == n and (scale > 0).all()
             and torch.isfinite(scale).all() and torch.isfinite(offset).all(), field)
        affine[field] = dict(scale=scale.tolist(), offset=offset.tolist())
    old = read(R06/'checks/cache_hashes.json')
    current = read(R08/'checks/cache_hashes.json')
    def check(p):
        h = old[str(p)]
        need(current[str(p)] == h, ('reference caches differ', str(p)))
        return asset(p, h)
    prompts = check(DATA/'prompts.json')
    entries = read(prompts['resolved'])
    need(len(entries) == len(set(entries)) == 40, '40 distinct prompts')
    tasks = []
    for suite in ('libero_spatial','libero_object','libero_goal','libero_10'):
        bench = benchmark.get_benchmark_dict()[suite]()
        for i in range(10):
            task = bench.get_task(i)
            prompt = DEFAULT_PROMPT.format(task=task.language)
            p = prompt_path(DATA/'text', prompt)
            a = check(p)
            ctx, mask = read_text(p)
            need(ctx.shape == (128,4096) and mask.shape == (128,)
                 and torch.isfinite(ctx).all() and mask.any() and not ctx[~mask].count_nonzero(),
                 ('text', suite, i))
            init = Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
            bddl = Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
            tasks.append(dict(suite=suite, task_id=i, name=task.name, language=task.language,
                              prompt=entries.index(prompt), cache=a, dtype=str(ctx.dtype),
                              init_path=str(init.resolve()), init_sha256=sha(init),
                              bddl_path=str(bddl.resolve()), bddl_sha256=sha(bddl)))
    need(sorted(t['prompt'] for t in tasks) == list(range(40)), 'prompt coverage')
    return dict(affine=affine, tasks=tasks, prompts=prompts, prompt_template=DEFAULT_PROMPT,
                text_cache_sha256=hashobj([t['cache']['sha256'] for t in tasks]))


def verify_p(spec):
    p = ROOT / spec['P']['path']
    need(p == R06/'weights/P1_ep6_merged.pt' and P_SHA.startswith(spec['P']['expect_prefix']), 'P path')
    sources = ['checks/ep6_export.json', 'checks/merge_ep6.json', 'manifest.json',
               'latency_benchmark.json', 'weights.sha256', 'RETURN.md']
    exp, merged, manifest, bench = [read(R06/k) for k in sources[:4]]
    need(exp['name']=='ep6' and exp['path']==str(p) and exp['kind']=='merged_ema'
         and exp['step']==13020 and exp['merge_pass'] is True and exp['counts']['lora_modules']==0
         and merged['status']=='PASS' and merged['export']==exp, 'P export or merge')
    need(exp['sha256'] == manifest['assets'][str(p)] == bench['weight_sha256']['ep6'] == P_SHA,
         'P1 R06 records disagree')
    need([P_SHA, str(p)] in [line.split() for line in (R06/'weights.sha256').read_text().splitlines()]
         and f'|ep6|{p}|{P_SHA}|' in (R06/'RETURN.md').read_text(), 'P1 catalog and report')
    probe = read(ROOT/'Agent/R07/checks/batch_probe07.json')
    need(probe['case']=='P1_N5' and probe['weights_sha256']==P_SHA, 'R07 loading evidence')
    a = asset(p, P_SHA)
    need(a['size']==exp['size_bytes'], 'P size')
    a['evidence'] = {k:sha(R06/k) for k in sources}
    return a

def render_core(core):
    path = OUT/'review/audit.md'
    marker = '\n## RUN 资产指纹\n'
    prior = path.read_text()
    env = core['environment']
    report = [prior.split(marker)[0].rstrip()+'\n'+marker,
              f"Python `{env['executable']}`，{env['python'].splitlines()[0]}。",
              f"框架 `{env['harness']['root']}`，提交 `{env['harness']['commit']}`。src 中受跟踪文件无差异。",
              f"LoopedWAM `{env['upstream']['root']}`，提交 `{env['upstream']['commit']}`。详见 plans/assets.common.json 中的 changes、untracked 和逐文件摘要。",
              '', '|源|解析路径|SHA256|','|---|---|---|']
    for name, detail in core['files'].items():
        report.append(f"|{name}|`{detail['resolved']}`|`{detail['sha256']}`|")
    report.append(f"|40 项文本缓存|按四套件与原始任务 ID 顺序|`{env['text_cache_sha256']}`|")
    report += ['', '|软件|版本|', '|---|---|']
    report += [f'|{k}|{v}|' for k,v in env['versions'].items()]
    report += ['', '|实际导入|文件|SHA256|', '|---|---|---|']
    report += [f"|{k}|`{v['file']}`|`{v['sha256']}`|" for k,v in env['imports'].items()]
    report += ['', 'P 的实测核验状态见 plans/assets.json 或 review/P-blocked-*.json。']
    data = ('\n'.join(report)+'\n').encode()
    if marker in prior:
        need(data == prior.encode(), 'audit review changed')
        return
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)
    syncdir(path.parent)


def audit():
    permit()
    spec = read('plans/assets.expected.json')
    need(Path(spec['root']) == ROOT and spec['harness']['commit'] ==
         'a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8', 'asset root or pinned commit')
    need(spec['E']['expect_sha256'] == '1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8'
         and spec['stats']['expect_sha256'] == 'd5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4',
         'official digest pins')
    env = inspect_code(spec)
    files = {k:asset(ROOT/spec[k]['path'],spec[k]['expect_sha256']) for k in ('stats','E')}
    files['VAE'] = asset(AUX/'Wan2.1_VAE.pth', VAE_SHA)
    files['text'] = asset(AUX/'models_t5_umt5-xxl-enc-bf16.pth', TEXT_SHA)
    env.update(conditions(files['stats']['path']))
    core = {k:v['sha256'] for k,v in files.items()}
    core.update(files=files, environment=env)
    locked_asset('plans/assets.common.json', encode(core))
    render_core(core)
    try:
        p = verify_p(spec)
        full = dict(core, P=p['sha256'], files={**files,'P':p}, p_error=None)
        locked_asset('plans/assets.json', encode(full))
        return full
    except (ValueError, KeyError, TypeError, OSError) as exc:
        detail = dict(expected=P_SHA, path=str(ROOT/spec['P']['path']),
                      exception=type(exc).__name__, error=str(exc))
        locked_asset('review/P-blocked-'+hashobj(detail)+'.json', encode(detail))
        return dict(core, P=None, p_error=str(exc) or type(exc).__name__)

