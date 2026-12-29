"""Install a verified process-local renderer scope. Never runs a GPU job."""
import json
import os
from pathlib import Path
import sys
import fcntl
import tempfile

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent))
from runtime19 import p
from selection19 import envelope


def activate(report):
    p.check(report.resolve().is_relative_to(p.HERE/'checks') and report.name=='report.json',
            'expected private diagnostic report')
    r=p.raw(report)
    p.check(r['mode']=='isolated' and r['status']=='PASS' and r['rc']==0 and not r['foreign']
            and not r['scored'] and r['entry']==p.reference(p.HERE/'gpu_probe.py'),
            'require successful isolated device test')
    for item in ['nvml','transcript']:
        f=Path(r[item]['path'])
        p.check(f.parent==report.parent and r[item]['sha256']==p.sha(f), 'changed probe evidence')
    gpu=r['gpu']
    dev=next(row for row in p.raw(p.A/'checks/devices.json') if row['id']==gpu)
    p.check(dev['uuid']==r['uuid'] and set(r['peaks'])=={str(gpu)}
            and set(r['peaks'][str(gpu)])=={'C','G'},'probe device or peak mismatch')
    samples=[json.loads(line) for line in Path(r['nvml']['path']).read_text().splitlines()]
    p.check(samples and all(sample['pid']==r['worker_pid'] and set(sample['usage'])<={str(gpu)}
                            for sample in samples),'foreign C/G in probe samples')
    lines=Path(r['transcript']['path']).read_text().splitlines()
    def records(prefix):
        return [json.loads(line[len(prefix)+1:]) for line in lines if line.startswith(prefix+' ')]
    expected=p.signed(p.OUT/'screen/000-000.json')['scene']
    p.check(records('EXACT')==[dict(name='000-000',scene=p.digest(expected),instruction=expected['instruction'],
                                    initial_obs=expected['initial_obs'])],'incomplete first frame')
    whitelist,=records('DEVICE_ALLOWLIST')
    p.check(whitelist['gpu']=='/dev/nvidia'+str(gpu) and whitelist['uuid']==r['uuid'],
            'probe did not apply target whitelist')
    data=records('DEVICE')
    p.check(data[-1]['stage']=='native_return' and all(e['pid']==r['worker_pid'] and
            set(e['use'])<={str(gpu)} for e in data),'foreign device at native replay stage')
    p.check(not (p.OUT/'READY.json').exists() and not (p.OUT/'definition.json').exists(),
            'Dev200 is already locked')
    scope=p.HERE/'device_scope.py'
    p.check(p.sha(scope)=='e4474bda0b53a1ac4d68cb947ff2c2ce8e75e09316bff7b6dc8b8692944f2622',
            'unverified scope revision')
    code=('simulator.py','freeze19.py','runtime19.py')
    spec={}
    for name in code:
        old=BASE/'pre_isolation'/name
        new=BASE/'isolated'/name
        p.check(p.sha(p.HERE/name) in (p.sha(old),p.sha(new)),'source changed '+name)
        compile(new.read_bytes(),str(new),'exec')
        spec[name]=dict(before=p.sha(old),after=p.sha(new))
    receipt=dict(mode='isolated',report=p.reference(report),scope=p.reference(scope),gpu=gpu,device=dev,
                 stage_checks=len(data),samples=len(samples),verified_scene=p.digest(expected),
                 runtime_sha256=spec['runtime19.py']['after'],revision=spec)
    p.put(BASE/'approved.json',envelope(receipt))
    for name in code:
        codepath=p.HERE/name
        target=(BASE/'isolated'/name).read_bytes()
        if codepath.read_bytes()==target:
            continue
        with tempfile.NamedTemporaryFile(dir=p.HERE,delete=False,prefix='.activate-') as f:
            f.write(target)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name,codepath)
    print(json.dumps(receipt))


if __name__=='__main__':
    os.umask(0o077)
    with (p.HERE/'expert.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        activate(Path(sys.argv[1]).resolve())
