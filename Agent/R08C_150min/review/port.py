from pathlib import Path as P
from guard import B,digest,read,atomic
from journal import locked_asset
def copy(k,replacements=(),cut=None):
    p=P('src')/(k+'.py');src=B/p
    assert digest(src)==read('plans/source_code.json')[str(p)]
    s=src.read_text()
    if cut:s=cut(s)
    for a,b in replacements:
        assert s.count(a)==1,(k,a)
        s=s.replace(a,b)
    locked_asset(p,s.encode())
copy('policy',[("fixed_noise(len(obs),'cuda:0',torch.float32)", "fixed_noise(len(obs),'cuda:0',torch.float32,self.x['noise_seed'])")])
copy('proof',[('manual_seed(42)',"manual_seed(spec['noise_seed'])")])
copy('waves',[
 ('def fixed_noise(batch,device,dtype):',"""def fixed_noise(batch,device,dtype,seed):
    from guard import read
    need(seed in (42,43) and batch==4,'fixed B4')"""),
 ('manual_seed(42)','manual_seed(seed)'),
 ('    return sample.repeat(batch,1,1).to(device=device,dtype=dtype)',"""    copies=sample.repeat(batch,1,1)
    if not hasattr(fixed_noise,'pins'):fixed_noise.pins=read('plans/noise.json')
    pin=fixed_noise.pins[str(seed)]
    actual=hashlib.sha256(sample.numpy().tobytes()).hexdigest()
    need(pin['sha256']==actual and pin['b4']==hashlib.sha256(copies.numpy().tobytes()).hexdigest(),'noise drift')
    fixed_noise.actual=actual
    return copies.to(device=device,dtype=dtype)"""),
 ('            batches.append(dict(size=4,',"""            noise=getattr(fixed_noise,'actual',None)
            if 'noise_seed' in spec:need(noise==fixed_noise.pins[str(spec['noise_seed'])]['sha256'],'request seed')
            batches.append(dict(size=4,noise_hash=noise,"""),
 ('                    r.update(success=bool(done)',"""                    if 'noise_seed' in spec:
                        ch=[hashlib.sha256(x.tobytes()).hexdigest() for x in sequence]
                        r.update(noise_hash=fixed_noise.actual,noise_seed=spec['noise_seed'],first_action_hash=ch[0],
                            command_hashes=ch,command_dtype=sequence.dtype.str,command_shape=list(sequence.shape[1:]))
                    r.update(success=bool(done)""")],lambda s:s.split('def benchmark(')[0])
copy('stages',cut=lambda s:s[:s.index("        if spec['id']!='A4':")]+s[s.index('        digest=j.commit'):])
def worker(s):
    s=s[:s.index("    if stage in ('benchmark','structure'):")]+"""
    if stage=='structure':
        import numpy as np
        with np.load('checks/b1_inputs.npz',allow_pickle=False) as src:
            frames=[dict(images=dict(agentview=a,wrist=b),states=c,task_description=str(e)) for a,b,c,e in zip(src['a'],src['b'],src['c'],src['e'])]
        from proof import exercise
        info.update(examples=exercise(policy,frames),shared_condition=policy.shared)
        finish();return
    with simulation.Four(d) as workers:
        print('harness ready')
        ids=subset(plan,d['worker'])
        from stages import evaluate
        evaluate(job,policy,workers,plan,ids,info)
    finish()
if __name__=='__main__':main(read(sys.argv[1]))
"""
    return s
copy('worker',[
("spec=specs()[job['id']];stage=job['stage']", "spec=job['spec'];stage=job['stage']\n    need(spec['id']==job['id'] and hashobj(spec)==job['signature']['config'],'config')"),
("manifest=read('weights/'+spec['id']+'.json') if stage!='smoke' else dict(shared_condition='audit pending',proprio='E')","manifest=read('weights/'+spec['base']+'.json')")],worker)
copy('prep',cut=lambda s:s[:s.index('def main(fd):')]+s[s.index("if __name__=='__main__':"):].replace('    else:main(sys.argv[1])',''))
