"""Measure renderer capacity only. No control actions or rollout scoring."""
from common import *
from devices import env_for,rendering,occupancy
import subprocess,time,xml.etree.ElementTree as ET
if len(sys.argv)==3:
    rendering()
    from fullbench import ResumeBenchmark
    s=int(sys.argv[2])
    g=int(sys.argv[1])
    w=read(OUT/'plans/waves.json')['protocol']['waves'][int(os.getenv('R11_GL_WAVE',g*62))]['slots'][s]
    bench=ResumeBenchmark(suite=w['suite'],task_id=w['task_id'],seed=42,prefix=8,max_steps=700 if w['suite']==SUITES[-1] else 400,videos=0,video_root=OUT/'recordings',fast_render=True)
    try:
        obs=bench.reset(dict(bench.get_tasks()[0],episode_idx=0))
        (OUT/f'tmp/gl_ready_{os.getpid()}').touch()
        time.sleep(14)
    finally:bench.cleanup()
else:
    g=int(sys.argv[1]); before=occupancy(g)
    assert before['available_mib']>4000
    ps=[subprocess.Popen([sys.executable,__file__,str(g),str(i)],env=env_for([g]),start_new_session=True) for i in range(4)]
    ready=[OUT/f'tmp/gl_ready_{p.pid}' for p in ps]
    for _ in range(240):
        if all(x.exists() for x in ready):break
        assert all(p.poll() is None for p in ps)
        time.sleep(.5)
    after=occupancy(g)
    query=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x','-i',str(g)]))
    mem={int(i.findtext('pid')):int(i.findtext('used_memory').split()[0]) for i in query.findall('gpu/processes/process_info') if int(i.findtext('pid')) in [p.pid for p in ps]}
    evidence=dict(pids=[p.pid for p in ps],process_MiB=mem,before=before,after=after,egl_MiB=sum(mem.values()),delta=before['available_mib']-after['available_mib'])
    save(C/f'egl_size{g}.json',evidence)
    print(evidence)
    assert [p.wait() for p in ps]==[0]*4
