from pathlib import Path
import os
A=Path(os.environ['A']); D=Path(os.environ['D']); S=Path(os.environ['OUT'])/'shared'/'eval'
def patch(a,b):
    global s
    assert s.count(a)==1, (a[:100],s.count(a))
    s=s.replace(a,b)
def start(name):
    global s
    s=(S/name).read_text()
def save(name):
    (D/'eval'/name).write_text(s)
start("protocol.py")
patch('sys.path.insert(0, str(A / "src"))','''require(TWIN and HERE.parent==D/"recovery","unexpected private protocol")
TRAINING_ROOT=D
TRAINING_CHECKS=C
D=HERE.parent
require(Path(os.environ["D"])==D,"recovery directory required")
P,C,R = D/"plans",D/"checks",D/"run"
sys.path.insert(0, str(A / "src"))''')
patch('MERGED = D /', 'MERGED = TRAINING_ROOT /')
for item in ('merge','G4','matrices','comparison'):
    patch('C / "'+item+'.json"', 'TRAINING_CHECKS / "'+item+'.json"')
patch('HERE / "sim_env.sh", OUT','HERE / "sim_env.sh", D / "env.sh", OUT')
patch('native=L.signature(B),','''native=L.signature(B),
        instruction_rng="Python Random(42) dedicated per native task/condition stream. Unmodified NumPy choice after native setup.",
        recovery="Full native expert prefix, exact instruction + accepted/rejected candidate chain + state + three RGB byte comparison",
        prefix_probe=5,''')
patch('R13_FULL_SCENES=str(plan(job["sid"]) / "full"),','''R13_FULL_SCENES=str(plan(job["sid"]) / ("full" if job["kind"]=="full" else "selftest")),''')
patch('    return L.rowfile(loc, "C", cell, 0, job["rep"])','''    return L.rowfile(loc, "C", cell, job.get("episodes",1)-1, job["rep"])''')
save("protocol.py")
start("sim_entry.py")
s=s[:s.index('def ordered_boxes(')]+'''sys.addaudithook(audit)
if os.environ["BENCH"] != "robotwin":
    raise RuntimeError("RoboTwin only")
sys.path.insert(0,str(parent/"eval"))
import native_twin
sys.modules["twin_sim"]=native_twin
'''+s[s.index('sys.path.insert(0, str(Path(os.environ["A"])'):]
save('sim_entry.py')
s=(A/'src/twin_sim.py').read_text()
patch('import yaml','''import yaml
from ledger import digest

def np_digest():
    name,mt,pos,gauss,cache=np.random.get_state()
    return digest([name,mt.tolist(),pos,gauss,cache])
''')
patch('def _candidate(native, env, args, seed, i):','def _candidate(native, env, args, seed, i, draw):')
patch("    descriptions=native.generate_episode_descriptions(args['task_name'],[episode_info['info']],NATIVE_TRIALS)",'''    # The pinned generator resolves "random" in its module namespace. Only it
    # receives the private stream. The scene, NumPy and cuRobo RNG are untouched.
    f=native.generate_episode_descriptions
    rng=f.__globals__['random']
    draw.update(before=digest(rng.getstate()), params=digest(episode_info['info']))
    descriptions=f(args['task_name'],[episode_info['info']],NATIVE_TRIALS)
    draw.update(after=digest(rng.getstate()),pool=digest(descriptions[0]['unseen']),np_before=np_digest())
''')
patch("    env.set_instruction(instruction=instruction)",'''    draw.update(np_after=np_digest())
    env.set_instruction(instruction=instruction)''')
patch('    random.seed(SEED) # upstream seeds numpy/torch inside setup_demo; Python random shuffles text.', '''    random.seed(SEED)
    # The simulator is a fresh, single-task process. One stream per native
    # sequence; never reset it between accepted or rejected candidates.
    scope=native.generate_episode_descriptions.__globals__
    if scope.get('random') is not random:raise RuntimeError('unexpected native generator')
    scope['random']=random.Random(SEED)
    prev=None
    rejected=[]''')
patch('        text=_candidate(native,env,args,seed,i)','''        draw={}
        text=_candidate(native,env,args,seed,i,draw)''')
patch('        if text is None:\n            seed+=1','''        if text is None:
            rejected.append(seed)
            seed+=1''')
patch("            print('accepted',i,seed,text,info['initial_id'],flush=True)",'''            proof=dict(task=args["task_name"],condition=args["task_config"],trial=i,previous=prev,
                       scene_seed=seed,rejected=rejected,initial_id=info['initial_id'],instruction=text,draw=draw)
            prev=digest(proof)
            info['replay']=dict(proof,chain=prev)
            rejected=[]
            print('accepted',i,seed,text,info['initial_id'],prev,flush=True)''')
patch('                verify_prefix(i,text,info)','''                verify_prefix(i,text,info,_observe(env))''')
patch('        def verify_prefix(i,text,info):','''        def verify_prefix(i,text,info,obs):
            from worker import describe''')
patch('            for name,value in dict(info,instruction=text).items():','''            for name,value in dict(info,instruction=text,initial_obs=describe("twin",obs),fields=describe("twin",obs,True)).items():''')
patch('        _loop(native,env,args,limit,count,start,plan,commit,audit,verify_prefix)','''            print("verified-prefix",i,info["replay"]["chain"],old["initial_obs"],flush=True)
        _loop(native,env,args,limit,count,start,plan,commit,audit,verify_prefix)''')
save('native_twin.py')
s=(A/'src/worker.py').read_text()
s=s[:s.index('\ndef main(job):')]
patch('def records(b, base, cell, route, rep, device, kind, policy=None):','def records(b, base, cell, route, rep, device, kind, policy=None, episodes=1):')
patch('    rowset = load(base / ("layout.json" if formal else "sample.json"))\n    rows = {r["trial"]: r for r in rowset if r["cell"] == cell}\n    n = N[b] if formal else 1','''    check(episodes in (1,4,5) and (episodes==1 or kind=="cold"),"invalid prefix probe")
    n=N[b] if formal else episodes
    rowset=load(base / ("layout.json" if formal or episodes>1 else "sample.json"))
    rows={r["trial"]:r for r in rowset if r["cell"]==cell and r["trial"]<n}''')
patch('    start = 0\n    while start < n','''    start = 0
    previous=None
    while start < n''')
patch('        if not step0:\n            check(r["route"]', '''        stored=load(scene_file(start))
        check(r["scene_sha256"]==digest(stored) and stored["replay"]["previous"]==previous,"changed signed input before resume")
        previous=stored["replay"]["chain"]
        if not step0:
            from metrics import check_record,check_accel
            check_record(r,r["trial"],sig,kind,rep,r["plans"][0].get("noise"))
            check_accel(r)
            check(r["route"]''')
patch('                seal(scene_file(i), scene)','''                check(scene['replay']['previous']==previous,'drift in accepted prefix')
                previous=scene['replay']['chain']
                seal(scene_file(i), scene)''')
patch('            if not plans and not formal:', '            if not plans and not formal and i==0:')
save('worker_twin.py')
# Keep the trial count entirely separate from the official list length (100).
s=(D/'eval/worker_twin.py').read_text()
patch('episodes in (1,4,5)','episodes in (1,2,4,5)')
patch('    start = 0\n    previous=None','''    start = 0
    previous=None
    if kind=="cold" and episodes>1 and rep==1 and not path(n-1).exists():
        # Require a genuinely continuous reference, even if the host previously
        # preempted it. Keep every incomplete engineering attempt for comparison.
        archived=root/"incomplete"/str(time.time_ns())
        for j in range(n):
            if path(j).exists():
                load(path(j))
                archived.mkdir(exist_ok=True,parents=True)
                os.rename(path(j),archived/path(j).name)''')
patch('            check(r["scene_sha256"]', '            check(r["scene_sha256"]') if False else None
patch('        check(r["scene_sha256"]','        check(r["scene_sha256"]')
save('worker_twin.py')
s=(D/'eval/native_twin.py').read_text()
patch("params=digest(episode_info['info'])","params=digest([(str(k),str(v)) for k,v in episode_info['info'].items()])")
patch('        episode_info=env.play_once()', '''        episode_info=env.play_once()
        if _failures:
            raise RuntimeError('cuRobo infrastructure error: '+_failures[-1])''')
patch('    except native.UnStableError as exc:\n        env.close_env()', '''    except native.UnStableError as exc:
        if _failures:raise RuntimeError('cuRobo infrastructure error: '+_failures[-1])
        env.close_env()''')
patch('        if isinstance(exc,(OSError', '''        if _failures:raise RuntimeError('cuRobo infrastructure error: '+_failures[-1])
        if isinstance(exc,(OSError''')
patch("def run(task,count,plan,commit",'''_failures=[]
def watch_planner(cls):
    # Native planner.py can turn failures into an unsolved scene. Propagate
    # infrastructure exceptions only. The native solver statuses are unchanged.
    original=cls.plan_batch
    def observed(*a,**kw):
        try:return original(*a,**kw)
        except Exception as exc:
            if isinstance(exc,(OSError,MemoryError,ImportError)) or any(x in str(exc).lower() for x in
                    ('cuda','vulkan','out of memory','failed to load','cannot open','render device')):
                _failures.append(repr(exc))
            raise
    cls.plan_batch=observed

def run(task,count,plan,commit''')
patch('        from script import eval_policy as native','        watch_planner(MotionGen)\n        from script import eval_policy as native')
save('native_twin.py')
s=(D/'eval/protocol.py').read_text()
s+='''
def probe_size(cell):
    return (5,2)[SAMPLES.index(cell)]

def prefix_files(loc,cell):
    return [L.rowfile(loc,"C",cell,i,2) for i in range(probe_size(cell)-1)]

def interrupt_file(loc,cell,resumed=False):
    return loc/("resumed" if resumed else "interrupted")/f"{cell}.json"

def validate_scene(t,scene,previous=None):
    r=dict(scene["replay"])
    chain=r.pop("chain")
    seed=scene["scene_seed"]
    start=4300000 if previous is None else previous["scene_seed"]+1
    require(chain==L.digest(r) and seed>=start and r["rejected"]==list(range(start,seed))
        and r["previous"]==(None if previous is None else previous["replay"]["chain"])
        and r["trial"]==t["trial"] and r["task"]==t["task"] and r["condition"]=="demo_"+t["condition"]
        and all(r[k]==scene[k] for k in ("initial_id","scene_seed","instruction"))
        and scene["step_limit"]==t["limit"] and scene["instruction_type"]=="unseen"
        and L.digest(scene["fields"])==scene["initial_obs"],"drift: invalid replay chain")
    import random
    draw=r["draw"]
    require(draw["before"]==(previous["replay"]["draw"]["after"] if previous else L.digest(random.Random(42).getstate()))
        and all(len(draw[k])==64 for k in ("before","after","params","pool","np_before","np_after")),"drift: instruction RNG")
'''
save('protocol.py')
start('service.py')
patch('import worker\n','import worker_twin as worker\n')
patch('    engine_sig = sig(backend())','''    engine_sig = sig(backend())
    scene_dir=base/("full" if kind=="full" else "selftest")
    if job.get("continuation"):
        interrupted=L.load(interrupt_file(loc,cell))
        require(interrupted["pid"]!=os.getpid() and interrupted["sha"]==[sha(q) for q in prefix_files(loc,cell)],"drift: invalid saved prefix")
    rows={r["trial"]:r for r in L.load(base/"layout.json") if r["cell"]==cell}''')
patch('        if "kind" not in x and engine is not None:', '''        if "kind" not in x:
            i=x["replay"]["trial"]
            prev=L.load(scene_dir/(L.logid(cell,i-1)+".json")) if i else None
            validate_scene(rows[i],x,prev)
            require(p==scene_dir/(L.logid(cell,i)+".json"),"scene path")
        if "kind" not in x and engine is not None:''')
patch('            x = dict(x, hardware=hardware, producer_pid=os.getpid())','''            i=x["trial"]["trial"]
            scene=L.load(scene_dir/(L.logid(cell,i)+".json"))
            x = dict(x, hardware=hardware, producer_pid=os.getpid(),scene_sha256=L.digest(scene))
            if kind=="cold":
                from metrics import compare_cold
                for old in (loc/"incomplete").glob("*/"+p.name):
                    compare_cold(x,L.load(old),"preempted cold prefix")''')
patch('        elif kind == "full" and cell in SAMPLES and p.name == L.logid(cell, 0) + ".json":','''        elif kind == "full" and cell in SAMPLES and x["replay"]["trial"]<probe_size(cell):''')
a=s.index('    if job.get("resume_probe"):')
b=s.index('    require(manifest["protocol"]',a)
s=s[:a]+s[b:]
patch('worker.records(*args, policy=engine)','worker.records(*args, policy=engine,episodes=job.get("episodes",1))')
patch('        L.seal(loc / "interrupted.json", dict(pid=os.getpid(), sha256=sha(rec)))\n        os._exit(86)','''        L.seal(interrupt_file(loc,cell), dict(pid=os.getpid(),sha=[sha(q) for q in prefix_files(loc,cell)]))
        os._exit(86)
    if job.get("continuation"):
        require(interrupted["sha"]==[sha(q) for q in prefix_files(loc,cell)],"drift: prefix modified")
        L.seal(interrupt_file(loc,cell,True),dict(pid=os.getpid(),previous=interrupted["pid"],sha=interrupted["sha"],last=sha(rec)))''')
save('service.py')
start('metrics.py')
patch('    expect = {L.rowfile(loc, "C", i, 0, r) for i in SAMPLES for r in reps}', '''    expect = {L.rowfile(loc, "C", i, j, r) for i in SAMPLES for r in reps for j in range(probe_size(i) if main else 1)}''')
a=s.index('    if main:\n        require(\n            len({x["producer_pid"]')
b=s.index('    if not TWIN and',a)
s=s[:a]+'''    prefix=[]
    if main:
        trials=L.load(plan(sid)/"layout.json")
        for cell in SAMPLES:
            before,after=[L.load(interrupt_file(loc,cell,resumed)) for resumed in (False,True)]
            hashes=[sha(q) for q in prefix_files(loc,cell)]
            require(before["pid"]==after["previous"]!=after["pid"] and before["sha"]==after["sha"]==hashes,
                    "interruption evidence")
            control=[]; split=[]; pairs=[]; prev=None
            for i in range(probe_size(cell)):
                t=trials[cell*L.N[B]+i]
                require((t["cell"],t["trial"])==(cell,i),"layout order")
                scene=L.load(plan(sid)/"selftest"/(L.logid(cell,i)+".json"))
                validate_scene(t,scene,prev)
                prev=scene
                trial=L.trialkey(t,scene)
                files=[L.rowfile(loc,"C",cell,i,r) for r in (1,2)]
                x,y=[L.load(q) for q in files]
                for r,rec in enumerate((x,y),1):
                    check_record(rec,trial,sid,"cold",r)
                    check_accel(rec)
                    require(rec["scene_sha256"]==L.digest(scene) and rec["hardware"]==dev,"incomplete cold record")
                compare_cold(x,y,f"{cell}/replay/{i}")
                control.append(x["producer_pid"]);split.append(y["producer_pid"])
                pairs.append(dict(key=L.logid(cell,i),scene=L.digest(scene),records=[sha(q) for q in files]))
            require(len(set(control))==1 and not set(control).intersection(split)
                    and split[-1]!=split[-2] and after["last"]==sha(files[1]),"restart boundary")
            prefix.append(dict(cell=cell,control=control,split=split,pairs=pairs,scored=False))
''' + s[b:]
patch('backend=BACKEND_ID, speed=speed)','backend=BACKEND_ID, speed=speed, prefix=prefix)')
patch('        trial = L.trialkey(t, scene)\n        check_record','''        if not external:
            prev=L.load(base/"full"/(L.logid(t["cell"],t["trial"]-1)+".json")) if t["trial"] else None
            validate_scene(t,scene,prev)
            require(x["scene_sha256"]==L.digest(scene),"row does not bind scene")
        trial = L.trialkey(t, scene)
        check_record''')
save('metrics.py')
start("run.py")
patch('return STOP or (R / "stop").exists() or (R / "stop_eval").exists()','return STOP or any((x/q).exists() for x in (R,TRAINING_ROOT/"run") for q in ("stop","stop_eval"))')
a=s.index('def payload(')
b=s.index('def previous_peaks',a)
s=s[:a]+'''def payload(kind, peaks):
    # R13B Twin full 14926, cold 11528, Step-0 on two models 9866 MiB.
    # Include graphics. The multi-episode prefix runs in the cold allocation.
    reserve={"full":18432,"cold":14336,"step0":12288}
    return max(reserve[kind],math.ceil(peaks.get(kind,0)*1.20))


'''+s[b:]
patch('return stack.enter_context(locked(OUT / "shared/run" / f"gpu{i}.lock", False))','''f=stack.enter_context((OUT / "shared/run" / f"gpu{i}.lock").open("rb"))
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return f''')
patch('os.fdopen(os.dup(peer.lock.fileno()), "a+")','os.fdopen(os.dup(peer.lock.fileno()), "rb")')
a=s.index('        for rep in (1, 2) if main')
b=s.index('    return None\n\n\nclass Service',a)
s=s[:a]+'''        if not main:
            single=dict(job,kind="cold",rep=1,timing=False)
            if not artifact(single).exists(): return single
            continue
        n=probe_size(cell)
        reference=dict(job,kind="cold",rep=1,timing=False,episodes=n)
        if not artifact(reference).exists():return reference
        split=dict(job,kind="cold",rep=2,timing=False,episodes=n-1,interrupt=True)
        if not interrupt_file(loc,cell).exists():return split
        resumed=dict(job,kind="cold",rep=2,timing=False,episodes=n,continuation=True)
        if not interrupt_file(loc,cell,True).exists():return resumed
'''+s[b:]
patch('                if next_gate(sid, d, primary) is not None:', '''                if d!=primary and not cards:continue
                if next_gate(sid, d, primary) is not None:''')
patch('                    if not cards and primary and d != primary:\n                        continue','''                    if not cards and primary and d != primary:
                        # A secondary cannot score while the primary is pending.
                        if len(active)>=3:continue
                        pending_gate=next_gate(sid,d,primary)
                        if pending_gate is None:
                            gates_in_progress.add(i)
                            continue
                        if not (plan(sid)/"selftest"/(L.logid(pending_gate["cell"],0)+".json")).exists():continue''')
patch('                    if not admitted(job, gpu.get(i), residents, peaks):','''                    if primary is None and gpu.get(i,{}).get("free_mib",0)<payload("cold",peaks)+GUARD:continue
                    if not admitted(job, gpu.get(i), residents, peaks):''')
patch('        return False\n    budget = payload(job["kind"], peaks)','''        return False
    if residents and (min(s.samples for s in residents)<12 or
                      row["free_mib"]<payload("full",peaks)+GUARD+headroom(residents,peaks)+10240):
        return False
    budget = payload(job["kind"], peaks)''')
patch('                "RUNNING" if active else "WAITING",','''                "RUNNING" if active else "WAITING",
                    primary=primary,''')
patch('                            cell=s.job["cell"],','''                            cell=s.job["cell"],
                            rep=s.job.get("rep"),episodes=s.job.get("episodes"),
                            continuation=s.job.get("continuation",False),''')
patch('            for _ in range(3 if active else 30):','            for _ in range(3 if active else 6):')
patch('                        cooldown[i] = now + 75','                        cooldown[i] = now + 60')
patch('            rc = supervise(sid, candidate, args)','''            rc = supervise(sid, candidate, args)''')
patch('    if args.command == "verify":','''    require(candidate=="F" and TWIN,"terminal F only")
    if args.command == "verify":''')
save("run.py")
