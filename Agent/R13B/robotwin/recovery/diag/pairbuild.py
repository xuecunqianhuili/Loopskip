from pathlib import Path
import shutil
source=Path('eval')
dest=Path('eval_pair')
for f in source.glob('*.py'):shutil.copyfile(f,dest/f.name)
def start(file):
    global name,s
    name=file
    s=(source/name).read_text()
def patch(before,after):
    global s
    assert s.count(before)==1, before[:90]
    s=s.replace(before,after)
def save():(dest/name).write_text(s)
start('protocol.py')
patch('D / "env.sh"','D / "env_pair.sh"')
patch('        prefix_probe=5,','''        prefix_probe=5,
        placement="locked policy and Vulkan UUIDs; permit disjoint devices, B1 socket transport",
        timing_order="same GPU, sequential E then F alternating native and graph",''')
patch('    dev = job["device"]','    dev = job["device"].get("renderer",job["device"])')
patch('        CUDA_VISIBLE_DEVICES=dev["uuid"],','''        CUDA_VISIBLE_DEVICES=job["device"]["uuid"],
        R13_SIM_UUID=dev["uuid"],''')
save()
start('sim_env.sh')
patch('        export TWIN_ROOT=','        export CUDA_VISIBLE_DEVICES="${R13_SIM_UUID:?}"\n        export TWIN_ROOT=')
save()
start('sim_entry.py')
patch('parent/"eval"','parent/"eval_pair"')
save()
start('service.py')
a=s.index('def latency(');b=s.index('    def dispatch(p):',a)
s=s[:a]+'''def native_e_timing(obs,text):
    # Keep one model resident. No CUDA graph, weights or prompts are reused
    # between E and F. Benchmark both with the same physical device and inputs.
    p=Endpoint(receipt("E",check=False))
    def call():return native_call(B,p.base,obs,text)
    def digest(cmd):return policy.io_summary(B,obs,text,cmd)["command"]
    target=digest(call())
    samples=[]
    for j in range(120):
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        command=call()
        torch.cuda.synchronize()
        elapsed=(time.perf_counter_ns()-start)*1e-6
        require(digest(command)==target,"E timing output drift")
        if j>=20:samples.append(elapsed)
    parts={}
    for cold in (False,True):
        cmd,detail=replay(p,obs,text,cold)
        require(digest(cmd)==target,"E instrumented replay changed command")
        parts["uncached_prompt" if cold else "cached_prompt"]=detail
    return dict(**p.model_receipt,command=target,warmup=20,n=len(samples),samples_ms=samples,
                mean_ms=float(np.mean(samples)),p50_ms=float(np.median(samples)),
                p95_ms=float(np.percentile(samples,95)),replay_ms=parts)

class TimedStep:
    def __init__(self,manifest,cell):
        self.manifest=manifest
        self.cell=cell
        self.fast=None
        self.episode=0
    def step0(self,obs,text):
        import gc
        self.baseline=native_e_timing(obs,text)
        gc.collect()
        torch.cuda.empty_cache()
        self.fast=Accelerated(Endpoint(self.manifest["model"]),audit=True,formal=False,cell=self.cell)
        self.fast.episode=self.episode
        return self.fast.step0(obs,text)
    def close(self):
        if self.fast is not None:self.fast.close()

def latency(candidate, path, obs, text):
    require(path=="C","unexpected path")
    baseline=candidate.baseline
    fast=candidate.fast
    candidate=fast.source
    models={"F":candidate}
''' + s[b:]
patch('    result = {}\n    for k, p in models.items():','    result = {"E":baseline}\n    for k, p in models.items():')
patch('    torch.cuda.set_per_process_memory_fraction(\n        min(0.96, (13312 if kind == "step0" else 9216) * (1 << 20) / total)\n    )','''    allocator_cap=job.get("allocator_cap",13312 if kind=="step0" else 9216)
    torch.cuda.set_per_process_memory_fraction(min(0.96,allocator_cap*(1<<20)/total))''')
patch('    engine = Accelerated(Endpoint(manifest["model"]), audit=kind == "step0",\n                         formal=kind == "full", cell=cell)','''    engine=(TimedStep(manifest,cell) if job.get("timing") else
            Accelerated(Endpoint(manifest["model"]),audit=kind=="step0",formal=kind=="full",cell=cell))''')
save()
start('metrics.py')
patch('cached prompt, alternating order','cached prompt, E first, then F alternating native and accelerated')
save()
start('run.py')
patch('STOP = False','''STOP = False

# Observe both physical GPUs as one lease. For a dual-device service the
# inherited socket transports host arrays, never CUDA tensors or cached KV.
GPU_ROWS={}
_native_query=cuda_query
def cuda_query():
    rows=_native_query()
    GPU_ROWS.update({r['id']:r for r in rows})
    return rows

def budgets(kind):
    # MiB per physical device, including the CUDA context. Policy allocator
    # gets a separate hard ceiling. Calibration keeps just one model alive.
    return (8192,10752,3584,4096,7500) if kind=="full" else (5824,7424,2688,3328,5200)

def pair_ok(job,row,residents):
    dev=job['device']
    rdev=dev["renderer"]
    render=GPU_ROWS.get(rdev["id"])
    if residents or excluded(dev,row,residents) or excluded(rdev,render,residents):return False
    model,sim,ma,sa,cap=budgets(job['kind'])
    job.update(minimum=model+ma-640,required_free_mib=model+ma,
               renderer_minimum=sim+sa,allocator_cap=cap)
    return row["free_mib"]>=model+ma and render["free_mib"]>=sim+sa
''')
patch('def admitted(job, row, residents, peaks):','''def admitted(job, row, residents, peaks):
    if "renderer" in job["device"]:return pair_ok(job,row,residents)''')
patch('    if waiting or excluded(dev, row, residents) or row["free_mib"] < PRESSURE:', '''    if "renderer" in dev:
        require(len(residents)==1,"one lane per pair")
        entry=residents[0]
        renderer=dev["renderer"]
        other=GPU_ROWS.get(renderer["id"])
        if waiting or excluded(dev,row,residents) or excluded(renderer,other,residents):
            entry.stop("device unavailable")
            return
        model,sim,ma,sa,cap=budgets(entry.job['kind'])
        graphic=own_mib(renderer,entry.proc.pid)
        graphic_used=sum(graphic.values()) if graphic is not None else 0
        entry.render_peak=max(getattr(entry,"render_peak",0),graphic_used)
        print(canonical(dict(time=stamp(),renderer=other,pid=entry.proc.pid,live_mib=graphic_used,
                             peak_mib=entry.render_peak,process_mib=graphic)),file=entry.gpu,flush=True)
        if (row["free_mib"]<ma-256+max(0,model-(entry.live_mib or 0)) or
            other["free_mib"]<sa-256+max(0,sim-graphic_used)):
            entry.stop("policy or simulator headroom")
        return
    if waiting or excluded(dev, row, residents) or row["free_mib"] < PRESSURE:''')
patch('            self.lock = card_lock(self.cleanup, self.i, peer)','''            self.lock = card_lock(self.cleanup, self.i, peer)
            self.fds=[self.lock.fileno()]
            if "renderer" in job["device"]:
                require(peer is None,"one service on a pair")
                self.renderer_lock=card_lock(self.cleanup,job["device"]["renderer"]["id"])
                self.fds.append(self.renderer_lock.fileno())''')
patch('pass_fds=(self.lock.fileno(),)','pass_fds=tuple(self.fds)')
patch('            peak_mib=self.peak_mib,','            peak_mib=self.peak_mib,renderer_peak_mib=getattr(self,"render_peak",None),')
patch('    cards = {}\n    if primary and', '''    config=folder/"placement.json"
    if config.exists():
        pair=L.load(config)
        expect=dict(devices[pair["id"]],renderer=devices[pair["renderer"]["id"]])
        require(pair==expect,"pair mapping changed")
        devices[pair["id"]]=pair
        del devices[pair["renderer"]["id"]]
    cards = {}
    if primary and''')
patch('            waiting = training_wait()','''            waiting = training_wait()
            if not primary and not config.exists() and not waiting:
                available=[d for i,d in devices.items() if not excluded(d,gpu.get(i),[])]
                available.sort(key=lambda d:-gpu[d["id"]]["free_mib"])
                if available and gpu[available[0]["id"]]["free_mib"]<payload("cold",peaks)+GUARD:
                    pairs=[(a,b) for a in available for b in available if a!=b and
                        pair_ok(dict(device=dict(b,renderer=a),kind="step0"),gpu[b["id"]],[])]
                    if pairs:
                        a,b=pairs[0]
                        pair=dict(b,renderer=a)
                        devices[b["id"]]=pair
                        del devices[a["id"]]
                        L.seal(config,pair)
                        print("selected policy/renderer",stamp(),b["id"],a["id"],flush=True)''')
patch('                    if primary is None and gpu.get(i,{}).get("free_mib",0)<payload("cold",peaks)+GUARD:continue','''                    if primary is None:
                        if config.exists() and d!=L.load(config):continue
                        if "renderer" not in d and gpu.get(i,{}).get("free_mib",0)<payload("cold",peaks)+GUARD:continue''')
patch('                            uuid=s.job["device"]["uuid"],','''                            uuid=s.job["device"]["uuid"],renderer=s.job["device"].get("renderer",s.job["device"]),
                            render_peak=getattr(s,"render_peak",None),''')
patch('                    gpu_snapshot=[row for row in raw if row["id"] in devices],','                    gpu_snapshot=raw,')
save()
