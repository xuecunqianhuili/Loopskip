"""Instrumentation used only in a separate pass. No edits of the deployed class.
Compile local copies of the tested method bodies with marks between existing operations.
Every substitution must match exactly once. Never synchronize at a layer boundary.
"""
import inspect, textwrap, time, types
import torch
import paths14b as deployed
from inference import initial_noise

clock=time.perf_counter_ns
def blocks(slot):
    if slot<3:return 'prelude'
    if slot>26:return 'coda'
    return f'core{(slot-3)//6+1}'

class Timeline:
    def __init__(self):
        self.events=[torch.cuda.Event(enable_timing=True) for _ in range(96)]
    def reset(self):
        self.gpu=[];self.cpu=[];self.step=0;self.group=None
    def host(self,label,a,b):self.cpu.append([label,a,b])
    def begin(self):self.events[0].record()
    def mark(self,name):
        self.gpu.append(name)
        self.events[len(self.gpu)].record()
    def done(self):
        # Called only after the request has returned and synchronized.
        first=self.events[0]
        return dict(cpu_ns=self.cpu,cuda_ms=[[k,first.elapsed_time(self.events[i])] for i,k in enumerate(self.gpu,1)])
    def newstep(self,j):
        self.step=j+1;self.group=None
    def stepmark(self,k):self.mark(str(self.step)+'.'+k)
    def visit(self,slot):
        group=blocks(slot)
        if group!=self.group:
            if self.group:self.stepmark(self.group)
            self.group=group

def rewrite(fn,changes,env):
    source=textwrap.dedent(inspect.getsource(fn))
    for old,new in changes:
        assert source.count(old)==1,(fn.__name__,old)
        source=source.replace(old,new)
    exec(compile(source,'<R14C timed '+fn.__name__+'>','exec'),env)
    return env[fn.__name__]

def instrument(t):
    env=dict(vars(deployed),timer=t,clock=clock)
    # p.inputs and noise below keep the original tuple evaluation order.
    # The three blocking H2D API boundaries are part of the served implementation.
    noise=rewrite(initial_noise,[
        ('g = torch.Generator','a=clock()\n    g = torch.Generator'),
        ('return noise.to','timer.host("noise_draw",a,clock())\n    return noise.to')
    ],env)
    original=deployed.Original.inputs
    assert 'initial_noise(len(images), self.device, self.action_horizon, self.noise_seed)' in inspect.getsource(original)
    assert 'self.text(p) for p in prompts' in inspect.getsource(original)
    def inputs(self,images,states,prompts):
        a=clock()
        ctx,mask=zip(*(self.text(p) for p in prompts))
        t.host('lookup',a,clock())
        t.begin()
        image=images.to(self.device,dtype=torch.float32)
        state=states.to(self.device,dtype=torch.float32)
        t.mark('image_state_transfer')
        a=clock()
        ctx=torch.stack(ctx)
        t.host('text_stack',a,clock())
        ctx=ctx.to(self.device,dtype=torch.float32)
        a=clock()
        mask=torch.stack(mask)
        t.host('mask_stack',a,clock())
        mask=mask.to(self.device)
        t.mark('context_transfer')
        z=noise(len(images),self.device,self.action_horizon,self.noise_seed)
        t.mark('noise')
        return image,state,ctx,mask,z
    prefill=rewrite(deployed.Resident.prefill,[
        ('latents=parent.encode_image(images)','latents=parent.encode_image(images)\n        timer.mark("vae")'),
        ('context,cm=parent._append_proprio_to_context(ctx,mask,self.state.forward(state))',
         'normalized=self.state.forward(state)\n        timer.mark("state_minmax")\n        context,cm=parent._append_proprio_to_context(ctx,mask,normalized)\n        timer.mark("proprio")'),
        ('length=video[0].shape[1]','timer.mark("vision_prepare")\n        length=video[0].shape[1]'),
        ('keys,values=parent.mot.prefill','timer.mark("attention_mask")\n        keys,values=parent.mot.prefill'),
        ('assert len(keys)','timer.mark("vision_prefill")\n        assert len(keys)'),
        ('if events is not None:events[2].record()','timer.mark("action_context")\n        if events is not None:events[2].record()')
    ],env)
    rewrite(deployed.velocity,[
        ('    x = expert.action_encoder(z)','    timer.stepmark("time_step_condition")\n    x = expert.action_encoder(z)\n    timer.stepmark("input_projection")'),
        ('    freqs = expert.get_freqs','    a=clock()\n    freqs = expert.get_freqs'),
        ('    for slot in slots:','    timer.host(str(timer.step)+".schedule_index",a,clock())\n    timer.stepmark("indices")\n    for slot in slots:\n        timer.visit(slot)'),
        ('    return expert.post(x)','    timer.stepmark(timer.group)\n    out=expert.post(x)\n    timer.stepmark("output_projection")\n    return out')
    ],env)
    act=rewrite(deployed.Resident.act,[
        ('        for j,slots in enumerate(self.path_key','        timer.mark("scheduler")\n        for j,slots in enumerate(self.path_key'),
        ('            z0=z','            timer.newstep(j)\n            z0=z'),
        ('            z=z+v*deltas[j]','            z=z+v*deltas[j]\n            timer.stepmark("update")'),
        ('    physical=self.action.backward(z)','    physical=self.action.backward(z)\n    timer.mark("inverse_minmax")')
    ],env)
    def bind(p):
        p.inputs=types.MethodType(inputs,p)
        p.prefill=types.MethodType(prefill,p)
        p.act=types.MethodType(act,p)
        return p
    return bind

def layout(spec):
    seq=['image_state_transfer','context_transfer','noise','vae','state_minmax','proprio','vision_prepare',
         'attention_mask','vision_prefill','action_context','scheduler']
    for j,slots in enumerate(spec['steps_slots'],1):
        regions=list(dict.fromkeys(blocks(s) for s in slots))
        seq.extend(str(j)+'.'+m for m in ['time_step_condition','input_projection','indices',*regions,'output_projection','update'])
    seq+=['inverse_minmax','return_cpu']
    return seq
