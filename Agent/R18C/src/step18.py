"""Real R14C first inputs. R17 reference, R18C and original static paths per batch type."""
import os, traceback
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
import benchio, dynamic15, dynamic17, dynamic18, model16
from evalproto import D, BASE14, P, N5, PHYS, MAP, read, digest, atomic, occupancy, require
from dynamic18 import Dynamic, with_r17, MASK_123, R17, R17_PACKAGE, SHA
from model_step0 import portable, stack_gate, independent, evidence, eq
from step0c import INPUT, Reads, as_np, hext, bitcheck
from paths14b import DEFAULT_PROMPT
from adapter.eval_libero import format_views, to_libero_actions

# Pre-existing bench observations spanning accepted U!=123, accepted U=123 and reject.
# No simulation, fitting or test outcome enters these engineering checks.
EXAMPLES=(0,1,7,2)
BENCH=BASE14/'checks/bench/observations.json'


def source():
    files=[Path(__file__),Path(dynamic18.__file__),Path(dynamic17.__file__),Path(model16.__file__),
        Path(dynamic15.__file__),R17/'src/model_step0.py',R17/'plans/deployment.json',
        R17_PACKAGE,D/'weights/router.pt',D/'weights/router.json',BENCH,INPUT,BASE14/'checks/actual_trace.json',D.parent/'R14B/src/paths14b.py',BASE14/'src/paths14b.py']
    return {str(f.resolve()):digest(f) for f in files}


def immutable(p):
    # This checks every model tensor, including normalizers and the projected pair table.
    orig=torch.load(R17_PACKAGE,map_location='cpu',weights_only=True)
    live=p.router.state_dict()
    expected={f'{name}.{key}':value for name in ('gate','selector') for key,value in orig[name].items()}
    expected.update({key:orig[key] for key in ('X','P','mu','sd','mean','std')})
    assert set(expected)==set(live)
    for key,t in expected.items():
        assert t.dtype==torch.float32 and torch.isfinite(t).all()
        eq(t,live[key])
    return {k:dict(sha256=hext(v),shape=list(v.shape)) for k,v in live.items()}


def unit():
    raw=torch.tensor([-.2,0.,.2,.5],device='cpu')
    proposed=torch.tensor([20,1,1,7],device='cpu')
    ids=model16.decide(proposed,raw)
    assert ids.tolist()==[0,0,1,7]
    assert proposed.tolist()==[20,1,1,7] and ids.tolist()==[0,0,1,7]
    rejects=[]
    # CPU uses the same Gate finite-value assertion without poisoning a CUDA context.
    for bad in (float('nan'),float('inf'),-float('inf')):
        try:model16.decide(proposed,torch.tensor([bad]*4))
        except RuntimeError as e:
            assert 'nonfinite' in str(e)
            rejects.append(str(bad))
        else:raise AssertionError('Nonfinite Gate bypassed the deployed assertion')
    return dict(strict_positive=True,nonfinite_errors=rejects,ids=ids.tolist())


def cases():
    manifest=benchio.sealed(BENCH)
    data=[]; keys=[]
    for j in EXAMPLES:
        info=manifest['b1'][j]
        values,index=benchio.sample(info['wave'],P)
        sample=index['samples'][info['slot']]
        assert all(info[k]==v for k,v in sample.items())
        data.append(values[info['slot']])
        keys.append(dict(round=j,wave=info['wave'],slot=info['slot'],input=info['input_sha256'],sha256=index['inputs']))
    return data,keys


def obs_of(examples):
    return dict(images=torch.stack([format_views((a,b)) for a,b,s,t in examples]),
                states=torch.as_tensor(np.stack([s for a,b,s,t in examples])),
                prompts=[DEFAULT_PROMPT.format(task=t) for a,b,s,t in examples])


def head_evidence(p,args):
    # Actual input to the 7184 -> 64 layer, not reconstructed from the executed mask.
    seen=[]
    def probe(mod,inputs):seen.append(inputs[0].clone())
    with p.router.gate[0].register_forward_pre_hook(probe):
        out=evidence(p,args)
    assert len(seen)==1 and seen[0].shape==(len(args[-1]),7184)
    return out,seen[0]


def verify_heads(p,q,a,b):
    assert p.router is q.router and p.net is q.net
    # The five-step solve computes its own features. N/d affect action conditioning only.
    same=hext(p.features)==hext(q.features)
    assert p.features.shape==(len(a),7176) and p.scores.shape==(len(a),20)
    slow=independent(p.router,p.features)
    for key,expected in zip(('scores','proposal','score','gap','h','gate','decision'),slow,strict=True):
        left=getattr(p,key)
        assert torch.isfinite(left).all()
        eq(left,expected)
        if same:eq(left,getattr(q,key))
    if same:eq(a,b)
    eq(a[:,7176:7182],p.router.X[p.proposal-1])
    assert p.ids==p.decision.tolist()
    vals=[]
    for i in range(len(a)):
        row=p.routing(i)
        if same:assert row==q.routing(i)
        del row['h']
        assert p.ids[i]==(row['proposal'] if row['gate']>0 else 0)
        vals.append(dict(row,accepted=row['gate']>0,exec_id=p.ids[i]))
    return dict(features=hext(p.features), R17_features=hext(q.features),features_unchanged=same,
                scores=hext(p.scores),gate_input=hext(a),hidden=hext(p.h),gate=hext(p.gate),rows=vals)
def audited_solve(p,args):
    """Independently capture K/V, calls, hidden updates and velocities in both batch shapes."""
    steps=[];prefills=[];details=[];gate_inputs=[]
    original=dynamic18.prefill
    def wrapper(*a,**kw):
        frame=original(*a,**kw)
        k,v,att=frame.cache
        assert len(k)==len(v)==30
        prefills.append(1)
        return frame._replace(cache=(Reads(k,steps,'read_k'),Reads(v,steps,'read_v'),att))
    def start(mod,inp):
        bitcheck(inp[0],inp[0].new_full((len(args[-1]),),.2))
        steps.append(dict(read_k=[],read_v=[],attention=[],ffn=[],d=float(inp[0][0])))
    def tap(field,index):
        def record(mod,inp):steps[-1][field].append(index)
        return record
    def probe(mod,inp):gate_inputs.append(inp[0].clone())
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(dynamic18,'prefill',wrapper))
        ctx.enter_context(p.net.step_condition.register_forward_pre_hook(start))
        ctx.enter_context(p.router.gate[0].register_forward_pre_hook(probe))
        for i,block in enumerate(p.net.student_action.blocks):
            ctx.enter_context(block.self_attn.q.register_forward_pre_hook(tap('attention',i)))
            ctx.enter_context(block.ffn.register_forward_pre_hook(tap('ffn',i)))
        out=p.plan(args,details=details)
    assert len(prefills)==len(gate_inputs)==1 and gate_inputs[0].shape==(len(args[-1]),7184)
    assert len(steps)==len(details)==5 and torch.isfinite(out).all()
    live=p.active if p.active is not None else list(range(len(args[-1])))
    union=[sorted(set().union(*(set(N5[p.ids[i]][j]) for i in live))) for j in range(5)]
    for s,path in zip(steps,union,strict=True):
        assert s['read_k']==s['read_v']==path
        assert s['attention']==s['ffn']==[PHYS[k] for k in path]
    us=[set(dynamic18.PATHS[p.ids[i]]) for i in live]
    hits=90+len(set.union(*us))-len(set.intersection(*us))
    assert 90<=hits<=96 and union[-1]==list(range(30))
    assert p.batch_slots==union and len(p.calls)==sum(map(len,union))==hits
    assert p.calls==[(slot,PHYS[slot]) for slot in sum(union,[])]
    return out,details,gate_inputs[0],dict(steps=steps,physical=hits,prefills=len(prefills),active=live)


def original_static(p,args,out,steps):
    """Same shape, same slot, original R14C solver. Compare every active row bit-for-bit."""
    active=p.active if p.active is not None else list(range(len(args[-1])))
    proof=[]
    for k in sorted({p.ids[i] for i in active}):
        fixed=dynamic15.as_static(p,'BS5-90' if k else 'P90-B')
        if k==0:
            # Run the actual archived R14B implementation using the same loaded F5.
            import importlib.util
            spec=importlib.util.spec_from_file_location('orig14b',D.parent/'R14B/src/paths14b.py')
            mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
            fixed=mod.Resident.__new__(mod.Resident)
            fixed.__dict__=p.__dict__.copy();fixed.set_route('P90-B')
            assert fixed.spec['steps_slots']==N5[0]
        elif k!=1:
            fixed.path_key=tuple(tuple(v) for v in N5[k])
            fixed.route='static_'+str(k)
        assert fixed.n==5 and fixed.spec['d']==.2
        details=[]
        reference=fixed.plan(args,details=details)
        assert fixed.calls==[(s,PHYS[s]) for s in sum(N5[k],[])]
        for i in active:
            if p.ids[i]!=k:continue
            eq(reference[i],out[i])
            for got,want in zip(steps,details,strict=True):
                for x,y in zip(got,want,strict=True):bitcheck(x[i] if x.ndim else x,y[i] if y.ndim else y)
            command=to_libero_actions(as_np(out[i]))
            assert command.tobytes()==to_libero_actions(as_np(reference[i])).tobytes()
            proof.append(dict(slot=i,static=fixed.route,slots=N5[k],velocity=[hext(s[-2][i]) for s in steps],
                updated=[hext(s[-1][i]) for s in steps],physical=hext(out[i]),commands=hext(torch.from_numpy(command))))
    assert len(proof)==len(active)
    return proof


def same_batch(p,q,obs,active=None):
    n=len(obs['images'])
    args=dynamic15.inputs(p,obs,len(active)) if active is not None else p.inputs(obs['images'],obs['states'],obs['prompts'])
    assert len(args[-1])==n
    p.active=q.active=active
    try:
        r17,ref_input=head_evidence(q,args)
        out,details,gate_input,trace=audited_solve(p,args)
        matched=verify_heads(p,q,gate_input,ref_input)
        static=original_static(p,args,out,details)
        assert len(details)==5
        return dict(R17=r17,identical_heads=matched,actual=trace,static=static)
    finally:
        p.active=q.active=None


@torch.inference_mode()
def prove(p,g):
    assert p.force is None and p.active is None and p.collect and p.trace_calls and p.timer is None
    old_obs=stack_gate(p,g)
    q=with_r17(p)
    frozen=immutable(p)
    units=unit()
    examples,keys=cases()
    work={}
    for i in range(3):
        work['B1_'+str(i)]=same_batch(p,q,obs_of([examples[i]]))
    pairs=[('B4',examples,None),('B4_permuted',examples[1:]+examples[:1],None),
           ('B4_pad',examples,[0,1,2])]
    for name,data,live in pairs:
        work[name]=same_batch(p,q,obs_of(data),live)
    for name,indices in [('B1',['B1_0','B1_1','B1_2']),('B4',['B4'])]:
        rows=[r for k in indices for r in work[k]['identical_heads']['rows']]
        assert set(r['accepted'] for r in rows)=={True,False}
    # Force all 21 original-slot plans in B1, including both archived static methods.
    obs=obs_of(examples[:1])
    args=p.inputs(obs['images'],obs['states'],obs['prompts'])
    def force(args,ids,live):
        p.force=ids;p.active=live
        try:
            out,details,_,trace=audited_solve(p,args)
            assert p.ids==ids
            ref=original_static(p,args,out,details)
            return dict(trace=trace,reference=ref)
        finally:p.force=p.active=None
    forced={str(i):force(args,[i],[0]) for i in range(21)}
    mix=[dynamic18.PATHS.index(x) for x in [(),(1,2,3),(1,3,5),(2,4,6)]]
    for tag,ids,n in [('mixed',mix,4),('permuted',mix[::-1],4),('partial',mix,3),('pad_off',[0,0,0,1],3),('pad_on',[1,1,1,0],3)]:
        forced[tag]=force(dynamic15.inputs(p,old_obs,n),ids,list(range(n)))
    assert forced['mixed']['trace']['physical']==96
    assert all(forced[k]['trace']['physical']==90 for k in ['pad_off','pad_on'])
    # Exercise the exact predict_many receipt path, including a hole among active slots.
    receipt={}
    for live in ([0,1,2,3],[0,2,3],[1],[0]):
        p.slots={i:i for i in live}
        outputs=p.predict_many([(format_views(examples[i][:2]),examples[i][2],examples[i][3],None) for i in live],live)
        assert list(p.receipts)==live and len(outputs)==len(live)
        for _,meta in outputs:
            row=p.receipts[meta['slot']]
            assert row['U']==list(dynamic18.PATHS[row['proposal'] if row['accepted'] else 0])
            assert meta['route']==meta['case']=='R18C-N5-90' and meta['N']==5
            assert row['last_depth']==30 and row['logical_calls']==90
        receipt[''.join(map(str,live))]=list(p.receipts.values())
    p.slots={}
    # Verify physical modules and K/V against R14C's historical static traces.
    historical=read(BASE14/'checks/actual_trace.json')['BS5-90']
    assert historical['status']=='PASS' and historical['stack']==dynamic15.stack()
    assert all(digest(k)==v for k,v in historical['code'].items())
    uniform={}
    with patch.object(dynamic15,'labels_features',dynamic18):
        for k,tag in enumerate(('P90-B','BS5-90')):
            p.force=[k]*4;p.active=list(range(4))
            args=dynamic15.inputs(p,old_obs,4)
            try:
                out,cmd,details,trace=dynamic15.capture(p,args)
                assert trace==historical['traces']['4'][tag],tag
                assert len(p.calls)==90 and p.batch_slots==N5[k]
                uniform[tag]=dict(trace=trace,comparison=original_static(p,args,out,details))
            finally:p.force=p.active=None
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in list(p.net.modules())+list(p.router.modules()))
    assert p.force is None and p.active is None and p.timer is None
    return portable(dict(status='PASS',source=source(),model=SHA,fixture=digest(INPUT),numerical_stack=dynamic15.stack(),
        bench=keys,unchanged=frozen,unit=units,fixtures=work,forced=forced,static_traces=uniform,receipts=receipt))


@torch.inference_mode()
def main():
    g=int(os.environ['R08_GPU'])
    if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
    require(g)
    p=Dynamic(D/'weights/router.pt')
    verified=prove(p,g)
    atomic(D/'checks/model_step0.json',verified)
    print('R18C Step-0 PASS',g,MAP[g]['visible'],'peak MiB',torch.cuda.max_memory_allocated()/2**20,
          'B1 B4 reject, accepted 123, accepted other, padded, 90-96, static velocities and commands',flush=True)

if __name__=='__main__':
    try:main()
    except RuntimeError as exc:
        if 'out of memory' in str(exc).lower():
            traceback.print_exc()
            raise SystemExit(75)
        raise
