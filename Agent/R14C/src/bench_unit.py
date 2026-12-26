"""CPU consistency checks only. Synthetic clocks remain in memory and are never reported."""
from benchio import *
from bench import gate
import bench_stats as stats
import bench_verify as independent
import bench_document as docs
import benchprofile
import copy, torch
from types import SimpleNamespace
from unittest.mock import patch
def input_check():
    from paths14b import DEFAULT_PROMPT
    from inference import Resident
    from adapter.eval_libero import format_views
    from loopedwam.data.text import TextCache
    from common import DATA
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    a=SimpleNamespace(device=torch.device('cpu'),action_horizon=8,noise_seed=42,text=TextCache(DATA/'text'))
    tl=SimpleNamespace(host=lambda *a:None,begin=lambda:None,mark=lambda k:None)
    b=benchprofile.instrument(tl)(copy.copy(a))
    with np.load(source_wave(0)[0],allow_pickle=False) as z:
        for size in (1,4):
            images=torch.stack([format_views([x,y]) for x,y in zip(z['agentview'][:size],z['wrist'][:size])])
            states=torch.as_tensor(z['states'][:size])
            prompts=[DEFAULT_PROMPT.format(task=task) for task in z['tasks'][:size]]
            original=Resident.inputs(a,images,states,prompts)
            observed=b.inputs(images,states,prompts)
            for x,y in zip(original,observed):
                assert x.dtype==y.dtype and x.numpy().tobytes()==y.numpy().tobytes()
            assert all(sha(x.numpy().tobytes())==NOISE for x in original[-1])
def arithmetic_check():
    plans=sealed(PLAN/'paths.json')
    t=0;allsets={};output={}
    mini=dict(b1=[dict(round=j,suite='test',task_id=0,episode=0,wave=0,slot=0,input_sha256='fixture') for j in range(120)])
    def call(k,sz,profile=False):
        nonlocal t
        t+=17
        start=t;t+=100000*len(k)+(t%500000)
        x=dict(start_ns=start,end_ns=t,case=k,batch=sz,hashes=dict(commands=['fixture']*sz,physical=['fixture']*sz))
        if profile:
            seq=benchprofile.layout(plans[k])
            assert len(seq)<96
            x['cuda_ms']=[[name,(i+1)*.003] for i,name in enumerate(seq)]
            x['cpu_ns']=[[k,start+i*5,start+i*5+2] for i,k in enumerate(['dispatch','images_state','prompt','lookup','gripper','terminal_sync',
                       'text_stack','mask_stack','noise_draw',*[str(j+1)+'.schedule_index' for j in range(plans[k]['N'])]])]
        return x
    for phase in PHASES:
        group=[]
        for j in range(nr(phase)):
            samples=[]
            for k in rotation(j):
                if phase=='profile4':
                    control=call(k,4)
                    row=dict(call(k,4,True),control=control)
                else:row=call(k,1,phase=='profile1')
                samples.append(row)
            group.append(dict(session='fixture',gpu=0,uuid='fixture',probe={'utc':'fixture'},round=j,samples=samples))
        allsets[phase]=group
    def publish(name,rows):
        buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        output[name]=list(csv.DictReader(io.StringIO(buf.getvalue())))
    with patch.object(stats,'write',publish),patch.object(stats,'allrounds',lambda k:allsets[k]),patch.object(stats,'digest',lambda p:'test'),patch.object(stats,'verified_round',lambda phase,j,sig:allsets[phase][j]),patch.object(stats,'sealed',lambda f:mini if f==MANIFEST else plans),patch.object(docs,'publish',lambda:None),patch('builtins.print'):
        stats.modules();stats.b1(40)
    with patch.object(independent,'csvrows',lambda name:output[name]):
        independent.check_plain(allsets['b1'],mini)
        independent.check_plain(allsets['b1'][:40],mini)
        independent.check_profile({1:allsets['profile1'],4:allsets['profile4']},allsets['b1'],mini,plans)
    flags=[]
    with patch.object(docs,'data',lambda name:output[name]),patch.object(docs,'read',lambda f:
            dict(device='test',session='fixture',pid=1,uuid='fixture',gpu=0,model_setup_ns=1,static_preparation_ns={'test':1},texts=[{'load_ns':1}])
            if Path(f).name=='setup.json' else dict(record=dict(session='fixture',probe={'sample':{},'utc':'test'}))),patch.object(docs,'store',lambda *a,**k:flags.append(True)):
        docs.publish()
    assert flags==[True]
if __name__=='__main__':
    before,items,waves=catalog()
    for path in CHECK.glob('path_gpu?_*json'):gate(int(path.stem[8]))
    input_check()
    arithmetic_check()
    print('CPU validation passed. Input parity, mask schedules, statistics, independent reconstruction, report formatting.')
