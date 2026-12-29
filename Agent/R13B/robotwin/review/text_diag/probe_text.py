"""CPU-only official description replay for signed RoboTwin clean adjust_bottle inputs."""
from pathlib import Path
import ast, hashlib, importlib.util, json, os, random, re, sys
import numpy as np
import yaml

here=Path(__file__).resolve().parent
D=here.parents[1]
A=D.parents[1]/'R13A'
T=A/'vendor/twin/RoboTwin'
S=Path('/home/shared/RoboSIM/RoboTwin/simulator')
V=A/'env/twin/lib/python3.10/site-packages'
sid='e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==here

def sha(b): return hashlib.sha256(b).hexdigest()
def digest(x): return sha(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def read(p):
    r=json.loads(p.read_bytes())
    assert digest(r['data'])==r['sha256']
    return r['data']
def code(t): return sha(t.read_bytes())
def np_hash():
    alg,w,k,g,c=np.random.get_state()
    return digest([alg,w.tolist(),k,g,c])

def native(root):
    src=root/'description/utils/generate_episode_instructions.py'
    spec=importlib.util.spec_from_file_location('generate_episode_instructions',src)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.random is random
    return m

def clean_inputs(seed):
    # Only the NumPy calls in the locked clean setup are replayed, never simulator physics.
    # _base_task.py:82,134, camera/camera.py:98,100,188,213.
    np.random.seed(seed)
    np.random.uniform(low=0,high=0)
    for cam in cams:
        np.random.randn(3)
        np.random.uniform(low=0,high=0)
    # adjust_bottle.py:13-18, utils/rand_create_actor.py:24-36.
    tag=np.random.randint(0,2)
    model=np.random.choice([13,16])
    np.random.uniform(*[[-.12,-.08],[.08,.12]][tag])
    np.random.uniform(-.13,-.08)
    np.random.uniform(.752,.752)
    for lim in [0,0,.4]: np.random.uniform(-lim,lim)
    return {'{A}':f'001_bottle/base{model}','{a}':['left','right'][tag]}

def replay(root,isolated,perturb=0,reverse=False):
    gen=native(root)
    random.seed(42)
    if isolated:
        gen.random=random.Random(42)
    records=[]
    for i,(seed,expected) in enumerate(zip(seeds,history)):
        p=clean_inputs(seed)
        if reverse:
            p=dict(reversed(list(p.items())))
        if i==4:
            # A CPU-only counterfactual. Do not import or run a GPU planner.
            for _ in range(perturb):
                assert eval(PRM,{'random':random,'no_path_idx':[0]})==0
        state=digest(gen.random.getstate())
        nph=np_hash()
        cand=gen.generate_episode_descriptions('adjust_bottle',[p],100)[0]['unseen']
        assert len(cand)==100 and np_hash()==nph
        npstate=np.random.get_state()
        ref=np.random.RandomState(0)
        ref.set_state(npstate)
        idx=int(ref.choice(len(cand)))
        text=str(np.random.choice(cand))
        assert cand[idx]==text
        records.append(dict(trial=i,scene_seed=seed,episode_info=p,python_before=state,
                            python_after=digest(gen.random.getstate()),numpy_before=nph,
                            numpy_after=np_hash(),unseen_sha256=digest(cand),choice=idx,text=text,
                            prior_candidates=[j for j,t in enumerate(cand) if t==expected],
                            replay_candidates=[j for j,t in enumerate(cand) if t==repeat[i]]))
    return records

if __name__=='__main__':
    cams=yaml.safe_load((T/'assets/embodiments/aloha-agilex/config.yml').read_text())['static_camera_list']
    assert [c['name'] for c in cams]==['head_camera','front_camera']
    plans=D/'plans/eval'/sid/'full'
    old=[read(plans/f'000-{i:03d}.json') for i in range(5)]
    seeds=[p['scene_seed'] for p in old]
    history=[p['instruction'] for p in old]
    assert seeds==[4300001,4300003,4300004,4300005,4300007]
    path=D/'logs/eval'/sid
    def accept(log):
        lines=re.findall(r'^accepted (\d+) (\d+) (.*) ([0-9a-f]{64})$',(path/log).read_text(),re.M)[:5]
        assert len(lines)==5
        for i,(j,s,t,h) in enumerate(lines):
            assert (int(j),int(s),h)==(i,seeds[i],old[i]['initial_id'])
        return [t for j,s,t,h in lines]
    assert accept('gpu3-full-0-None-1798283975186479826.log')==history
    repeat=accept('gpu3-full-0-None-1798287319453087284.log')
    assert history[:4]==repeat[:4] and history[4]!=repeat[4]
    files=['description/utils/generate_episode_instructions.py','description/task_instruction/adjust_bottle.json',
           'description/objects_description/001_bottle/base13.json','description/objects_description/001_bottle/base16.json',
           'envs/adjust_bottle.py','envs/robot/robot.py','envs/robot/planner.py','envs/camera/camera.py','envs/utils/rand_create_actor.py']
    checks={k:code(T/k) for k in files}
    assert checks=={k:code(S/k) for k in files}
    prm=V/'curobo/graph/prm.py'
    assert code(prm)==code(A/'vendor/twin/curobo/src/curobo/graph/prm.py')
    lines=prm.read_text().splitlines()
    assert lines[203].strip()==lines[385].strip()=='idx = random.choice(no_path_idx)'
    PRM=compile(ast.Expression(ast.parse(lines[203].strip()).body[0].value),str(prm),'eval')
    clean=replay(T,False)
    alt=replay(T,False,2)
    isolated=replay(T,True,2)
    assert clean==replay(T,True)==isolated==replay(S,False)==replay(T,False,reverse=True)
    assert clean[:4]==alt[:4] and clean[4]['text']!=alt[4]['text']
    assert clean[4]['numpy_before']==alt[4]['numpy_before'] and clean[4]['choice']==alt[4]['choice']
    assert clean[4]['prior_candidates'] and clean[4]['replay_candidates']
    # hash seed and physical source path deliberately absent from this deterministic result
    print(json.dumps(dict(cpu_only=True,versions=dict(numpy=np.__version__,python=sys.version.split()[0]),
         hashes=checks,prm_sha256=code(prm),history=history,history_resume=repeat,
         diagnostic_note='No historical Python or NumPy state snapshots. Counterfactual below is not a reconstruction of planning history.',
         clean=clean,extra_two_prm_choices_trial4=alt[4],rng_isolation_bitwise_equal=(isolated==clean),
         source_path_and_param_order_equal=True),indent=2,sort_keys=True))
