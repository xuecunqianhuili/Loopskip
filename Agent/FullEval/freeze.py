from pathlib import Path
import hashlib,json,time,uuid,sys
ROOT=Path(__file__).resolve().parent;P=ROOT.parents[1];F=P/'experiments/2026-12-15/05-ten-hour'
S=['libero_spatial','libero_object','libero_goal','libero_10']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def make():
    wc=[(s.split()[1],s.split()[0]) for s in (ROOT/'raw/weights.sha256').read_text().splitlines()]
    w=dict(wc); targets={'j32':(0,1,32,10,'auto',.08,.16),'j8':(2,3,8,8,'auto',.08,.16),'act8':(2,3,8,8,'full30',.08,.16),'fast8':(2,3,8,8,'auto',.14,.28)}
    assert wc[0][1].startswith('c6eebce36a8f') and wc[1][1].startswith('73c4923781d8') and wc[2][1].startswith('617fd1a9ccd8') and wc[3][1].startswith('ac3f4f6df6c0')
    src={str(k.relative_to(ROOT)):sha(k) for k in sorted((ROOT/'work').rglob('*.py')) if 'tests' not in k.parts and 'outputs' not in k.parts}
    H=Path('/home/shared/RoboSIM/vla-evaluation-harness/src/vla_eval')
    api={str(k):sha(k) for k in sorted(H.rglob('*.py'))}
    text={str(t):sha(t) for t in sorted((P/'data/prepared/libero/text').glob('*.pt'))}
    for name,(ck,rt,h,e,video,l,u) in targets.items():
        path=ROOT/'plans'/f'{name}.json'
        if path.exists():continue
        checkpoint=P/wc[ck][0];router=P/wc[rt][0]
        argv=['--checkpoint',str(checkpoint),'--router',str(router),'--mode','router','--steps','2','--video-mode',video,'--epsilon',str(l),str(u),'--video-threshold','0.12','--dataset-stats','data/prepared/libero/dataset_stats.json','--text-cache','data/prepared/libero/text','--seed','42','--trials','50','--out',str(ROOT/'results'/name),'--tag',name,'--envs-per-gpu','4','--max-batch-size','4','--batch-wait-ms','15','--fast-render']
        tasks=[dict(suite=s,task=i,eval_id=uuid.uuid4().hex,episodes=list(range(50)),max_steps=700 if s=='libero_10' else 400) for i in range(10) for s in [S[0],S[3],S[1],S[2]]]
        plan=dict(name=name,argv=argv,seed=42,settling=30,H=h,E=e,N=2,checkpoint=str(checkpoint),router=str(router),student_sha256=wc[ck][1],router_sha256=wc[rt][1],epsilon=[l,u],video_mode=video,video_threshold=.12,precision='CUDA autocast BF16, FP32 weights',fixed_noise=True,ema=True,harness='0.8.1.dev3+ga7d3f9d7f',graphs=False,envs_per_gpu=4,max_batch_size=4,batch_wait_ms=15,tasks=tasks,source_files=src,harness_files=api,text=text,weights=w,created=time.time())
        with path.open('x') as f:json.dump(plan,f,indent=2)
        print(name,sha(path))
if __name__=='__main__':make()
