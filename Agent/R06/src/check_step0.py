from common import *
from devices import now
from evaluate import directory,db_path,finish,result_path,rows
from behaviour import commands,behavior,average
from history import old

def check():
    numeric=read(C/'step0_parity.json')
    case='Step0'
    plan=read(OUT/'plans/Step0.json')
    assert canonical(plan['config'])==plan['id']
    hist=old('B0_N5')[1]
    results=[]; events=[]; ref=[]; matches=wins=0; previous=[]
    for job in plan['jobs']:
        assert job['suite']=='libero_10' and job['count']==5
        finish(case,job,plan['id'])
        obj=read(result_path(case,job))
        assert obj['errors']==0
        for ep in obj['episodes']:
            key=job['suite'],job['task'],ep['episode']
            base=hist[key]
            assert base['hash']==ep['initial_state_sha256']
            x=commands(db_path(case,job),ep['eid'],ep['steps'],ep['action_sha256'])
            y=commands(base['db'],base['eid'],base['steps'],base['sha'])
            assert len(x)>=100 and len(y)>=100
            results.append(behavior(x[:100])); ref.append(behavior(y[:100]))
            wins+=int(ep['success']);matches+=int(base['sha']==ep['action_sha256'])
            path=directory(case,job)/'traces'/f"{ep['eid']}.jsonl"
            y_tr=Path(base['db']).parent/'traces'/f"{base['eid']}.jsonl"
            batches=lambda p:[json.loads(line)['inference_batch'] for line in p.read_text().splitlines()[:10]]
            order=[l for l in range(100) if (x[l]!=y[l]).any()]
            previous.append(dict(task=job['task'],episode=ep['episode'],b0_batch=batches(y_tr),historical_gap10=float(abs(x[:10]-y[:10]).max()),first_diff=order[0] if order else 100,current_batch=batches(path)))
            for event in path.read_text().splitlines()[:10]:
                events.append(json.loads(event))
    save(C/"step0_historical.json",previous)
    assert len(results)==50 and len(events)==500
    gaps={k:max(v[k] for v in events) for k in ('first','ten','pre_sign')}
    sample=average(results); paired=average(ref)
    ratio=sample['boundary_mse']/paired['boundary_mse']
    data=dict(observed=sample,historical_B0_N5_same_50=paired,ratio=ratio,calls=len(events),
              wins=wins,trials=len(results),matched_stabilized=len(results),matching_trajectory_hashes=matches,
              maximum_absolute_error=gaps,device_ids=sorted(set(v['physical'] for v in events)),
              wall=read(LOG/'eval_Step0_times.json'),method='BF16 comparison using identical observations; first ten replans per episode')
    passed=max(gaps.values())<1e-3 and sample['boundary_mse']<.008 and 0.5<ratio<1.5
    numeric.update(closed_loop=data,status='PASS' if passed else 'BLOCKED',checked_utc=now())
    save(C/'step0_parity.json',numeric)
    print(numeric)
    assert passed
    with (OUT/'audit_architecture.md').open('a') as f:
        print(f"""
## Gate 1 通过

P0 权重 SHA256 为 `{read(C/'P0_export.json')['sha256']}`。双侧均为 30 个独立物理块，逐参数核验与对应来源数值相等且存储地址独立。FP32、eval、TF32 关闭，真实双视图示范窗口 0、1 上的最大误差依次为 {numeric['unmerged_vs_official']}。LoRA 合并误差 {numeric['merge']}，重载误差 {numeric['reload']}。主体参数 {numeric['without_adapters']['total']:,}，含 LoRA {numeric['base_and_adapters']['total']:,}，可训 {numeric['base_and_adapters']['trainable']:,}，其中视觉 76,677,120、动作 41,287,680。VAE 另计 {numeric['vae']:,}，冻结 UMT5 使用已核验文本缓存。

Long 10×5 自检成功 {wins}/50，稳定哈希 50/50，实际轨迹哈希与历史相同 {matches}/50。首 100 控制步共 500 次重规划，同输入、同批 BF16 的首动作与前 10 步物理动作最大误差分别为 {gaps['first']:.8g}、{gaps['ten']:.8g}。首六维重规划边界均方 {sample['boundary_mse']:.8f}，相同 50 初态历史值 {paired['boundary_mse']:.8f}。详见 checks/step0_parity.json。
""",file=f)
if __name__=='__main__': check()

