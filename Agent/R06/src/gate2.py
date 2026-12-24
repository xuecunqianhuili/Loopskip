"""Pre-P2 gate. Optimizer updates here are discarded before the DDP trial."""
from common import *
from devices import require,now
from model06 import load_model,counts
from step0 import strict,sample,compare,errors
from collections import Counter
import torch

def attach_checks(net):
    calls=Counter()
    hooks=[]
    def check(name,expected):
        def observe(m,args,out):
            assert torch.is_grad_enabled()==expected,(name,expected)
            calls[name]+=1
        return observe
    for side,blocks in [('v',net.video.blocks),('a',net.action.blocks),('second',net.blocks_16_21_r2)]:
        for i,b in enumerate(blocks):
            train=side=='second' or (side=='a' and i>=21)
            for key in 'qkv':
                p=getattr(b.self_attn,key)
                hooks.append(p.register_forward_hook(check(f'{side}.{i+1}.{key}',train)))
            if side=='second':
                hooks.append(b.cross_attn.k.register_forward_hook(check(f'{side}.{i+1}.text',True)))
    return calls,hooks

def gradients(net):
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.params().values())
    assert not any(p.grad is not None for p in net.mot.parameters())
    loop=net.loop
    grads={name:m.B.grad.norm().item() for name,m in net.loras().items()}
    return dict(B_re=loop.B_re.weight.grad.norm().item(),e2=loop.e2.grad.norm().item(),
                b2=loop.b2.grad.norm().item(),lora_B_fro=sum(v*v for v in grads.values())**.5,
                lora_by_matrix=grads)

def check():
    assert read(C/'step0_parity.json')['status']=='PASS'
    init=base()
    assert read(C/'base.json')['sha256']==read(C/f'{init}_export.json')['sha256']
    require(int(os.environ['R06_GPU']))
    strict()
    b,z=sample('cuda')
    net=load_model(init,'cuda')
    with torch.no_grad(): reference=compare(net,b,z)
    net.adapters('P2').eval()
    assert all(p.requires_grad is False for p in net.mot.parameters())
    assert all(m.B.count_nonzero()==0 for m in net.loras().values())
    assert not net.loop.e2.count_nonzero() and not net.loop.B_re.weight.count_nonzero()
    assert torch.equal(net.loop.b2.sigmoid(),torch.full_like(net.loop.b2,.5))
    note=dict(utc=now(),source=init,source_sha256=read(C/'base.json')['sha256'],counts=counts(net),tf32=False,
              fp32=True,dropout_for_parity=False,first_round=[16,21],second_slots=[16,17,18,19,20,21],
              beta_initial=.5,test_learning_rate=.0002,updates_discarded=True)
    with torch.no_grad():
        note['k1']=errors(reference,compare(net,b,z,1))
        note['k2']=errors(reference,compare(net,b,z,2))
    assert max(note['k1'].values())==0 and max(note['k2'].values())<1e-5
    net.train()
    opt=torch.optim.AdamW(list(net.params().values()),lr=.0002,betas=(.9,.95),weight_decay=.01,eps=1e-8,fused=True)
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        calls,hooks=attach_checks(net)
        loss,delta=net(b)
        for h in hooks:h.remove()
        assert len(calls)==(30+30+6)*3+6 and set(calls.values())=={1}
        (loss/len(z)).backward()
        grad=gradients(net)
        grad.update(loss=loss.item()/len(z),delta=delta.item()/len(z),projection_counts=dict(calls))
        note[f'backward{i+1}']=grad
        if i==0:
            assert min(grad['B_re'],grad['e2'],grad['lora_B_fro'],min(grad['lora_by_matrix'].values()))>0
            opt.step()
        else:
            assert grad['b2']>0
    with torch.no_grad(): note['k1_after_update']=errors(reference,compare(net.eval(),b,z,1))
    assert max(note['k1_after_update'].values())==0
    note.update(status='PASS',no_grad_video_and_1_21=True)
    save(C/'p2_gate.json',note)
    print(note)
    with (OUT/'audit_architecture.md').open('a') as f:
        g=note['backward1']
        print(f"""
## Gate 2 通过

底座为 {init}，SHA256 `{note['source_sha256']}`。初始 K=1 与 K=2 最大差分别为 {max(note['k1'].values())}、{max(note['k2'].values())}，试更新后 K=1 仍逐位相同。首步 B_re、e₂、全部 B_lora 的梯度范数为 {g['B_re']:.6g}、{g['e2']:.6g}、{g['lora_B_fro']:.6g}。第二步 b₂ 梯度范数 {note['backward2']['b2']:.6g}。逐模块 hook 证实视觉 30 层和动作 1–21 首轮无梯度，视觉 K、V 每层投影一次。第二轮六层与冻结后段保留反传图。测试更新未写入训练。P2 可训 {note['counts']['trainable']:,}，详见 checks/p2_gate.json。
""",file=f)

if __name__=='__main__':
    try: check()
    except Exception:
        import traceback
        save(C/'p2_gate.json',dict(status='BLOCKED',utc=now(),trace=traceback.format_exc()))
        raise

