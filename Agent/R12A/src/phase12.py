"""One finite CPU/GPU phase. Never leave a policy allocated while waiting on R11."""
from base12 import *
from protocol12 import *
from manage12 import complete_g1,launchable,spawn,g1,gate_dir
from run12 import run,progress
from shards12 import table,records
from package12 import build,release,file_info
from report12 import report
from handoff12 import accepted,compare_gate,Drift
from independent12 import verify
import sys, subprocess, traceback
def run_cpu(script,*args):
    subprocess.run([sys.executable,'-B',str(OUT/'src'/script),*args],check=True)
def prepare():
    if not (OUT/'plans/index.json').exists():
        status(stage='INDEXING')
        run_cpu('index12.py')
    plan_hashes()
    if not (OUT/'cache/views/ready.json').exists():
        status(stage='DECODING')
        run_cpu('views12.py')
    if not (OUT/'checks/G0.json').exists():
        status(stage='G0_VERIFY')
        run_cpu('checkdata12.py','seek');run_cpu('checkdata12.py','verify')
    if not (OUT/'checks/probe.json').exists():run_cpu('probe12.py')
    save('plans/gate_batches.json',select_batches())
def no_gpu(stage,**extra):
    status(stage=stage,devices=[],workers={},additional_worker=None,shared_gpu_0=None,ETA=None,
           recovery='bash reproduce_commands.sh resume',R11=state11(),**extra)
def handle_m1():
    from extract12 import gaps
    spec=version('C3')
    outstanding=gaps(spec)
    if outstanding:
        for d in launchable():
            if d['free']<24200:continue
            status(stage='FEATURES_DURING_M1',devices=[d],blocked=['M1 acceptance'])
            rc=spawn('extract12',[spec['version'],d['i']],d,'vision').wait()
            assert rc in (0,75)
            break
    todo=gaps(spec)
    pending=table(spec,False)
    if pending:
        p=OUT/'checks'/spec['version']/f'M1-wait-{len(pending)}.json'
        if not p.exists():save(p,verify(spec,'SAB',False))
    no_gpu('PENDING_M1',blocked=['R11 merged M1 acceptance'],outstanding_feature_batches=sum(b-a for s,a,b in todo))
    report('PENDING_M1',detail='R11 已启动修复，C3 动作分片已暂停。保留已提交候选，等待通过验收的 M1。')
def complete(spec,routes):
    v=spec['version']
    done=table(spec,True,recover=True)
    if len(done)!=sum(read('plans/index.json')['batches'].values()):return False
    assert all(set(routes)<=set(m['routes']) for m in done.values())
    return True
def stage():
    prepare()
    st=state11()
    if st.get('stop'):
        no_gpu(st['stop'],blocked=[st['stop']]);return
    if st.get('pending'):return handle_m1()
    spec=version(st['model']);v=spec['version'];routes=st['routes']
    old=read('STATUS.json')
    if old.get('current_version')!=v:
        status(current_version=v,progress={},routes=routes,summary=None,verified_at_epoch=None,blocked=[],R11=st)
    if not complete(spec,routes):
        if not run(spec,routes):
            no_gpu('R11_CHANGED',blocked=['new R11 phase'])
            return
    if st['model']!=state11()['model'] or routes!=state11()['routes']:
        no_gpu('R11_CHANGED',blocked=['selection updated'])
        return
    progress(spec,routes,{},'CANDIDATE_VALIDATION')
    result_path=build(spec,routes)
    obj=read(result_path)
    assert obj['status']=='CANDIDATES_VERIFIED'
    old=read('STATUS.json')
    verified=old.get('verified_at_epoch') if old.get('summary')==file_info(result_path) else time.time()
    no_gpu('CANDIDATES_VERIFIED',summary=file_info(result_path),verified_at_epoch=verified or time.time(),blocked=[])
    evidence=accepted(spec)
    if not evidence:
        if st['decision']=='locked42':description='已按 R11 的 42 锁定收窄候选，仍需完整 R12_handoff、R11 最终验收及最终入口重放。'
        else:description='R11 尚未完成权重与 Fast 的唯一锁定、完整 R12_handoff 和最终验收。保留候选，等待最终入口重放。'
        report('CANDIDATES_READY_PENDING_R11',result_path,description)
        no_gpu('CANDIDATES_READY_PENDING_R11',blocked=[description],next_check_bjt=now(time.time()+180))
        return
    phase='locked-'+evidence['handoff_sha256'][:16]
    if not g1(spec,routes,phase):
        no_gpu('R11_CHANGED',blocked=['final lock changed']);return
    no_gpu('FINAL_REVIEW',blocked=[])
    # A candidate-to-final numerical discrepancy invalidates the affected shard.
    # Keep all previous bytes. Re-run the same observation through the verified
    # resident and require every X, prediction, command and error to match again.
    try:
        compare_gate(spec,routes,phase,records(v))
    except Drift as mismatch:
        for path in records(v):
            m=read(path)
            if m['split']==mismatch.split and m['first']<=mismatch.batch<m['end']:
                bad=local(OUT/'checks'/v/'drift'/phase/path.name)
                if bad.exists():raise
                log('logs/recovery.jsonl',dict(reason='locked entry mismatch',field=mismatch.item,batch=mismatch.batch,split=mismatch.split,marker=digest(path)))
                os.rename(path,bad);fsdir(bad.parent);fsdir(path.parent)
                break
        else:raise
        if not run(spec,routes):
            no_gpu('R11_CHANGED',blocked=['lock changed during repair'])
            return
        compare_gate(spec,routes,phase,records(v))
        result_path=build(spec,routes)
        no_gpu('FINAL_REVIEW',summary=file_info(result_path),verified_at_epoch=time.time(),blocked=[])
    final=release(spec,result_path,evidence,phase)
    result=evidence['status']
    message='R11 锁定组合与最终入口复验通过。' if result=='READY' else 'R11 的 43 复核不匹配，保留锁定组合和诊断，禁止自动改选。未开放默认入口。'
    no_gpu(result,release_at_epoch=time.time(),release=file_info(final),blocked=[] if result=='READY' else [message])
    report(result,result_path,message,final)
if __name__=='__main__':
    try:
        with lock('runtime/manager.lock'):stage()
    except Exception as exc:
        log('logs/errors.jsonl',dict(message=repr(exc),trace=traceback.format_exc()))
        traceback.print_exc()
        old=read('STATUS.json')
        ref=old.get('summary')
        if ref and state11().get('handoff'):
            report('HANDOFF_CONFLICT',ref['path'],'R11 最终记录或重放存在冲突，已停止自动发布。详见 logs/errors.jsonl。')
        raise
