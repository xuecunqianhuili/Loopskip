from masterf import *
def workflow(mode):
    if mode=='verify':return pipeline('verify')
    subprocess.run(['sha256sum','-c','plans/locked.sha256'],check=True)
    if good('final_validation'):
        assert digest(OUT/'RETURN.md')==read(C/'final_validation.json')['report_sha256']
        return
    if not busy('watch'):job('watch',[TR,'src/watchf.py'])
    assert all(good(k) for k in ('train','G0','G1','G2','G3','first12','merge_F5','merge_C5'))
    check()
    while busy('TRANSFER'):time.sleep(1)
    if not (P/'dynamic.json').exists():run('TRANSFER',[EA,'src/dynlaunch.py'],'验证跨卡迁移')
    cfg=read(P/'design.json')
    for case in cfg['reference']+cfg['formal']:
        if good('G4_'+case):continue
        run('EVAL_'+case,[EA,'src/dynpool.py','case',case],'按完整波次动态领取自检与计分任务')
        assert good('G4_'+case)
    assert good('G4')
    pipeline('verify')
if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('resume','eval','verify')
    with (RUN/'run.lock').open('a+') as lk:
        try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('R10F 动态评测主控已启动');sys.exit(0)
        save(RUN/'supervisor.json',dict(utc=now(),pid=os.getpid(),mode=mode,pgid=os.getpgrp(),script_sha256=digest(__file__)))
        try:workflow(mode)
        except BaseException as err:
            traceback.print_exc()
            stage('BLOCKED','核查原始证据，按完整波次恢复',reason=repr(err))
            raise
