from driverf import *
import signal
stops={3624314:'masterf',2797403:'phase10',3076977:'g4dispatch',2399841:'rollingf',1229645:'precheckf'}
for pid,script in stops.items():
    p=Path('/proc')/str(pid)
    while p.exists():
        assert p.stat().st_uid==os.getuid() and (p/'cwd').resolve()==OUT
        cmd=(p/'cmdline').read_bytes().decode().split(chr(0))
        assert cmd[:2]==[os.environ['TRAIN'],f'src/{script}.py']
        if script!='masterf' and (p/f'task/{pid}/children').read_text().strip():
            time.sleep(1);continue
        log('retire_fixed.jsonl',dict(utc=now(),pid=pid,cmd=cmd))
        os.kill(pid,signal.SIGTERM)
        print('retired R10F fixed supervisor',pid,script)
        break
stage('DYNAMIC_PREP','已保留自检提交文件，启动同波异卡验证')
