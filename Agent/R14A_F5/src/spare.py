"""Use an additional inference slot only with substantial free space beyond existing workers."""
from fleet import *
def spare():
    d=scan()
    choices=[i for i,r in d.items() if r['free']>17500 and r['temp']<78]
    if choices:return max(choices,key=lambda i:(d[i]['free']-50*d[i]['util'],i))
def run(mode):
    if mode=='b1':
        import b1,b1_verify
        with (D/'runtime/b1.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if not b1.DEST.exists():
                i=spare()
                if i is None:raise SystemExit(75)
                with (D/f'runtime/gpu{i}.spare.lock').open('a') as s:
                    fcntl.flock(s,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    b1.run(i)
            b1_verify.verify()
    else:
        from offmatrix import completed,mutex
        assert mode=='extra'
        from overnight import deadline
        with mutex('runtime/extra.lock'):
            while time.time()+2200<deadline and not completed('extra',240):
                if completed('core',240) and (CHECK/'offline.json').exists():
                    i=spare()
                    if i is not None:
                        from offrun import run as compute
                        with mutex(f'runtime/gpu{i}.spare.lock'):
                            print(now(),'admitted extra',i,flush=True)
                            compute(i,'extra',False)
                        break
                time.sleep(65)
            if completed('extra',240):
                for script in ('offstats','offverify','report14'):
                    subprocess.run([sys.executable,'src/'+script+'.py'],check=True)
if __name__=='__main__':run(sys.argv[1])
