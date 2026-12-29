from base19 import *
def main():
    with locked(CONTROL/'controller.lock',False):
        write(CONTROL/'pid.json',dict(pid=os.getpid(),start=stamp()))
        while True:
            start=time.monotonic()
            try:
                ob=snapshot()
                if (B/'src/cycle19.py').exists():
                    p=subprocess.run([sys.executable,'-B','src/cycle19.py'],cwd=B,timeout=155)
                    if p.returncode:print('cycle rc',p.returncode,stamp())
                else:
                    for d in [*DOMAINS,'']:
                        write(B/d/'STATUS.json',dict(pid=os.getpid(),heartbeat=stamp(),stage='CPU_PREPARATION',gpu_uuid=[],borrowed=[],demand=2 if d else 4,training_step=10850,samples_s=None,eta=None,inventory=ob))
            except Exception:traceback.print_exc()
            time.sleep(max(3,(15 if any(CONTROL.glob('*.active')) else 65)-(time.monotonic()-start)))
if __name__=='__main__':main()
