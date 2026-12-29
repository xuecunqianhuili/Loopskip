"""Use the byte-identical signed planner in verification mode only."""
from state19 import *
import plan19
plan19.OLD=OLD
plan19.verify(BENCH,P)
assert read(C/'assets.json')['items']['plan']['sha256']==sha(P/'schedule.json')
assert origin()['cursor']==cursor(SWITCH)[0]+sum(cursor(SWITCH)[1:])
assert read(C/'switch_action.json')['status']=='PASS' and read(C/'test_storage.json')['status']=='PASS'
a=np.array([rates(i) for i in range(SWITCH,END+1)],dtype=np.float64)
assert np.all(np.diff(a[:501],axis=0)>0) and np.all(np.diff(a[500:],axis=0)<0)
assert a[-1].tolist()==LR['final_lr'] and a[500].tolist()==LR['warm_lr']
out=P/'lr.npy'
if not out.exists():
    tmp=out.with_suffix('.tmp')
    with tmp.open('wb') as dst:np.save(dst,a);dst.flush();os.fsync(dst.fileno())
    os.replace(tmp,out);flushdir(P)
assert np.array_equal(np.load(out),a)
write(C/'plan_verified.json',dict(status='PASS',first_step=SWITCH,last_step=END,columns=['LoRA','head'],lr_sha256=sha(out),plan=sha(P/'schedule.json'),legacy_sha256=sha(P/'legacy_text_audit.json'),time=stamp()))
