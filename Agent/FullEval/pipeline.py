"""Keep the already verified process pool warm across independently audited plans."""
import os,time,sys,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from evaluator import acquire,read,plan,run,R,emit,sha
def await_release(name):
    until=time.monotonic()+2700
    emit('waiting_for_audit',target=name)
    marker=R/'raw'/('admit_'+name+'.json')
    while time.monotonic()<until:
        if (R/'raw/close').exists() or (R/'raw/finish').exists() or (R/'raw'/('stop_'+name)).exists():return False
        if marker.exists():
            data=read(marker)
            assert data['admit']==name and data['plan']==sha(R/'plans'/(name+'.json'))
            for prior in ['j32','j8']+(['act8'] if name=='fast8' else []):
                file=R/data['evidence'][prior]
                evidence=read(file)
                assert evidence['name']==prior and (evidence['complete_verified'] and evidence['reached_1970'] is False or
                   prior=='act8' and evidence['mode']=='partial' and evidence['total']['fail']>=31 and
                   evidence['total']['verified']==evidence['total']['sql_valid'] and not evidence['issues'].get('error',0))
            return True
        time.sleep(10)
    return False
def main():
    g=os.environ['CUDA_VISIBLE_DEVICES']
    assert g in '012345' and len(g)==1
    hold=acquire(R/'raw'/('resident_'+g+'.lock'));assert hold
    assert read(R/'raw'/('smoke_'+g+'.json'))['inference']['inference_batch']==2
    with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as pool:
        for name in sys.argv[1:]:
            assert name in ('j32','j8','act8','fast8')
            if name in ('act8','fast8') and not await_release(name):break
            assert (R/'raw'/('pre'+str(plan(name)['H'])+'.json')).exists()
            run(name,pool)
            import torch,gc
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
