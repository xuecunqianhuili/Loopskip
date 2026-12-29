import time,sys,os
from sim20 import probe,progress,ROOT,P,digest,read,A,sig,save
if __name__=='__main__':
    gpu=int(sys.argv[1]);dev=next(x for x in read(A/'checks/devices.json') if x['id']==gpu)
    os.environ['CUDA_VISIBLE_DEVICES']=dev['uuid']
    while not (P/'sim_roots/000.json').is_file():time.sleep(3)
    start=time.time();print(time.ctime(),'start probe',gpu,flush=True)
    obs,text,s=probe(dev)
    print(time.ctime(),'probe success',gpu,sig(s),round(time.time()-start,1),flush=True)
    save(ROOT/'checks'/f'sim_probe{gpu}.json',dict(status='PASS',uuid=dev['uuid'],scene=sig(s),
         protocol=digest(P/'protocol.json'),entry=digest(ROOT/'src/simbridge20.py')))
