from paths19 import *
import r19lib as lib
def gate(cpu=False):
    lib.configure()
    if cpu:torch.set_num_threads(4)
    else:
        check(os.getenv('R19A_LEASE') and torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid)==os.environ['CUDA_VISIBLE_DEVICES'],'lease')
    m=LiberoE('cpu' if cpu else 'cuda:0')
    inputs=lib.reuse_inputs()
    args=lib.prepare(inputs[:1] if cpu else inputs)
    results={}
    for c in CASES:
        row=spec(c)
        for mode in ('explicit','traversal'):
            t=Audit(m.net,c)
            y=t.run(lambda:m.plan(c,args,mode))
            e=t.freeze()
            cmd=lib.commands(y)
            e.update(physical=describe(y),control=describe(cmd[:,:10]))
            if mode=='explicit':row.update(evidence=e)
            else:check(row['evidence']==e,('path mismatch',c))
        row.update(byte_equal=True,reference='explicit physical table' if c=='BS2-42' else 'official native '+str(SCHEDULE[c]))
        if not cpu and c in ('F60','U36'):
            row['historical']=[lib.verify_reuse(c,m.plan(c,lib.prepare(lib.reuse_inputs(mask))),mask) for mask in (0,1,2)]
        results[c]=row
        print(now(),c,'matched',flush=True)
    check({r['evidence']['tensors']['noise']['sha256'] for r in results.values()}=={describe(args[-1])['sha256']},'noise mismatch')
    out=dict(status='CPU_ONLY' if cpu else 'PASS',domain='libero',uuid=os.environ['CUDA_VISIBLE_DEVICES'],time=now(),B=len(args[-1]),E=10,
             inputs=[describe(a) for a in args],paths=results,weight=model('libero'),source_sha256=sha(A/'src/paths19.py'))
    write(A/'checks/libero'/('cpu.json' if cpu else 'gate.json'),out,seal=not cpu)
if __name__=='__main__':gate('--cpu' in sys.argv)
