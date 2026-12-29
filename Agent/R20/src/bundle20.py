from common20 import *
def check_pack(final):
    stamp=read('checks/packed.json')
    receipt=signed('checks/sim_pack.json')
    check(stamp['status']==receipt['status']=='PASS' and receipt['N']==4608 and
          stamp['pack_sha']==sha('checks/sim_pack.json') and receipt['roots']==sha('plans/sim_roots.json'),'simulation receipt')
    check(stamp['sim_sha']==receipt['labels']==sha('labels/sim.npz'),'packed label signature')
    check(sha('weights/initial.pt')==receipt['initial']==read('checks/gate.json')['files']['weights/initial.pt'],'initial Gate signature')
    if final:
        fit=read('checks/fit.json')
        for name,h in fit['files'].items():check(sha(name)==h,'calibration source '+name)
        check(fit['files']['labels/sim.npz']==stamp['sim_sha'],'signed calibration inputs')
def calibrate():
    check_pack(False)
    subprocess.run([sys.executable,'-Bu','src/router_fit.py','calibrate'],check=True)
    check_pack(True)
def audit_demo():
    d=json.loads(subprocess.check_output([sys.executable,'-B','src/router_audit.py','--demo-only']))
    check(d['status']=='PASS' and d['test'] is False and d['calibration'] is None,'independent demonstration audit')
    put('checks/initial_audit.json',d,True)
def audit():
    check_pack(True)
    d=json.loads(subprocess.check_output([sys.executable,'-B','src/router_audit.py']))
    check(d['status']=='PASS' and d['test'] is False,'independent source')
    put('checks/router_audit.json',d,True)
def archives():
    text=subprocess.check_output([sys.executable,'-Bu','src/simarchive20.py']).decode()
    print(text,flush=True)
    n=sum(1 for k in ('u','null','123') for p in (D/'collection'/k).glob('*.json'))
    check(f'PASS 1536 mother archives 92160 boundaries {n} branches'==text.strip().splitlines()[-1],'archive coverage')
    put('checks/archives.json',dict(status='PASS',roots=1536,plans=92160,replays=n,source=sha('src/simarchive20.py'),report=sig(text)),True)
def pack():
    import sim20 as s
    r=s.pack()
    check(r['N']==4608 and r['status']=='PASS','branches incomplete')
    put('checks/packed.json',dict(sim_sha=sha('labels/sim.npz'),pack_sha=sha('checks/sim_pack.json'),status='PASS'),True)
def seal():
    check_pack(True)
    check(read('checks/archives.json')['status']=='PASS','archive audit')
    a=read('checks/router_audit.json')
    check(a.get('status',a.get('data',{}).get('status'))=='PASS','independent training audit')
    check(read('checks/fit.json')['status']=='PASS','ridge')
    from fleet20 import seal_info
    b=seal_info();ref=sha('checks/reload_ref.json');devices={}
    for p in sorted(Path('checks').glob('formal-*.json')):
        row=read(p)
        check(all(row[k]==v for k,v in b.items()) and row['reload']==ref,'cold replay')
        devices[row['uuid']]=sha(p)
    check(len(devices)>=2,'cross GPU')
    put('checks/seal.json',dict(**b,devices=devices,reload=ref,fit=sha('checks/fit.json'),audit=sha('checks/router_audit.json'),packed=sha('checks/packed.json'),archives=sha('checks/archives.json'),
        sources={k:sha('src/'+k+'.py') for k in ['model20','fleet20','router20','sim20','simbridge20','text20']}),True)
if __name__=='__main__':{'pack':pack,'archives':archives,'seal':seal,'audit':audit,'audit_demo':audit_demo,'calibrate':calibrate}[sys.argv[1]]()
