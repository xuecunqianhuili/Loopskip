from common24 import *
import episode24 as ep
def native():
    d=FRESH/'checks/robocasa_gr1/pilot/native-fast-01'
    a=signed(d/'pass.json')
    check(a['status']=='PASS' and not a['scored'],'native comparison')
    x,y=[signed(d/(k+'.json')) for k in ['native','fast']]
    for key,run in [('native',x),('fast',y)]:
        check(sha(d/(key+'.json'))==a['runs'][key] and run['scored']==False,key)
        v=run['trace']; r=run['trajectory']
        check(v['mode']==key and v['steps']==r['steps']==len(v['controls'])==720 and len(r['plans'])==len(v['plans'])==60,key)
        check(r['commands']==[c['command'] for c in v['controls']] and any(float.fromhex(c['reward_hex'])>0 for c in v['controls'])==v['success']==r['success'],key)
    ep.compare(x['trace'],y['trace'],'controls plans poses steps termination success','native vs fast')
    for i,(p,q) in enumerate(zip(x['trajectory']['plans'],y['trajectory']['plans'])):
        ep.compare(p,q,'image state noise raw_sha256 chunk action',i)
    check(sha(FRESH/'src/simfast19.py')==a['code']['simfast19.py'],'render code')
    put('checks/native.json',dict(status='PASS',signature=ident(),source=str(d),checks=sha(d/'pass.json'),runs=a['runs'],success=x['trace']['success'],steps=720,plans=60),True)
def qualify():
    f=ep.receipt('P',ep.r.key(ep.r.roots(0,'engineering')[0]))
    if not f.exists():return False
    if not Path('checks/ready.json').exists():
        native()
        row=signed(f)
        ep.validate(row,signed(ep.s.tracefile(row['sim_trace'])))
        check(read('checks/history.json')['status']=='PASS' and sha('results/history.jsonl')==read('checks/history.json')['index_sha256'],'baseline')
        put('checks/ready.json',dict(status='PASS',signature=ident(),scored=False,engineering=str(f),files=fingerprint([f,'checks/native.json','checks/history.json','checks/assets.json']),created=now()),True)
    check(read('checks/ready.json')['signature']==ident(),'qualification')
    return True
if __name__=='__main__':native();print(qualify())
