"""Observe this terminal F run and verify committed prefixes. Never score an incomplete test."""
from protocol import *
import metrics as m
import traceback
sid=read(R/'eval_F.json')['sig']
doc=validate(sid,False)
require(doc['model']['candidate']=='F','wrong model')
rows=full_rows()
names={L.logid(t['cell'],t['trial']):t for t in rows}
require(len(names)==10000,'fixed count')
gate_root=root('cold',sid)
out=root('full',sid)/'C'
audit={}
bank={}
old_sid='e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422'
def publish(snapshot):
    write(D/'STATUS.json',snapshot)
    print(stamp(),snapshot['stage'],snapshot.get('phase'),snapshot.get('verified'),snapshot.get('workers'),snapshot.get('why','')[:180],flush=True)
    # The legacy dashboard watches these two files. Retain its last immutable
    # state and leave all original manifests, results and drift evidence intact.
    live=TRAINING_ROOT/'run'
    with locked(live/'event.lock'):
        state=read(live/'stage.json')
        old=read(live/'eval.json')
        if old.get('sig') not in (old_sid,sid,"fed283fb8a1db1fa863069d6aa2d719a087a27d34a85fc07c7435de1e5858dd8","79810f79fa560d1db2d83f671ea0d46b36c63f45feddafad992e4842ac5d1e10","b5506d746ea8cf258b935cee4c81d87b4ecbcf9b78c4309fd92632103540de93"):return
        if old.get('sig')==old_sid:
            require(old['stage']=='UNSTABLE' and state['stage']=='BLOCKED','legacy job is active')
            for name in ['eval','stage']:
                L.seal(D/'review'/old_sid/(name+'.json'),read(live/(name+'.json')))
        state.update(beijing=stamp(),stage=snapshot['domain_phase'],evidence=str(D/'STATUS.json'),recovery=snapshot,
                     previous_eval=str(D/'review'/old_sid/'eval.json'))
        state.pop('blocker',None)
        if state['stage']=='BLOCKED':state['blocker']=snapshot.get('why') or snapshot['stage']
        write(live/'eval.json',dict(snapshot,committed=snapshot['verified'],pid=snapshot.get('controller'),time=snapshot['beijing']))
        write(live/'stage.json',state)
def monitor():
    while True:
        s=read(R/'eval.json')
        if s['stage']=='PRECHECK':
            time.sleep(4);continue
        require(s['sig']==sid,'controller changed')
        if s['stage'] in ('RUNNING','WAITING'):
            require(Path('/proc',str(s['pid'])).exists(),'controller absent')
        files={x.stem:x for x in out.glob('*.json')}
        require(audit.keys()<=files.keys()<=names.keys(),'foreign or missing rows')
        primary=L.load(gate_root/'primary.json') if (gate_root/'primary.json').exists() else None
        if files.keys()-audit.keys():
            proof=L.load(gate(sid,primary)/'gate.json')
            noise=proof['cases'][0]['noise']
            for key in sorted(files.keys()-audit.keys()):
                t=names[key]
                scene=L.load(plan(sid)/'full'/(key+'.json'))
                prev=bank.get(t['cell'])
                require(t['trial']==(0 if prev is None else prev['replay']['trial']+1),'non-contiguous prefix')
                validate_scene(t,scene,prev)
                rec=L.load(files[key])
                require(rec['scene_sha256']==L.digest(scene),'unbound result')
                m.check_record(rec,L.trialkey(t,scene),sid,'full',None,noise)
                m.check_accel(rec)
                m.authorize(sid,rec['hardware'],primary)
                bank[t['cell']]=scene
                audit[key]=rec['queries']
        if s['stage']=='COMPLETE':
            require(len(audit)==10000 and read(s['report'])['sig']==sid and read(s['report'])['n']==10000,'completion mismatch')
        phase=s.get('phase')
        domain='BLOCKED' if s['stage'] in ('BLOCKED','UNSTABLE','PAUSED') else 'DONE' if s['stage']=='COMPLETE' else 'GATES' if phase=='GATES' else 'EVAL'
        workers={i:dict(pid=v['pid'],kind=v['kind'],cell=v['cell'],rep=v.get('rep'),renderer=(v.get('renderer') or {}).get('id'),episodes=v.get('episodes')) for i,v in s.get('services',{}).items()}
        receipts={q.name:dict(step0=len(list(q.glob('step0/*.json'))),cold=len(list(q.glob('C/*.json'))),interrupt=len(list(q.glob('interrupted/*.json'))),resume=len(list(q.glob('resumed/*.json'))),certified=(q/'gate.json').exists()) for q in gate_root.glob('GPU-*')}
        gr=maybe(OUT/'robocasa_gr1/official_e_fp32/STATUS.json',{})
        snap=dict(beijing=stamp(),sig=sid,controller=s.get('pid'),monitor=os.getpid(),candidate='F',domain_phase=domain,stage=s['stage'],phase=phase,
            primary=primary,workers=workers,gr1=dict(stage=gr.get('stage'),verified=gr.get('verified'),workers=list(gr.get('workers',{}))),
            checks=receipts,verified=len(audit),expected=10000,graph_replays=sum(audit.values()),target_scene_verified='000-004' in audit,
            why=s.get('why','')[-1400:],eta_s=s.get('eta_s'),episodes_per_hour=s.get('episodes_per_hour'),report=s.get('report'),
            command=str(D/'reproduce_commands.sh'),details=str(D/'RETURN.md'),gpu=s.get('gpu_snapshot',[]),disk_free_gib=shutil.disk_usage(D).free>>30)
        publish(snap)
        if domain in ('BLOCKED','DONE'):return
        time.sleep(30)
if __name__=='__main__':
    with locked(R/'monitor.lock',False):
        try:monitor()
        except Exception as exc:
            traceback.print_exc()
            write(R/'monitor_error.json',dict(time=stamp(),sig=sid,why=str(exc)))
            raise
