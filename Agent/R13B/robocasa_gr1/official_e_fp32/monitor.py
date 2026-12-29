"""Observe one official GR1 revision without controlling GPU workers or computing partial scores."""
import time,traceback
import protocol as p
import metrics as m
from protocol import D,R,L,locked,read,maybe,write,require,stamp,os,Path
s=read(R/'eval_E.json')['sig']
out=D/'STATUS.json'
def status(stage,**kw):
    item=dict(time=stamp(),sid=s,pid=os.getpid(),stage=stage,expected=1200,**kw)
    write(out,item)
    print(item["time"],stage,item.get('verified'),item.get('workers'),item.get('error',''),flush=True)
def monitor():
    doc=p.validate(s,False)
    require(doc['model']['candidate']=='E','official only')
    checks=p.root("cold",s)
    root=p.root("full",s)
    data={}
    named={L.logid(q['cell'],q['trial']):q for q in p.full_rows()}
    require(len(named)==1200,'layout')
    while True:
        state=read(R/'baseline.json')
        require(state.get('sig',s)==s,'foreign controller')
        stage=state['stage']
        if stage in ('UNSTABLE','BLOCKED','PAUSED'):
            status(stage,error=state.get('why','')[-1400:],verified=len(data))
            return
        if stage!='COMPLETE':
            require(Path('/proc',str(state['pid'])).exists(),'controller absent')
        jobs={i:[t['kind'],t['cell'],t['pid']] for i,t in state.get('services',{}).items()}
        receipts={d.name:dict(reset=len(list(d.glob('reset-*.json'))),step0=len(list((d/'step0').glob('*.json'))),cold=len(list((d/'C').glob('*.json'))),certified=(d/'gate.json').exists()) for d in checks.glob("GPU-*")}
        files={x.stem:x for x in (root/'C').glob('*.json')}
        require(data.keys()<=files.keys()<=named.keys(),'files missing or unexpected')
        if files.keys()-data.keys():
            primary=L.load(checks/'primary.json')
            noise=L.load(p.gate(s,primary)/'gate.json')['cases'][0]['noise']
            for name in sorted(files.keys()-data.keys()):
                trial=named[name]
                scene=L.load(p.plan(s)/'full'/(name+'.json'))
                p.check_reset(name,scene)
                rec=L.load(files[name])
                m.check_record(rec,L.trialkey(trial,scene),s,'full',None,noise)
                m.check_accel(rec)
                m.authorize(s,rec['hardware'],primary)
                data[name]=rec['queries']
        if stage=='COMPLETE':
            require(len(data)==1200,'not complete')
            full=L.load(root/'absolute.json')
            require(full=={k:v for k,v in read(root/'report.json').items() if k!='excluded'},'report')
            require(full['sig']==s and full['n']==1200,'report identity')
        status(stage,phase=state.get('phase'),controller=state.get('pid'),workers=jobs,gates=receipts,verified=len(data),graph_replays=sum(data.values()),target_scene_verified='003-001' in data,episodes_per_hour=state.get('episodes_per_hour'),eta_s=state.get('eta_s'),report=state.get('report'))
        if stage=='COMPLETE':return
        time.sleep(30)
if __name__=='__main__':
    with locked(R/'monitor.lock',False):
        try:monitor()
        except Exception as exc:
            traceback.print_exc()
            status('MONITOR_ERROR',error=str(exc)[:1300])
            raise
