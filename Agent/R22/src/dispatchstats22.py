"""Per-window operational evidence, independent of labels and success rates."""
from common22 import *
from collections import Counter
from datetime import datetime,timezone
from statistics import median

def summarize(s):
    now=time.time()
    rows={}
    for line in Path('logs/commits.jsonl').read_bytes().splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if r['mode'] not in ('F','S','Adaptive','Shuffle') or r['path'].startswith('collection/engineering/'):continue
        if not (D/r['path']).is_relative_to(D/'collection'):continue
        rows[r['path']]=r
    recent=[r for r in rows.values() if now-1200<r['ts']<=now]
    text=[];serve=[]
    for r in recent[-12:]:
        if not Path(r['path']).is_file():continue
        episode=signed(r['path'])
        for q in episode['plans']:
            if q['replay']:continue
            txt=q.get('prepare_text_s',0)
            text.append(txt);serve.append(q['seconds']-txt)
    samples=[]
    with Path('logs/samples.jsonl').open('rb') as f:
        f.seek(max(0,f.seek(0,2)-1500000))
        for l in f:
            try:v=json.loads(l)
            except ValueError:continue
            if v['ts']>now-1200:samples.append(v['sample'])
    last=s.get('active_lanes',0)
    cards={}
    for i,g in s['gpus'].items():
        free=g['free'];room=s['headroom'][i]
        cards[i]=dict(free=free,unrealized=g['guard']-s['safety_mib']+g.get('pending_ours',0),
                      peer=g['peer_extra'],fluctuation=g.get('live_peak_extra'),local=g.get('pending_ours'),
                      safety=s['safety_mib'],usable=room,
                      min_free=min([free]+[x['gpus'][i]['free'] for x in samples if i in x.get('gpus',{})]))
    def rate(start,end):
        return sum(now-start<r['ts']<=now-end for r in rows.values())*3600/(start-end)
    return dict(ts=now,collection=ident(),stage=s['stage'],supervisor=s['control'],status_age=now-s['ts'],
                time_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(timespec='seconds'),
                lanes_before=samples[0]['active_lanes'] if samples else last,lanes=last,
                max_lanes=max([last]+[a['active_lanes'] for a in samples]),active_cores_spare=s['idle_cores'],
                ready_pids={k:j['pid'] for k,j in s['jobs'].items()},unique_verified=s['real_done'],
                formal=s['formal'],group_verified=s['formal_verified'],errors_pending=s.get('retry_keys'),
                last_20m=len(recent),by_mode=dict(Counter(r['mode'] for r in recent)),per_hour=rate(1200,0),
                last_10m_rate=rate(600,0),prior_10m_rate=rate(1200,600),cards=cards,
                median_text_with_wait_ms=median(text)*1e3 if text else None,
                median_model_with_wait_ms=median(serve)*1e3 if serve else None,
                measured_requests=len(serve),next_costs=s['private_budget_mib'],egl_charges=s.get('egl_classes'))
def main():
    with lock('capacity_report') as ok:
        if not ok:return
        while True:
            s=read('STATUS.json')
            if s.get('shared_dispatch'):
                row=summarize(s)
                put('state/dispatch_report.json',row)
                log('logs/dispatch_reports.jsonl',report=row)
                print(canon(row),flush=True)
            if s.get('stage')=='complete' or '--follow' not in sys.argv:break
            time.sleep(max(1,1200-((time.time()-1798467633)%1200)))
if __name__=='__main__':main()
