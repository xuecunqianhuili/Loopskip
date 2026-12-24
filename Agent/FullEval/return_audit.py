"""Reconcile a second independent export with the frozen master, including overlap with pilot 05."""
import collections,csv,io,json
from pathlib import Path
from evaluator import R,read,save,sha
def review(rows):
    stamp=(R/'raw/return_check').read_text().strip()
    result={}
    info=read(R/'status.json')
    history={(q['suite'],int(q['task']),int(q['init'])):q for q in csv.DictReader((R/'history/episodes.csv').open()) if q['run']=='05' and q['included']=='1'}
    assert len(history)==200
    paired=[]
    for row in rows:
        n=row['config']
        log=R/f'logs/return_{n}_{stamp}.log'
        entry=read(log);s=Path(entry['output'])/'summary.json'
        a=read(s);prior=read(R/read(R/f'raw/{n}_verified.json')['evidence'])
        assert all(a[k]==prior[k] for k in ['total','suites','plan_ok','summary_ok','complete_verified','reached_1970','n_databases','predict_batch_histogram'])
        assert a['framework_errors']==a['duplicate_submissions']==a['unresolved_framework_errors']==0
        assert a['total']['verified']==a['total']['hash_match']==row['valid']==a['n_native_submissions']
        assert not a['issues'].get('error') and a['total']['success']==row['success']
        epfile=s.parent/'episodes.csv'
        eps=[e for e in csv.DictReader(epfile.open()) if e['status']!='missing']
        assert len(eps)==len({(e['suite'],e['task'],e['episode']) for e in eps})==row['valid']
        assert set(int(e['task']) for e in eps)==set(range(10 if row['complete'] else 5))
        if n=='j32':
            for r in eps:
                k=(r['suite'],int(r['task']),int(r['episode']))
                if k in history:
                    h=history[k];assert h['initial_state_sha256']==r['initial_state_sha256']
                    paired.append([*k,r['initial_state_sha256'],int(h['success']),int(r['status']=='success'),h['eval_id'],r['eval_id']])
        result[n]=dict(summary=str(s.relative_to(R)),summary_sha256=sha(s),episodes_sha256=sha(epfile),db=a['n_databases'],verified=len(eps),state_match=a['total']['hash_match'])
        info['runs'][n].update(phase='complete_verified' if row['complete'] else 'stopped_after_failure_budget',verdict=row['verdict'],seconds=row['wall_s'],rate=row['valid_per_h'],eta=None,verification=result[n],active={})
    assert len(paired)==200
    dest=R/'raw/05_against_j32.csv'
    with dest.open('w') as fp:
        wr=csv.writer(fp);wr.writerow(['suite','task','init','initial_state_sha256','old_success','now_success','old_eval_id','now_eval_id']);wr.writerows(paired)
    counts=collections.Counter((x[4],x[5]) for x in paired)
    result['pilot']={f'{i}{j}':counts[i,j] for i in range(2) for j in range(2)}
    result['pilot']['file']=str(dest.relative_to(R))
    result['pilot']['sha256']=sha(dest)
    result['hash_log']=f'logs/hashes_{stamp}.log'
    assert (R/result['hash_log']).read_text().count(': OK')==13
    info.update(completed=True,terminal='No active FullEval worker',last_inference_end=read(R/'raw/fast8_verified.json')['finish'])
    save(R/'status.json',info)
    return result
