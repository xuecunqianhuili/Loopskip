"""Compare all R14B historical trajectory replays. No score fitting or new rollouts."""
import sys
from rev_raw import (OUT, A, REUSED, CHECK, P, TIMES, CFG, PL, RES, DESIGN, HIST_SPEC, read,
                     save, digest, canonical, spec_for, mask_table, check_fields, inspect_wave,
                     Journal, replay)
FIELDS=('suite','task_id','episode','initial_state','initial_state_sha256','first_frame_sha256',
        'rgb_sha256','input_sha256','plans','plan_sha256','raw_plan_sha256','commands','action_sha256',
        'steps','requests','terminal','success','slot','wave','active_slots','call_trace','model','model_sha256',
        'noise_sha256','env_seed','noise_seed','protocol_sha256','topology_sha256','d','N','steps_slots','action_blocks')
TARGETS={'F36':(1719,345),'L30':(1670,324),'F150':(1941,472)}


def confirm_archive(c):
    file=CHECK/f'rev_archive_{c}.json'
    proof=read(file)
    cache=OUT/f'cache/review/archive_{c}.json'
    original=A/f'checks/rev_raw_{c}.json'
    check_fields(proof,status='PASS',case=c,episodes=2000,waves=500,audit_sha256=digest(OUT/'src/rev_archive.py'),
                 cache_sha256=digest(cache),archive_audit=digest(original))
    assert proof['cache_sha256']==read(original)['cache_sha256']
    assert (proof['success'],proof['long_success'])==TARGETS[c]
    data=read(cache)
    assert len(data['rows'])==2000 and len(data['devices'])==500
    assert sum(x['success'] for x in data['rows'])==proof['success']
    assert sum(x['success'] for x in data['rows'] if x['suite']=='libero_10')==proof['long_success']
    return proof,data


def compare(case):
    assert case in ('F36','L30')
    proof,_=confirm_archive(case)
    spec,plan,trace=spec_for(case)
    checked=[]
    journal=Journal()
    cross={}
    oldspec=proof['spec']
    for w in P['repeat']:
        source=A/f'recordings/{case}/wave_{w:03d}.json'
        target=CHECK/f'repeat/{case}/replay/wave_{w:03d}.json'
        wave,items,times=inspect_wave(target,case,spec,trace,w,'replay',cross)
        journal.inspect(case,wave,'replay',w)
        prior=read(source)
        assert canonical(prior['rows'])==prior['sha256'] and prior['execution']['signature']==oldspec
        def comparables(entry):
            return [{k:r[k] for k in FIELDS} for r in entry['rows']]
        x,y=comparables(prior),comparables(wave)
        assert canonical(x)==canonical(y),(case,w,[(i,k) for i,(a,b) in enumerate(zip(x,y)) for k in FIELDS if a[k]!=b[k]])
        checked.append(dict(wave=w,history_sha256=digest(source),raw_sha256=digest(target),matched_sha256=canonical(x),
                            gpu=wave['execution']['physical']['gpu'],requests=sum(r['requests'] for r in items)))
    result=dict(status='PASS',case=case,episodes=32,excluded=32,differences=0,history_sha256=digest(CHECK/f'rev_archive_{case}.json'),
                spec=spec,history_spec=oldspec,fields=list(FIELDS),evidence=checked,missing=['separate proprio hash','normalized action hash'],
                equivalent='prior input_sha256 incorporates float32 proprio, RGB, language, step, contact delta. All planning boundaries checked.',
                replays_sha256=digest(__file__))
    file=CHECK/f'replay_{case}.json'
    if file.exists(): assert result==read(file)
    else: save(file,result)
    return result


def qualify(case):
    proof,data=confirm_archive(case)
    if case=='F150':
        replay()
        check_fields(read(CHECK/'rev_history.json'),status='PASS',episodes_sha256=proof['sources']['episodes'])
    else:
        compare(case)
    data['design']=mask_table(case)[0]
    save(CHECK/f'rev_raw_{case}.json',dict(status='PASS',case=case,episodes=2000,waves=500,archive=digest(CHECK/f'rev_archive_{case}.json'),
                                        replay=digest(CHECK/f'replay_{case}.json'),sources=proof['sources'],design=data['design']))
    return data


if __name__=='__main__':
    for name in sys.argv[1:] or ['F36','L30']:
        qualify(name)
        print('PASS',name,'8 replay waves, 500 archive waves')
