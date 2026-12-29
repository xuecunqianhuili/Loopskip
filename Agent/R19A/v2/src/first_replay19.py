"""Record the four excluded native-service traces against the fresh-request reruns; never alter eligibility."""
from base19 import *
def proof():
    d='robocasa_gr1';out=A/'checks'/d
    base=out/'initial_native_prompt'
    evidence={}
    for c in ['P42','BS2-42']:
        for k in ['000-000','000-001']:
            key=c+'/'+k
            p=Path(c)/'rows'/(k+'.json')
            fresh=A/'results'/d/p
            if not fresh.exists():continue
            x=signed(fresh);y=signed(base/p)
            check(x['pairing_key']==y['pairing_key'],'changed initial identity in '+key)
            keys=['raw_sha256','action','image','state','noise','chunk','executed']
            mismatches={field:[i for i,(a,b) in enumerate(zip(x['plans'],y['plans'])) if a[field]!=b[field]] for field in keys}
            evidence[key]=dict(excluded_sha=sha(base/p),fresh_sha=sha(fresh),identity=x['pairing_key'],
              t5_calls=sum(t['t5_calls'] for t in x['plans']),fresh_requests=len(x['plans']),excluded_requests=len(y['plans']),
              steps=x['steps'],command_trace_equal=x['commands']==y['commands'],field_mismatches=mismatches)
    write(out/'first_replay.json',dict(compared=len(evidence),excluded_are_scored=False,checks=evidence))
if __name__=='__main__':proof()
