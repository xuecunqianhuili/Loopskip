"""Derive a B4-only independent verifier from the unmodified final-run validator."""
from pathlib import Path
from guard import read,digest
assert read('plans/code.json')['src/verify.py']==digest('src/verify.py')
s=Path('src/verify.py').read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace("timer=read(ck/'timing.json')","timer=read(ck/'b4.json')")
replace("    test(timer['warmup']>=20 and len(timer['ms'])>=100 and timer['observations'] and timer['devices'] and timer['peak_bytes']>0,(i,'B1'))",
"""    test(timer['devices']==[d['uuid'] for d in topology] and timer['peak_bytes']>0,(i,'B4'))
    test(repeat['episodes']==112 and repeat['workers']==7 and repeat['first']==repeat['second'],(i,'G3 comparison'))
    test(len(repeat['keys'])==112 and len(set(map(tuple,repeat['keys'])))==112,(i,'G3 samples'))
    test(set((plan[4*w+j]['suite'],plan[4*w+j]['worker'],j) for w,j in repeat['keys'])==set(product(SUITES,range(7),range(4))),(i,'G3 slots'))""")
replace("    fp=Path('results')/i/'episodes.jsonl'", """    test(sig==repeat['signature']==gate['signature']==read(ck/'structure.json')['signature'],(i,'gate signature'))
    fp=Path('results')/i/'episodes.jsonl'""")
replace("b1_observations=timer['observations'],b1_warmup=timer['warmup'],b1_count=len(timer['ms']),b1_scope=timer['scope']","b1_status='PENDING_EXCLUSIVE'")
replace("('b1_ms',timer['ms']),","")
replace("checks/final_validation.json","checks/b4_validation.json")
replace("        test(len({t['b1_observations'] for t in cost})==1,'B1 inputs')","        test(len(cost)==17,'B4 cost inputs')")
replace("        raw={};data={};cost=[];ok={};expected=None","""        code_files=read('plans/code.json')
        test(h(code_files)==code and all(digest(k)==v for k,v in code_files.items()),'frozen sources')
        raw={};data={};cost=[];ok={};expected=None;frames=None""")
replace("            test(state==expected,(i,'paired state'))","""            test(state==expected,(i,'paired state'))
            current_frames=[r['first_frame_hash'] for r in rows]
            if frames is None:frames=current_frames
            test(frames==current_frames,(i,'paired first frame'))
            print('B4 checked',i,len(rows),flush=True)""")
replace("return_sha256=digest('RETURN.md'),","first_frame_mismatches=0,g3_compared=112*17,g3_mismatches=0,b1='PENDING_EXCLUSIVE',")
replace("Checks raw episodes against wave commits and recomputes CSVs.","B4 only. Checks raw episodes against wave commits and recomputes CSVs. Does not check B1 or declare COMPLETE.")
s+="\nif __name__=='__main__':\n    print(validate()['status'])\n"
p=Path('review/verify_b4.py')
if p.exists():assert p.read_text()==s
else:
    with p.open('x') as f:f.write(s)
