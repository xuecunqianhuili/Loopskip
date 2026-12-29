from base19 import *
def verified_requests(d,c,files):
    folder=A/'checks'/d
    entry=sha(A/'src/request19.py')
    import recovery19
    if d=='robocasa_gr1' and recovery19.resumed(d,c):
        proof=signed(folder/'static_instruction_equivalence.json')
        check(proof['source']==recovery19.source() and proof['entry']==entry and proof['weight']==model(d),'historical provenance')
        check(proof['direct_encodes']==2*len(proof['proof']) and all(x['independent']==x['repeat'] for x in proof['proof']),'text inputs')
        check(set(x['trial']['instruction'] for x in recovery19.frozen().values())<=set(proof['texts']),'text coverage')
    tested=set()
    for p in files:
        x=signed(p);uid=x['hardware']['uuid']
        check(x['route']=='E-'+c and x['domain']==d and x['plans'] and all(q.get('request_src')==entry and q.get('t5_calls')==1 for q in x['plans']),'cross-request memo')
        import placement19
        placement19.check_row(x)
        import parallel19
        parallel19.verify_row(x)
        if uid in tested:continue
        g=read(folder/'gates'/(uid+'.json'))
        rec=signed(folder/'request_gates'/(uid+'.json'))
        check(rec['status']=='PASS' and rec['reference']==sig(read(folder/'gate.json')) and rec['actual']==sig(g)
              and rec['tests']==sig(g['tests']) and rec['entry']==entry and rec['uuid']==uid,'device gate')
        tested.add(uid)
