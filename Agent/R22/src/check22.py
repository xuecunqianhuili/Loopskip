"""Read-only recheck. Before release this reports missing stages without opening formal outcomes."""
import argparse
from common22 import *
import journal22 as journal, render22, sim22 as s

def main(args):
    phase_check()
    check(sources(args.assets)==read('plans/protocol.json'),'changed upstream')
    a=journal.index()
    receipt=read('checks/audit.json')
    evidence=read('checks/audit_archives.json')
    check(receipt['archive_identity']==evidence['archive_identity'] and evidence['roots']==1536,'archives')
    check(len({sig(s.slots(i)) for i in range(61)})==61,'plans')
    table=read('checks/model_plans.json')['plans']
    for i,v in enumerate(table):
        check(v['reads']==[[[x,s.PHYSICAL[x]] for x in row] for row in s.slots(i)],'independent masks')
    check(len(table)==61 and read('checks/budget_anchors.json')['gate_mismatches']==0,'CPU review')
    for v in DEV:
        if render22.passed(v):
            p=read(render22.receipt(v))
            t=signed(s.tracefile(p['trace']))
            check(sig(t)==p['trace'] and t['steps']==720 and len(t['plans'])==60,'renderer replay')
    totals={}
    expected=read('plans/preflight.json')['checks']
    for mode in ('null','U','F','S'):
        folder=Path('collection')/('checks' if mode in ('null','U') else '')/mode
        receipts=list(folder.glob('*.json'))
        for f in receipts:
            row=a[f.stem]
            if mode in ('null','U'):check(f.stem in expected,'unexpected validation key')
            journal.validate(row,mode,quick=not args.deep)
        totals[mode]=len(receipts)
    if Path('checks/preflight.json').is_file():journal.preflight(a)
    if totals['F'] or totals['S']:check(Path('checks/preflight.json').is_file(),'premature launch')
    if Path('checks/records.json').exists():
        rec=read('checks/records.json')
        check(rec['sha256']==sha('collection/records.jsonl') and totals['F']+totals['S']==receipt['queued'],'records')
        signature=rec.pop('signature')
        check(sig(rec)==signature,'record seal')
    ready=Path('checks/ready.json').exists()
    if Path('plans/deployment.json').exists():
        import release22
        release22.verify(ready)
    if ready:check(totals['F']+totals['S']==receipt['queued'],'incomplete labels')
    status=read('STATUS.json')
    print(json.dumps(dict(index='PASS',collection=ident(),verified=totals,deep=args.deep,
                     verified_sources=True,anchors=len(a),inherited=receipt['inherited_prefix'],
                     queued=receipt['queued'],stage=status['stage'],ready=ready,
                     matched_control=birth(status['control'])==status.get('birth') if status.get('control') else False),
                     ensure_ascii=False,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--assets',action='store_true')
    parser.add_argument('--deep',action='store_true')
    main(parser.parse_args())
