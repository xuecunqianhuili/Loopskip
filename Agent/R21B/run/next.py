def advance(M):
    import importlib
    from pathlib import Path
    import fleet,executor
    from evalproto import read,canonical,atomic
    importlib.reload(fleet)
    importlib.reload(executor)
    from proceed import advance as proceed
    for f in sorted(Path('plans/queue').glob('*.json')):
        out=Path('checks/queue',f.name)
        if out.exists():continue
        item=read(f);z=item['spec']
        assert canonical(z)==item['signature']
        M.update(batch=f.stem)
        if z['type']=='waves':
            units=[(k,w) for w in z['waves'] for k in z['cases']]
            ok=fleet.start_phase(M,z['stage'],units)
        else:ok=executor.command(M,z)
        if not ok and f.stem=='003b_risk':
            import time
            if time.time()>=M.deadline-13.5*3600 and not Path('run/drain').exists():
                missing=[list(pair) for pair in units if not fleet.evalb.target(z['stage'],*pair).is_file()]
                atomic(out,dict(status='RESOURCE_CUTOFF',signature=item['signature'],finished=M.bj(),missing=missing))
                continue
        if not ok:
            import time
            M.update(stage='DEADLINE' if time.time()>=M.deadline-120 else 'PAUSED')
            M.pulse();return
        atomic(out,dict(status='PASS',signature=item['signature'],finished=M.bj()))
    proceed(M)
