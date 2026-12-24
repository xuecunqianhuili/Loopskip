"""Compare the four FullEval configurations to evidence predating this round."""
from pathlib import Path
import json
from archive import HERE,FIVE,ROOT,EMA,ROUTER,filehash,read_json,rel
from census import csv_records
from inventory import R02,ORIG,H8,J8

def check():
    prior=read_json(HERE/'status.json')
    hashes={x['path']:x['sha256'] for x in csv_records(HERE/'weights.csv')}
    old_plan=prior['original_eval_plans']
    source=FIVE/'source/iteration.py'
    assert prior['source_sha256'][rel(source)]==filehash(source)
    assert '"--mode", "router", "--video-mode", "auto", "--steps", "2", "--epsilon", "0.08", "0.16"' in source.read_text()
    old=prior['archived_config']['epoch2_joint_balanced_n2']
    full=read_json(HERE/'controls.json')['R02_jointfull']
    ans={}
    for key,student,router,h,e,thresholds,mode in [
        ('j32',EMA,ROUTER,32,10,[.08,.16],'auto'),
        ('j8',H8,J8,8,8,[.08,.16],'auto'),
        ('act8',H8,J8,8,8,[.08,.16],'full30'),
        ('fast8',H8,J8,8,8,[.14,.28],'auto')]:
        path=HERE.parent/'plans'/f'{key}.json'
        plan=read_json(path)
        assert plan['name']==key and (plan['H'],plan['E'],plan['N'])==(h,e,2)
        assert plan['epsilon']==thresholds and plan['video_mode']==mode and plan['video_threshold']==.12
        assert plan['ema'] and plan['fixed_noise'] and plan['seed']==42
        assert plan['student_sha256']==hashes[rel(student)] and plan['router_sha256']==hashes[rel(router)]
        assert Path(plan['checkpoint'])==student and Path(plan['router'])==router
        if key=='j32':
            assert old['checkpoint'][0]==plan['checkpoint'] and old['router'][0]==plan['router']
            assert old['epsilon']==plan['epsilon'] and old['video_mode']==mode and old['steps']==2
            evidence=[rel(source)]
        if key=='act8':
            evidence=list(full)
            for f in evidence:
                was=read_json(ROOT/f)
                assert filehash(ROOT/f)==full[f]['sha256']
                assert was['thresholds']==thresholds+[.12] and was['device']=='CPU'
                assert str(student) in was['weights'] and str(router) in was['weights']
            file=R02/'work/r02_infer.py'
            assert filehash(file)==prior['source_sha256'][rel(file)]
            assert "if v=='Joint'" in file.read_text() and "'full30'" in file.read_text()
            evidence.append(rel(file))
        if key in ('j8','fast8'):
            item=old_plan[0 if key=='j8' else 3]
            assert filehash(ROOT/item['plan'])==prior['source_sha256'][item['plan']]
            args=item['args']
            val=lambda k:args[args.index('--'+k)+1]
            assert ROOT/val('checkpoint')==student and ROOT/val('router')==router
            assert args[args.index('--epsilon')+1:args.index('--epsilon')+3]==list(map(str,thresholds))
            assert (val('steps'),val('seed'),val('mode'),val('video-mode'))==('2','42','router',mode)
            evidence=[item['plan']+'#'+str(1 if key=='j8' else 4)]
        ans[key]={'plan':rel(path),'sha256':filehash(path),'historical_sources':evidence,
                  'student_sha256':plan['student_sha256'],'router_sha256':plan['router_sha256'],
                  'H':h,'E':e,'N':2,'epsilon':thresholds,'video_mode':mode}
    return ans

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Enable assertions')
    print(json.dumps(check(),indent=2))
