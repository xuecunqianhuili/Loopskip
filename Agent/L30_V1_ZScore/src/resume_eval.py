"""Continue after a completed baseline without redoing any normal episodes."""
import os
import fcntl
import traceback
from common import OUT, read, digest, eval_labels, save, CASES, STATS, STEPS
from controller import CHECK, EASY, stage, record, run_many
from post_train import evaluate_remaining
from analysis30 import collect


def check_inputs():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    trained = read(OUT / 'training/M1/done.json')
    accepted = read(CHECK / 'training_acceptance.json')
    assert accepted['status'] == 'PASS' and accepted['step'] == trained['step'] == STEPS
    assert trained['finite'] and not trained['unused'] and trained['config']['cards'] == list(range(8))
    assert accepted['ema_sha256'] == trained['ema_sha256'] == digest(trained['ema_path'])
    assert accepted['stats_file_sha256'] == digest(STATS)
    assert accepted['latency_sha256'] == digest(OUT / 'latency_benchmark.json')
    assert accepted['eval_cases'] == eval_labels()
    assert eval_labels()[0] == 'B0_N5'
    return eval_labels()[1:]


def schedule(cases):
    assert os.environ.get('TMUX')
    assert all(CASES[c][0]=='M1' for c in cases)
    completed = []
    queue = []
    for c in ['B0_N5', *cases]:
        if (OUT / 'results' / c / 'summary.json').is_file():
            d, episodes = collect(c)
            assert d['sqlite_checked'] == 40 and len(episodes) == 2000
            completed.append(c)
        else:
            assert c != 'B0_N5'
            queue.append(c)
    stage('M1_QUEUE', cases=queue, completed=completed)
    if queue:
        run_many([('preplan_'+c, [EASY,'src/evaluate.py',c,'--plan'],os.environ.copy()) for c in queue])
        plans = [read(OUT / f'plans/{c}.json') for c in queue]
        ema = read(OUT / 'training/M1/done.json')['ema_sha256']
        assert all(len(p['jobs'])==40 and p['config']['sha256']==ema for p in plans)
        save(CHECK / 'queue.json', dict(cases=queue, completed=completed, cards=list(range(8)),
             ema_sha256=ema, plans={c:p['id'] for c,p in zip(queue,plans)}))
    evaluate_remaining(list(range(8)), queue)


def locked(cases):
    with (CHECK / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            schedule(cases)
        except BaseException as exc:
            traceback.print_exc()
            record('controller_error', error=repr(exc), traceback=traceback.format_exc())
            old = read(CHECK/'stage.json')
            stage('STOPPED',error=repr(exc),prior=old.get('label'))
            raise


if __name__ == '__main__':
    assert read(CHECK/'stage.json')['label']=='STOPPED'
    locked(check_inputs())
