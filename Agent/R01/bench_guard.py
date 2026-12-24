"""Run negative controls on in-memory copies of completed development ledgers."""
from unittest.mock import patch
import bench_export as exporter
from bench_query import native,root

def reject(change, label):
    original=exporter.lines
    seen=[]
    def modified(path):
        rows=original(path)
        if path.name=='plans.jsonl':
            change(rows)
            seen.append(True)
        return rows
    try:
        with patch.object(exporter,'lines',modified):
            exporter.export_one('B1')
    except AssertionError:
        assert seen
        print(label,'rejected')
    else:
        raise RuntimeError(f'Undetected invalid case: {label}')

def cross_session(rows):
    rows[0]['commands'],rows[-1]['commands']=rows[-1]['commands'],rows[0]['commands']

if __name__=='__main__':
    plan,path,items,rows,errors=native(root/'B1')
    assert len(rows)==2 and not errors
    exporter.export_one('B1')
    print('baseline verified')
    reject(cross_session,'wrong_session_command')
    reject(lambda r:r[0].update(physical_step=1),'off_by_one_plan')
    reject(lambda r:r[0].update(action_gears=[4,6]),'wrong_second_gear')
    reject(lambda r:r[0].update(batch=2),'fabricated_batch_count')
