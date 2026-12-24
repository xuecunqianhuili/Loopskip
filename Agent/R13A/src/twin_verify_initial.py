"""Recalculate content fingerprints and physical-card sample deltas for the two input probes."""
import csv, hashlib,json
from pathlib import Path
from datetime import datetime
import numpy as np
OUT=Path(__file__).resolve().parents[1]
def main():
    evidence=[]
    for log in sorted((OUT/'logs').glob('twin_probe-*.log')):
        lines=log.read_text().splitlines()
        rows=[json.loads(x[len('STEP0_INPUT '):]) for x in lines if x.startswith('STEP0_INPUT ')]
        if not rows:continue
        assert len(rows)==1
        row=rows[0]
        directory=Path(next(x.split(' ',1)[1] for x in lines if x.startswith('RAW ')))
        meta=directory/'input.json'
        assert hashlib.sha256(meta.read_bytes()).hexdigest()==directory.name
        source=json.loads(meta.read_text())
        assert source['obs']==row['obs'] and source['info']==row['meta'] and source['instruction']==row['instruction']
        assert hashlib.sha256(source['instruction'].encode()).hexdigest()==row['instruction_sha256']
        with np.load(directory/'input.npz',allow_pickle=False) as z:
            assert set(z.files)=={'head_camera','left_camera','right_camera','state'}
            for name in z.files:
                arr=z[name]
                summary=row['obs']['joint_action']['vector'] if name=='state' else row['obs']['observation'][name]['rgb']
                assert summary['shape']==list(arr.shape) and summary['dtype']==str(arr.dtype)
                assert summary['min']==float(arr.min()) and summary['max']==float(arr.max())
                assert summary['sha256']==hashlib.sha256(arr.tobytes()).hexdigest()
        stats=list(csv.reader(log.with_suffix('.csv').read_text().splitlines()))
        free=[int(x[2]) for x in stats]
        times=[datetime.strptime(x[0],'%Y/%m/%d %H:%M:%S.%f') for x in stats]
        row.update(path=str(directory.relative_to(OUT)),log=str(log.relative_to(OUT)),physical_free_delta_MiB=free[0]-min(free),seconds_sampled=(times[-1]-times[0]).total_seconds())
        evidence.append(row)
        print(row['task'],row['condition'],row['physical_free_delta_MiB'],row['seconds_sampled'])
    assert {row['condition'] for row in evidence}=={'clean','randomized'} and len({row['task'] for row in evidence})>=2
    target=OUT/'checks/twin_initial/verified.json'
    stage=target.with_suffix('.tmp')
    stage.write_text(json.dumps(evidence,ensure_ascii=False,sort_keys=True,indent=1)+'\n')
    stage.replace(target)
if __name__=='__main__':main()
