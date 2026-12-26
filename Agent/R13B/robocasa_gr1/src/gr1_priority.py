from gr1_common import BASE, FOLDERS, ROOT, dump, json, log
import numpy as np

def priority():
    plans=BASE/'plans'
    samples=[i*1000+e for e in (0,500,999) for i in range(24)]
    order=dict.fromkeys(samples)
    phases={'samples':len(order)}
    if (plans/'schedule.json').is_file():
        sched=json.loads((plans/'schedule.json').read_bytes())
        windows=np.load(plans/'windows.npy',mmap_mode='r',allow_pickle=False)['episode']
        assert sched['bench']=='robocasa_gr1' and windows.shape[1]==sched['batch']==128
        def add(array):
            order.update(dict.fromkeys(map(int,array.reshape(-1))))
        add(windows.reshape(-1)[np.load(plans/'rms.npy',allow_pickle=False)])
        phases['rms']=len(order)
        cal=[sched['probe_zero_based'],*sched['calibration_zero_based']]
        add(windows[cal])
        phases['calibration_probe']=len(order)
        add(windows)
        phases['training']=len(order)
    order.update(dict.fromkeys(i*1000+e for e in range(1000) for i in range(24)))
    assert len(order)==24000 and min(order)==0 and max(order)==23999
    return list(order),phases

def sort_files(files):
    episodes,phases=priority()
    dump(BASE/'run/priority.json',dict(episodes=episodes,phases=phases))
    log('episode ranks',phases)
    rank={e:k for k,e in enumerate(episodes)}
    tasks={f:t for t,f in enumerate(FOLDERS)}
    def key(row):
        p=row['path']
        if '/meta/' in p:return -2,p
        if (ROOT/p).is_file():return -1,p
        e=1000*tasks[p.split('/')[0]]+int(p.split('/')[-1].split('.')[0].split('_')[-1])
        return rank[e],p
    files.sort(key=key)
