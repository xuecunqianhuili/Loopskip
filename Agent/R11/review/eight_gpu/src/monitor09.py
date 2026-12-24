"""R09 worker logging API for R10. Admission is by physical UUID and *free* capacity."""
from common import OUT,LOG,read
from devices import IDS, MAP, check_proc, now
import json, os, re, subprocess, xml.etree.ElementTree as ET
from pathlib import Path

def log(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as stream:
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=stream,flush=True)

def queued():
    active=set()
    # An empty moment between consecutive scheduled children does not demonstrate exclusivity.
    ps=subprocess.check_output(['ps','-eww','-o','pid=,comm=,args='],text=True,errors='replace',timeout=15)
    for row in ps.splitlines():
        vals=row.split(None,2)
        if len(vals)!=3 or vals[1] not in ('bash','sh','zsh','dash','python','python3','torchrun','fish'):continue
        try:
            if Path('/proc',vals[0],'cwd').resolve().is_relative_to(OUT):continue
        except OSError:pass
        pat=r'(?:^|/|\s)[\w.-]*(?:eval|train|run)[\w.-]*\.sh\s+([0-7])(?=\s|$)|(?:^|\s)(?:CUDA_VISIBLE_DEVICES|GPU_ID|GPU_IDS|GPU_INDEX|--gpu|--gpu-id|--gpus)[= ]["\x27]?([0-7](?:,[0-7])*)\b'
        for m in re.finditer(pat,vals[2]):
            active.update(map(int,(m[1] or m[2]).split(',')))
    return sorted(active)

def resources():
    tree=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],timeout=30))
    queue=queued()
    devices=[];exclusive=[];eligible=[]
    for i,node in enumerate(tree.findall('gpu')):
        check_proc(i)
        uuid=node.findtext('uuid')
        assert uuid==MAP[i]['visible'] and 'A800' in node.findtext('product_name')
        pids=[int(p.findtext('pid')) for p in node.findall('processes/process_info')]
        used=int(node.findtext('fb_memory_usage/used').split()[0])
        free=int(node.findtext('fb_memory_usage/free').split()[0])
        util=int(node.findtext('utilization/gpu_util').split()[0])
        devices.append(dict(i=i,uuid=uuid,pids=pids,free_MiB=free,used_MiB=used,util=util))
        if free>=12288:eligible.append(i)
        if i in eligible and i not in queue and not pids and used<512 and util==0:exclusive.append(i)
    assert len(devices)==8
    return dict(utc=now(),devices=devices,eligible=eligible,exclusive=exclusive,queued=queue,required_free_MiB=12288)
