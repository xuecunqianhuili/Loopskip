"""Postprocess the full frozen B4 set while the B1 job is pending. No GPU access."""
import csv, io, json, os, fcntl
from pathlib import Path
from guard import read, digest, ROOT, atomic
from paths import specs, check_plan, need
from journal import hashobj, locked_asset
import paired

def publish(path,rows):
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    locked_asset(path,buf.getvalue().encode())

def main():
    need(os.getcwd()==str(ROOT) and not os.environ.get('CUDA_VISIBLE_DEVICES'),'OUT CPU only')
    lock=open('runtime/report_b4.lock','a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    s=read('STATUS.json')
    need(s['valid']==34000 and s['state'] in ('WAITING_RESOURCE','COMPLETE'),'wait for B4')
    plan=[json.loads(b) for b in Path('plans/episodes.jsonl').read_bytes().splitlines()]
    check_plan(plan)
    names={(r['suite'],r['task_id']):r['task_name'] for r in plan}
    code=read('plans/code.json')
    need(all(digest(k)==v for k,v in code.items()),'code changed')
    protocol=hashobj(read('plans/protocol.json'))
    data={}
    for i,x in specs().items():
        sig=read('checkpoints/'+i+'/signature.json')
        need(sig==dict(id=i,protocol=protocol,config=hashobj(x),topology=hashobj(read('plans/topology.json')),
            plan=hashobj(plan),weights=hashobj(read('weights/'+i+'.json')),code=hashobj(code)),i)
        rows=[]
        with open('results/'+i+'/episodes.jsonl','rb') as stream:
            for entry,row in zip(plan,stream,strict=True):
                r=json.loads(row)
                need(r['signature']==sig and all(r[k]==v for k,v in entry.items()),i)
                rows.append({k:r[k] for k in ('id','suite','task_id','init_state','task_name','success','protocol_hash',
                    'stabilized_state_hash','first_frame_hash','wave','slot','actions_hash')})
        if i!='A4':
            need(all(a['stabilized_state_hash']==b['stabilized_state_hash'] and a['first_frame_hash']==b['first_frame_hash']
                     for a,b in zip(data['A4'],rows,strict=True)),i)
        data[i]=rows
    pairs,interaction,changes=paired.analyze(data,protocol,names)
    need(read('STATUS.json')['state']==s['state'],'supervisor transition')
    publish('results/paired.csv',pairs)
    publish('results/interaction.csv',interaction)
    publish('recordings/changes.csv',changes)
    print('Paired rows, interaction rows, case changes',len(pairs),len(interaction),len(changes))
if __name__=='__main__':main()
