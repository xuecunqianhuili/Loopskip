from gr1_common import *
def folder(k):
    path=META/(k+'.meta.json')
    if not path.exists():dump(path,get(API+k+'/meta').json())
    return [e for e in json.loads(path.read_text()) if e['type']=='file']
def work(k):
    try:
        if isinstance(k,str):
            if k=='README.md':
                path=BASE/'review'/'dataset_card.md'
                content=path.read_bytes() if path.is_file() else get(URL+k).content
                if hashlib.sha256(content).hexdigest()!='cfcbb2c6b229f39a8e293fb43ed0ab33f1ad7cadba3bcc363fbb60a5c62bc862':
                    raise ValueError('card sha256')
                if not path.is_file():atomic(path,content)
                return
            return folder(k)
        fetch(k)
        log('verified',k['path'])
    except Exception as ex:log('ERROR',str(k if isinstance(k,str) else k['path']),str(ex)[:60])
if __name__=='__main__':
    with ThreadPoolExecutor(10) as pool:
        lists=list(pool.map(work,['README.md',*FOLDERS]))
        entries=[e for fs in lists if fs for e in fs]
        list(pool.map(work,sorted(entries,key=lambda e: not e['path'].endswith(('episodes.jsonl','info.json','tasks.jsonl')))))
    if len([x for x in lists if x])!=24 or any(not (ROOT/e['path']).exists() for e in entries):raise SystemExit(1)
