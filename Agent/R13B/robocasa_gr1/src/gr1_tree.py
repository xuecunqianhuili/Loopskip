from gr1_common import *
from urllib.parse import urlparse
def list_files(folder):
    p=META/(folder+'.tree.json')
    if p.exists():return json.loads(p.read_text())
    url=API+folder+'?recursive=true'
    page=0
    rows=[]
    while url:
        if not url.startswith(API+folder+'?'):raise RuntimeError('unexpected pagination URL')
        cache=META/f'{folder}.{page}.page.json'
        if cache.exists():data=json.loads(cache.read_text())
        else:
            r=get(url)
            data=dict(files=r.json(),next=r.links.get('next',{}).get('url'))
            dump(cache,data)
        for e in data['files']:
            if e['type']=='file':
                if not e['path'].startswith(folder+'/') or '..' in Path(e['path']).parts:raise RuntimeError('invalid path')
                rows.append(e)
        page+=1
        url=data['next']
    inventory=json.loads((BASE.parents[1]/'R13A/review/gr1_inventory.json').read_text())
    sizes={v['folder']:v['bytes'] for v in inventory['folders']}
    if len(set(x['path'] for x in rows))!=len(rows) or sum(x['size'] for x in rows)!=sizes[folder]:raise RuntimeError(f'incomplete manifest {folder}, {len(rows)}')
    dump(p,rows)
    log('tree',folder,len(rows),sizes[folder])
    return rows
def work(folder):
    try:return list_files(folder)
    except Exception as ex:log('ERROR',folder,repr(ex)[:90])
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:groups=list(pool.map(work,FOLDERS))
    if not all(groups):raise SystemExit(1)
    items=[e for fs in groups for e in fs]
    manifest=dict(repo=REPO,revision=REV,files=items)
    dump(META/'manifest.json',manifest)
    log('complete',len(items),sum(e['size'] for e in items))
