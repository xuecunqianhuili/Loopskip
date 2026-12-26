"""Seal the last pre-deadline revision, without changing any of its published bytes."""
from release1900 import *
def close():
    assert time.time()>=limit
    p=D/'RETURN_1900.md'
    stamp=p.stat().st_mtime
    assert stamp<limit and (D/'review/first_1900/1855/snapshot.json').exists()
    folder=D/'review/first_1900'
    with (RT/'status.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        archive('published')
    frozen=folder/'published'
    assert digest(p)==digest(frozen/p.name)
    signed=read(frozen/'checks/acceptance_1900.json')
    assert len(signed['cases'])==6 and signed['task_rows']==240
    assert signed['status']=='PARTIAL' and signed['scoped_closed']=='PASS'
    # The original live watcher offers a final snapshot in this namespace.
    # Close the first edition now. The seventh group belongs in the final report.
    end=folder/'verified_7_modules'
    end.mkdir(exist_ok=True)
    if not (end/'README.md').exists():
        write(end/'README.md','# 首版范围截止\n\n19:00 首版仅验收 6 组。第七组的验收和报告单独归入[后续报告](../../../RETURN.md)及[修订回执](../../../checks/acceptance_1900.json)。此处仅提供导航。\n')
    record=dict(published=bj(stamp),sealed=bj(),cases=signed['cases'],episodes=signed['episodes'],task_rows=signed['task_rows'],
                path='review/first_1900/published',sha256=digest(p),snapshot=digest(frozen/'snapshot.json'),source=digest(Path(__file__)))
    receipt=C/'first_1900.json'
    if receipt.exists():assert read(receipt)['sha256']==record['sha256']
    else:write(receipt,record)
    write(folder/'README.md',f"""# R14B 首版封存

[截止前首版](published/RETURN_1900.md)于北京时间 {bj(stamp)} 保存，验收 {len(signed['cases'])} 组，共 {signed['episodes']:,} 局。[封存的逐任务计时](published/results/per_task_time.csv)共 {signed['task_rows']} 行，[配对表](published/results/paired_1900.csv)含全部四组探索性对照。

- [18:44 阶段稿](1844/RETURN_1900.md)
- [18:55 主动回报](1855/RETURN_1900.md)
- [18:59 更新](1859/RETURN_1900.md)
- [首版摘要](../../checks/first_1900.json)
- [补齐版本](../../RETURN.md)

每一份快照的 snapshot.json 记录原始哈希，snapshot_extension.json 记录补入的表格和方法文档。首版封存后新完成的路径只进入补齐版本。
""")
    print(read(receipt),flush=True)
if __name__=='__main__':close()
