"""Read-only snapshot of committed records for the deadline receipt. Never dispatch work."""
from pathlib import Path
import time,os,sys,fcntl
from inspectb import write,read,bj,snapshot,lines
from reportb import names,means,ms,freq,table,development,timing
from verify_waves import audit
end=1798506000
def finished():
 return Path('DONE').exists() or Path('checks/report.json').exists()
def export():
 if finished():return
 Path('run/publishing').touch()
 s=snapshot()
 has=Path('plans/run.json').is_file()
 hist=read('checks/history.json') if Path('checks/history.json').is_file() else {}
 latest=read('STATUS.json')
 result=audit('formal') if has and any(Path('recordings').glob('*/wave_*.json')) else {'cases':{},'pairs':[]}
 write('checks/deadline_snapshot.json',result)
 p=means();rows=[]
 def f(v):return f"{v:.4f}" if v else ''
 for k,v in names.items():
  z=result['cases'].get(k) or hist.get(k)
  if not z:
   rows.append([v,'未验收','','','','','',ms(p.get(k)),''])
   continue
  n=z['episodes'] if 'episodes' in z else z['verified']
  pair=next((u for u in result['pairs'] if u['scope']=='all' and k=='Adaptive' and u['baseline']=='R17'),None)
  rows.append([v,'历史' if k in hist else '本次',f"{z['success']}/{n}",f"{z['long']}/{z.get('long_n',500)}",freq(z) if k!='F60' else '固定60',f(z['mean_cost']),f(z['mean_episode_calls']),ms(p.get(k)),pair['net'] if pair else ''])
 text=['# R21B · LIBERO 阶段回执（尚未完成最终验收）',
       table(['策略','来源','成功/有效局','Long','39 / 42 / 45 (%)','调用/请求','调用/局','本次 B1 ms','配对净胜 R17'],rows),
       f"北京时间 {s['at']}，当前阶段 {latest['stage']}。本表仅计入已独立核验的记录，未完成 500 波的组不代表完整 2,000 局。开发和确认累计 {s['committed']} 局，GPU 进程约 {s['gpu_proc_h']:.3f} 小时。同机已有作业优先，当前窗口剩余时间不足以完成所有派发及验收。最近异常详见 [进程状态](STATUS.json)。",
       '正式缺失的原波号见 [缺失清单](run/missing.json)，对应原始槽及初态沿用 R14C 的 plans/waves.json。截止时停止新派发，保留已核验波和原键。若本轮截止时间另经授权更新，执行 `bash launch.sh` 接续，`bash reproduce.sh` 只读核验。']
 if Path('plans/deployment.json').exists():text.append(development())
 else:text.append('尚未封版，不能就正式成功率或机制给出结论。')
 if result['cases']:
  text.append(table(['策略','有效局','相邻请求变档次数','调用量'],[[names[k],z['episodes'],z['switches'],z['logical_calls']] for k,z in result['cases'].items()]))
  text.append('完整配对及开销解释尚待全量复核。有效配对数见 [独立快照](checks/deadline_snapshot.json)。')
 text.extend([timing(),Path('review/evidence.md').read_text(), '[迭代记录](review/rounds.md) · [资源日志](logs/inspection.jsonl) · [预注册](plans/protocol.json)'])
 if finished():return
 q='\n\n'.join(text)+'\n'
 write('RETURN.md',q)
 assert Path('RETURN.md').read_text()==q
if __name__=='__main__':
 with open('run/deadline.lock','a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for target in (end-600,end-100):
   while time.time()<target and not finished():time.sleep(min(20,max(.1,target-time.time())))
   if finished():break
   export()
