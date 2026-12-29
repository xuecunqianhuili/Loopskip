"""The one pre-comparison commitment. Keep workload choices separate from outcomes."""
from evalproto import *
from paths21 import LOGICAL21
from datetime import datetime,timezone
def register():
 a=D.parent/'R21'; b=D.parent/'R17';old=read(a/'plans/protocol.json');locked=read(a/'plans/deployment.json')
 assert canonical(old['spec'])==old['signature'] and locked['signature']=='5a29cf42e855173a3e68b43a5256fa185f8376e60dc61a487998a61bdff0c756'
 assert old['spec']['plans']==LOGICAL21
 assert read(b/'plans/eval.json')==old['spec']['reference']
 assert digest(b/'weights/router.pt')==old['spec']['reference']['router_sha256']=='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
 for path,h in locked['source'].items():assert digest(a/path)==h
 assert digest(a/'weights/router.pt')==locked['router_sha256']
 assert read('checks/dev_roots.json')['collisions']==0
 take=('reference','selector','plans','formal','cost','stats')
 spec={key:old['spec'][key] for key in take}
 spec.update(project='LIBERO R21B',deadline='2026-12-29T09:00:00+08:00',start='2026-12-28T16:27:34+08:00',harness=[COMMIT,harness()],
  objective='Maximize per-episode paired closed-loop success over R17 near 42 true active-request calls. Report Long separately. Seek a lower B1. Keep reduced cost distinct.',
  parent=locked['signature'],archive={f:digest(a/f) for f in ['plans/protocol.json','plans/deployment.json','results/labels.npz','results/labels.csv','results/branch_index.csv','results/offline.csv','checks/labels.json','weights/router.pt']},
  split=dict(mother='Original R17 native reset, original slots. 48 train roots and 16 dev per task. All derivatives stay with root. Official init 0-49 excluded.',
    train=1920,dev=640,dev_schedule=digest('plans/dev.json'),discovery=[0,11],screen=[0,3],confirmation=[12,15],
    note='All historical dev roots have some exposure in R17 selection and R21 calibration. Last four reserved from new training, threshold calibration and exploration until shortlisting. All dev is selection data.',
    additional='When capacity permits, before any official run use new independent native placements, seed 21272, first 4, 8 or all 16 per task for paired confirmation. Natural mixture, no official identities. Never calibrate on these.'),
  learning='Propose new methods on train only. New hypotheses and stopping decisions recorded by round. Static branch labels only valid for exact old masks under P42 continuation. R17 retained as internal 42. Frozen F5 weights and protocol throughout. No feature or action from the future. No per-task routes or quotas.',
  first='C1: conservative cost-sensitive regression of harm and rescue against R42, devalue recoveries also achieved with the opposite budget. Learnable direct risk allocation on frozen h. Compare R17 on live requests before using offline evidence to expand.',
  calibration='Train only for model and scaling. Dev discovery only for global budget parameters. Initial price on discovery mother requests, never official paths. Prefer all actual planning observations over 3 anchor weights. Record tuning and re-evaluate a changed policy with a new id. Ties 42 then 39 then 45.',
  enrollment='Start balanced paired waves across all tasks, expand by root_index blocks of four. Stop unpromising branches at discovery boundaries using success, failures, cost and independent training evidence. Reserve enough time for a single release. Only rank completed common blocks. No performance stopping on official episodes.',
  selection=['Only deployed dynamic observation-based candidates passing exact path checks and using multiple tiers on held-out requests. Prefer true closed-loop abs(mean-42)<=0.10. A cheaper model may supersede only with strictly greater paired success or absent matched candidates. If no matched/cheaper candidate use closest viable dynamic one and state deviation.',
    'Rank by paired success count on largest common balanced development blocks. Shortlist up to two distinct competitive methods, retain best discovery success. Scores within 1 net episode treated as tied at each selection. Use fresh paired confirmation when possible. Pool shortlisted natural development blocks including common independent confirmation for final ranking.',
    'Tie order: larger worst net wins after removing one task (stability), higher Long net wins, lower measured matched B1 relative to R17, smaller |mean-42| then lower id. If independent confirmation reverses discovery, report both. No holdout improvement required.',
    'When time-limited lock best deployable candidate on completed common blocks; retain all unfinished keys. A constant/static copy is not eligible.'],
  deployment='One immutable Adaptive package plus its own Shuffle only, before any official evaluation. Shuffle only randomizes tier, not U,g. Largest remainder, 10000, 21042 PCG64 via SHA256 of compact JSON [21042,"suite/task/init"]. Use actual selected dev requests to lock counts. Engineer on independent native inputs.',
  primary='Adaptive - R17',mechanism='Adaptive - own Shuffle, one random stream',other=['BS2-42','R21','F60'],
  timing='Before selection native dev root 0/1/2 x 40. Official after freeze: original R21 120 inputs (0/17/34 x 40), alternate forward/reverse, 20 warmups and 120 measured requests per policy. Synchronized B1, include all processing and host waits. Paired bootstrap 20000 seed 42.',
  monitor='Recompute capacity and ETA every 20 minutes or on events. Formal time reserve by observed throughput with margin, favor Adaptive if insufficient. No new dispatch after deadline. R22 and existing jobs first.',
  rationale=['https://arxiv.org/pdf/2411.02359','https://arxiv.org/pdf/2602.22896'])
 path=D/'plans/protocol.json'
 t=read(path)['registered'] if path.exists() else now()
 atomic(path,dict(registered=t,spec=spec,signature=canonical(spec)))
 print(t,canonical(spec))
if __name__=='__main__':register()
