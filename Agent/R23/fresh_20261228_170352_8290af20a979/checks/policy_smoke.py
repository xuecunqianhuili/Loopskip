"""Load-only check plus one official task text encoding, no action inference."""
import time, json, os
from pathlib import Path
from policy_r23 import Policy, _hash, upstream, WORK
from policy_routes import verify
import torch

assert os.environ['WORK'] == str(WORK)
start = time.time()
p = Policy(action_loops=4, steps=2, t5_device='stream')
loaded = time.time()
h = torch.load(p.info['checkpoint'], mmap=True, map_location='cpu', weights_only=False)
for name, module in [('step_condition',p.model.step_condition),('student_action',p.model.student_action)]:
    assert all(torch.equal(h[name][k],v.cpu()) for k,v in module.state_dict().items()), name
    print(name, len(h[name]), 'all weights exact')
vs = p.model.student.virtual_schedule()
assert vs == p.model.parent.mot.virtual_schedule()
assert tuple(i for stage,i in vs) == (*range(3), *(list(range(3,9))*4), *range(9,12))
print('virtual_schedule', vs)
print('distinct_plans', len(verify()))
instruction = json.loads((WORK/'deps/RoboTwin/description/task_instruction/click_bell.json').read_text())['unseen'][8]
assert '{' not in instruction
prompt = upstream.DEFAULT_PROMPT.format(task=instruction)
begin = time.time()
context, mask = p.base.text(prompt)
assert context.shape == (128,4096) and context.dtype == torch.bfloat16 and torch.isfinite(context).all()
ids, m = p.base.text.tokenizer([prompt], return_mask=True, add_special_tokens=True)
assert torch.equal(m.bool()[0], mask)
print(json.dumps(dict(run_id=os.environ['RUN_ID'], instruction=instruction, prompt=prompt, valid_ids=ids[0][mask].tolist(),
                      context_sha256=_hash(context), mask_sha256=_hash(mask), peak_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved(), load_s=loaded-start, text_s=time.time()-begin)))
