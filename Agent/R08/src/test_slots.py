"""CPU regression for slot routing, booking and interrupted SQLite cleanup. Synthetic data lives only in TMPDIR."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sqlite3

import numpy as np
import torch

import evaluate
from common import DATA, read
from eval_cases import placement, spec, CASES
from inference import Resident, samples
from loopedwam.data.text import TextCache, DEFAULT_PROMPT


def slots():
    m = placement()
    assert len(set(m.values())) == 32 and len(m) == 40
    assert spec(CASES[1])[1:] == (32,8,5) and spec(CASES[2])[1:] == (8,8,5)
    p = Resident.__new__(Resident)
    p.device = torch.device("cpu")
    p.slots = dict(zip([("test", i) for i in range(4)], [3,1,0,2]))
    p.action_horizon = p.exec_prefix = 8
    p.n, p.case = 2, "synthetic"
    p.text = TextCache(DATA/"text")
    p.pad_prompt = read(DATA/"prompts.json")[-1]
    p.pad_image = torch.zeros((3,224,448))
    p.pad_state = np.zeros(8, np.float32)
    imgs, states, prompts = samples()
    def stub(args):
        frames, state, ctx, mask, z = args
        assert frames.shape == (4,3,224,448) and z.shape == (4,8,7)
        assert torch.equal(z[:1].expand_as(z), z)
        assert not frames[0].any() and not state[0].any()
        assert torch.equal(ctx[0], p.text(p.pad_prompt)[0].float())
        return frames[:,0,:8,:7]
    p.plan = stub
    ids = [0,3,1]
    obs = [(imgs[i],states[i],prompts[i].removeprefix(DEFAULT_PROMPT.split("{task}")[0]),0.) for i in ids]
    result = p.predict_many(obs, [("test", i, 0) for i in ids])
    for i,(x, r) in zip(ids,result,strict=True):
        assert r["slot"] == p.slots[("test", i)] and r["active_slots"] == [1,2,3]
        assert np.array_equal(x, imgs[i,0,:8,:7].numpy())


def recover():
    with TemporaryDirectory() as temp:
        old = evaluate.OUT
        evaluate.OUT = Path(temp)
        try:
            case, job = "test", dict(suite="synthetic",task=0,eval_id="db")
            path = evaluate.db_path(case, job)
            path.parent.mkdir(parents=True)
            m = json.dumps({"success":False, "initial_state_sha256":"0"*64})
            db = sqlite3.connect(path)
            with db:
                db.execute("CREATE TABLE episode_results (sid,eid,episode_id,status,metrics,failure_reason)")
                db.execute("CREATE TABLE step_rows (sid,eid)")
                db.execute("INSERT INTO episode_results VALUES (1,1,0,'fail',?,null)", (m,))
                db.execute("INSERT INTO episode_results VALUES (1,2,1,'error',null,'interrupted')")
                db.executemany("INSERT INTO step_rows VALUES (1,?)", [(1,),(2,),(3,)])
            db.close()
            evaluate.prepare_resume(case, job)
            done, errors = evaluate.rows(path)
            assert list(done) == [0] and not errors
            saved, = (Path(temp)/"review").rglob("*.sqlite")
            assert len(evaluate.rows(saved)[1]) == 1
            db = sqlite3.connect(path)
            assert db.execute("select * from step_rows").fetchall() == [(1,1)]
            db.close()
        finally:
            evaluate.OUT = old


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    slots()
    recover()
    print("PASS CPU slot and recovery tests")
