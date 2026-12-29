"""Read-only CPU audit of v2 signatures and committed prefixes. JSON to stdout only."""
import ast
import os
import sys
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

sys.dont_write_bytecode = True


def readonly(event, args):
    if event == "open":
        if not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC):
            return
    elif event not in {"os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.symlink",
                       "os.link", "os.chmod", "os.truncate", "os.system", "subprocess.Popen",
                       "os.fork", "os.posix_spawn", "fcntl.flock", "socket.connect"}:
        return
    raise PermissionError(f"read-only verification denied {event} {args[0]}")


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("run ./reproduce_commands.sh verify on CPU")
    sys.addaudithook(readonly)

from base19 import (A, CASES, GR, GRAND_TOTAL, GRSID, R13, ROOT, SPLIT, TOTAL, TW, V1,
                    Path, canon, check, json, model, now, read, sha, sig, signed)
from rollup import accepted, dest, protocol
import dev200
import episodes19 as ep
import recovery19 as recovery
import tick

T, G = ep.T, ep.G
DIM = {T: 14, G: 29}
E = {T: 24, G: 12}
G_PROTOCOL = "30875f369aa31b0be31197523bb9be476aaa42fa9bd99c93524908e5ee278658"
G_PREFIX = "21d83709a45d6a93685deea0d93deebdd6fbf1f447905b114d1d9d1e2668274a"
G_STOP = "9f02459fda1a866e06ab6a113e36654f043c9c8ba21c075bc05fbae6ce9e6889"
PHYS = [0, 1, 2] + list(range(3, 9))*4 + [9, 10, 11]
FULL = list(range(30))
SLOTS = {"F60": [FULL, FULL], "U36": [FULL[:3]+FULL[15:]]*2,
         "P42": [FULL[:3]+FULL[21:], FULL], "BS2-42": [FULL[:6]+FULL[21:], FULL[:3]+FULL[6:]]}
REF = {"F60": "native (4, 4)", "U36": "native (2, 2)", "P42": "native (1, 4)",
       "BS2-42": "independent physical table"}


def official():
    scope = read(A/"control/scope.json")
    check(scope == dict(v=2, domains=TOTAL, cases=CASES, weight="official_E", total=5600,
                        generator="R19A/v2", old_dispatch=False)
          and TOTAL == {T: 200, G: 1200} and GRAND_TOTAL == 5600 and CASES == list(SLOTS), "v2 scope")
    w = read(A/"signatures/weights.json")
    hub = R13/"review/hf.json"
    check(set(w["domains"]) == {T, G} and Path(w["hf"]) == hub and sha(hub) == w["hf_sha256"]
          == "061cb2c7d0f4f746ec339781e207762d37d3a5d6ebca99320d5a60fde324f337", "official release")
    hf = read(hub)
    check(hf["id"] == "anhdao69/LoopedWAM" and w["revision"] == hf["sha"], "HF revision")
    files = {k: h for h, k in map(str.split, (R13/"weights/SHA256SUMS").read_text().splitlines())}
    off = ROOT/"third_git/LoopedWAM"
    head = (off/".git/HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = head[5:]
        head = ((off/".git"/ref).read_text().strip() if (off/".git"/ref).is_file() else
                next(s.split()[0] for s in (off/".git/packed-refs").read_text().splitlines()
                     if s.endswith(" "+ref)))
    check(head == w["code_revision"] == "51aac2536c4857275a66f0229ad02a1351a5c341", "code revision")
    for name, h in w["code"].items():
        check(Path(name).is_relative_to(off/"src/loopedwam") and sha(name) == h, name)
    check(all(str(off/"src/loopedwam"/p) in w["code"] for p in
              ("models/elastic.py", "models/loop_mot.py", "policy.py")), "native code")
    wan = R13/"review/wan.sha256"
    check(sha(wan) == "c2329423a985428dca220c3e3c8e27b82b8abbcc17d4fe488b54149254e02b89", "Wan signature")
    for h, name in map(str.split, wan.read_text().splitlines()):
        check(sha(ROOT/"checkpoints/Wan2.1-T2V-1.3B"/name) == h, name)
        if name == "Wan2.1_VAE.pth":
            check(h == w["vae_sha256"], "VAE")
    for d in (G,):
        m = model(d)
        load = read(R13/"checks"/(ep.B[d]+"_load.json"))
        sub = ("robotwin50" if d == T else d)+"/LoopedWAM-E/"
        check(load["strict_cpu"] and load["revision"] == hf["sha"] and load["commit"] == head
              and (load["H"], load["E"], load["action_dim"]) == (32, E[d], DIM[d])
              and [v[1] for v in load["schedule"]] == PHYS, "native loader "+d)
        for field, f in (("checkpoint", "policy.pt"), ("stats", "dataset_stats.json")):
            path = R13/"weights"/(sub+f)
            check(path == Path(m[field]) == Path(load["location"])/f and
                  sub+f in {v["rfilename"] for v in hf["siblings"]} and
                  sha(path) == files[sub+f] == load["files"][sub+f] == m[field+"_sha256"], str(path))
    return dict(code=head, revision=hf["sha"], weights={G:w["domains"][G]}, wan_sha256=sha(wan))


def check_existing(path, value, *args, **kwargs):
    # Replace write-once helper calls with comparisons, even when files are missing.
    check(Path(path).is_file() and read(path) == value, f"missing or changed immutable file {path}")


def screening():
    sys.path.insert(0, str(A/T))
    import freeze19
    p = freeze19.p
    with patch.object(p, "put", check_existing):
        rows, scenes, counts = freeze19.scan()
        doc = freeze19.deployment(rows)
    cfg = read(protocol(T))
    check(p.OUT == TW and cfg["split"] == SPLIT and all(cfg[k] == v for k, v in doc.items()),
          "native Dev200 deployment")
    w = model(T)
    for k, field in [("checkpoint", "checkpoint"), ("statistics", "stats")]:
        check(cfg["official_E"][k] == dict(path=w[field], sha256=w[field+"_sha256"]), k)
    check(len(rows) == 200 and len(counts) == 100 and max(counts) <= 2 and sum(counts) == len(scenes),
          "screen coverage")
    report = dict(split=SPLIT, verified=len(scenes), clean=sum(counts[::2]), randomized=sum(counts[1::2]),
                  expert_reused=2, new_expert=len(scenes)-2, policy_reused=0)
    lock = A/"control/dev200_lock.json"
    if not (TW/"READY.json").is_file():
        check(cfg["status"] in {"PENDING", "READY", "BLOCKED"} and not lock.exists(), "premature lock")
        return dict(report, status="PENDING", locked=False)
    check(counts == [2]*100 and cfg == ep.sim(T).protocol(), "Dev200 release")
    definition = dict(split=SPLIT, version=p.VERSION, native_loader_signature=p.BANK_ID, settings=doc,
                      implementation={name: sha(p.HERE/name) for name in freeze19.GENERATOR},
                      generation_command=freeze19.COMMAND)
    marker = read(TW/"READY.json")
    check(definition == read(TW/"definition.json") and marker["protocol_signature"] ==
          cfg["protocol_signature"] == sig(definition), "Dev200 protocol signature")
    records = freeze19.collect(rows, scenes, doc, sig(definition))
    path = TW/"manifest.jsonl"
    check(not path.is_symlink() and path.read_bytes() == b"".join(p.canonical(r)+b"\n" for r in records)
          and sha(path) == marker["manifest_sha256"] == cfg["manifest_sha256"]
          and marker["status"] == "READY" and marker["policy_results_reused"] == 0, "Dev200 manifest")
    check(signed(TW/"index.json") == {k: sig(v) for k,v in scenes.items()}
          and all(signed(TW/"scenes"/(k+".json")) == v for k,v in scenes.items()), "Dev200 scenes")
    if lock.is_file():
        dev200.lock_split()  # dev200.write is replaced by check_existing in snapshot().
    return dict(report, status="READY", locked=lock.exists(), manifest_sha256=sha(path))


def frozen_gr1():
    info = recovery.original()
    old = recovery.frozen()
    proof = V1/"gr1_render/audited_suspension.json"
    check(sha(protocol(G)) == G_PROTOCOL == sha(info["protocol"]["path"])
          and sha(proof) == info["suspension"]["sha256"] == G_STOP
          and sha(info["partial_path"]) == G_PREFIX, "GR1 pin")
    s = read(proof)
    check(s["closed_by_owner"] and s["status"] == "PAUSED" and s["sig"] == GRSID
          and s["missing"] == info["missing"] and s["prefix_counts"] == info["prefix_counts"]
          and not info["prefix_gaps"], "GR1 closeout")
    for path, h in s["owner"]["source_sha256"].items():
        check(sha(path) == h, path)
    plan = ep.layout(G)
    check(set(old) == {ep.key(r) for r in plan}-set(s["missing"])
          == {q.stem for q in (GR/"results"/GRSID/"C").glob("*.json")}, "GR1 coverage")
    for r in plan:
        if ep.key(r) in old:
            recovery.check_original(r)
    bank = {f.stem: ep.sim(G).check_scene(f.stem, signed(f)) for f in (ep.sim(G).MANIFEST/"full").glob("*.json")}
    check(len(bank) == 272 and sig(bank) == s["scene_bank_digest"]
          and sorted(set(bank)-set(old)) == s["bound_without_score"], "FP32 bank")
    return old


def digest_ok(h):
    return isinstance(h, str) and len(h) == 64 and not set(h)-set("0123456789abcdef")


def tensor(t, shape, dtype="torch.float32"):
    check(t["shape"] == shape and t["dtype"] == dtype and digest_ok(t["sha256"]), ("tensor", t))


def historical_t5(old):
    folder = A/"checks"/G
    quarantine = folder/"initial_native_prompt"
    manifest = quarantine/"excluded.json"
    check(sha(manifest) == "a118de0537ba498b56849474328cc46e0c47e527f2d9e0f32ac1476c0c14e1b2",
          "quarantine receipt")
    excluded = read(manifest)
    check(excluded["scored"] is False and all(sha(quarantine/f) == h for f,h in excluded["files"].items()),
          "changed excluded run")
    path = folder/"static_instruction_equivalence.json"
    texts = sorted({r["trial"]["instruction"] for r in old.values()})
    if not path.is_file():
        return dict(status="PENDING_SECOND_CONFIRMATION", historical=len(old), distinct_instructions=len(texts),
                    pending_reconfirmation=len(old), excluded_new=4)
    proof = signed(path)
    encoder = ROOT/"third_git/LoopedWAM/src/loopedwam/data/text.py"
    # Read the official prompt literal as data, without importing torch or the model.
    template = next(ast.literal_eval(node.value) for node in ast.parse(encoder.read_text()).body
                    if isinstance(node,ast.Assign) and getattr(node.targets[0],"id",None) == "DEFAULT_PROMPT")
    check(proof["texts"] == texts and proof["source"] == recovery.source()
          and proof["weight"] == model(G) and proof["entry"] == sha(A/"src/request19.py")
          and proof["original_prompt_encoder"] == sha(encoder)
          and proof["direct_encodes"] == len(texts)*2, "static instruction coverage")
    for text, item in zip(texts,proof["proof"],strict=True):
        check(item["prompt"] == sig(template.format(task=text)) and item["independent"] == item["repeat"],
              "static prompt mismatch")
        context, mask = item["independent"]
        tensor(context,[128,4096],"torch.bfloat16")
        tensor(mask,[128],"torch.bool")
    return dict(status="PASS", historical=len(old), distinct_instructions=len(texts),
                pending_reconfirmation=0, excluded_new=4, receipt_sha256=sha(path))


def request_gates(d, verified, entry):
    folder = A/"checks"/d
    result = {}
    for path in (folder/"request_gates").glob("*.json"):
        uid = path.stem
        gate = verified[uid]
        primary = read(folder/"gate.json")
        check(all(gate[k] == primary[k] for k in ("domain","status","weight","protocol_sha256",
              "code","backend","noise","tests","bad_scene_replay")), "cross-device replay "+uid)
        expected = dict(domain=d, uuid=uid, reference=sig(primary), actual=sig(gate), entry=entry,
                        tests=sig(gate["tests"]), status="PASS", text="fresh native T5 on every request")
        check(signed(path) == expected, "fresh T5 gate "+uid)
        result[uid] = sha(path)
    return result


def fresh_request(q, entry):
    check(type(q.get("t5_calls")) is int and q["t5_calls"] == 1 and q.get("request_src") == entry,
          "expected exactly one fresh T5 encode from current request19.py")


def io(d, data, noise):
    check(data["noise"] == noise, "fixed noise")
    tensor(data["chunk"], [32, DIM[d]])
    tensor(data["state"], [DIM[d]])
    tensor(data["image"], [3, 384, 320] if d == T else [3, 256, 256], "torch.bfloat16")
    if d == T:
        tensor(data["action"], [24, 14])
    else:
        dims = {"left_arm": 7, "right_arm": 7, "left_hand": 6, "right_hand": 6, "waist": 3}
        check(set(data["action"]) == {"action."+name for name in dims}, "GR1 control groups")
        for name, n in dims.items():
            tensor(data["action"]["action."+name], [1, 12, n])


def trace(d, test, gate):
    paths = test["paths"]
    check(set(paths) == set(CASES) and test["backend"] == read(protocol(G))["reference_backend"]
          and sig(test["backend"]) == gate["backend"], "backend or case set")
    baseline = paths["F60"]["evidence"]["tensors"]
    for c, slots in SLOTS.items():
        entry = paths[c]
        t = entry["evidence"]
        blocks = [[PHYS[i] for i in step] for step in slots]
        counts = [sum(step.count(i) for step in blocks) for i in range(3, 9)]
        check(entry["spec"] == dict(path="E-"+c, H=32, Kv=4, N=2, d=.5, depths=list(map(len, slots)),
                                    visual_slots=slots, physical=blocks, core_calls=counts), c)
        check(entry["reference"] == REF[c] and entry["byte_equal"] is True and entry["graph_replays"] == 1
              and t["prefills"] == 1 and t["visual_physical"] == PHYS
              and t["schedule"] == dict(times=[1000, 500], deltas=[-.5, -.5])
              and t["real_reads"] == [[[i, PHYS[i]] for i in step] for step in slots], "actual trace "+c)
        tensors = t["tensors"]
        names = {f"block_{j}_{i}" for j, step in enumerate(slots) for i in step}
        check(names == {k for k in tensors if k.startswith("block_")}, "per-block outputs")
        for key in names:
            tensor(tensors[key], [1, 32, 512], "torch.bfloat16")
        shared = [f"{kind}{i}" for i in range(30) for kind in ("K", "V")]
        shared += ["context", "latents", "times", "deltas", "noise", "tmod_0", "tmod_1"]
        check(all(tensors[k] == baseline[k] and digest_ok(tensors[k]["sha256"]) for k in shared),
              "different visual KV, conditioning or schedule")
        for i in range(2):
            tensor(tensors[f"velocity_{i}"], [1, 32, DIM[d]], "torch.bfloat16")
            tensor(tensors[f"update_{i}"], [1, 32, DIM[d]])
        tensor(tensors["noise"], [1, 32, DIM[d]])
        check(tensors["noise"] == test["noise"] and tensors["noise"]["sha256"] == gate["noise"],
              "solver input noise")
        io(d, entry["io"], gate["noise"])
        check(all(entry["io"][k] == paths["F60"]["io"][k] for k in ("image", "state")), "input pairing")


def gates(d, cfg, paths):
    verified = {}
    devices = read(R13/"checks/devices.json") if d == T else cfg["approved_devices"]
    for p in paths:
        gate = read(p)
        check(gate["domain"] == d and gate["status"] == "PASS" and gate["device"] in devices
              and gate["device"]["uuid"] == p.stem and gate["weight"] == model(d)
              and gate["protocol_sha256"] == sha(protocol(d)) and gate["noise"] == cfg["noise"]["sha256"]
              and gate["code"] == ep.binding(d, "F60")["code"], "gate "+str(p))
        targets = ["000-000", "001-000", "001-001"] if d == T else ["000-000", "003-001"]
        check([t["id"] for t in gate["tests"]] == targets, "gate coverage")
        for t in gate["tests"]:
            scene = signed(ep.scene_path(d, t["id"]))
            check(t["scored"] is False and t["scene"] == ep.sim(d).check_scene(t["id"], scene)
                  and t["test"]["instruction"] == scene["instruction"], "gate identity")
            trace(d, t["test"], gate)
        proofs = gate["bad_scene_replay"]
        if d == G:
            expected = signed(ep.sim(G).MANIFEST/"selftest/003-001.json")
            check(proofs == [dict(scene=expected, redraws=96, scored=False, trial="003-001")]*2,
                  "cold microwave replay")
        else:
            for t, proof in zip(gate["tests"], proofs, strict=True):
                cell, i = map(int, t["id"].split("-"))
                check(proof == dict(cell=cell, trial=i, digest=sig(t["test"]), repeat=sig(t["test"]),
                                    resume=i > 0), "cold expert replay")
        verified[p.stem] = gate
    primary = A/"checks"/d/"gate.json"
    if primary.is_file():
        x = read(primary)
        check(x == verified[x["device"]["uuid"]], "primary gate mismatch")
    return verified


def queues():
    plan=[]
    with patch.object(tick, "rows", return_value=[]):
        gr = list(tick.next_gr())
        check([(j["start"],j["stop"]) for j in gr if j["cell"] == 0 and j["case"] == "F60"]
              == [(0,50)], "fresh first cell")
    for case, ids in [("P42", ["000-001"]), ("F60", ["000-000", "000-000"])]:
        with patch.object(tick, "rows", side_effect=lambda d,c: [Path(i+".json") for i in ids] if c == case else []):
            try:
                list(tick.next_gr())
            except ValueError:
                continue
            raise AssertionError("invalid gap or historical duplicate accepted")
    return plan


def timing(d):
    file = A/"latency"/d/"acceptance.json"
    if not file.is_file():
        return "PENDING"
    sys.path.insert(0, str(file.parents[1]))
    import bench19
    with redirect_stdout(StringIO()):
        bench19.verify(d)
    doc = read(file)
    check(doc["n"] == (100 if d == T else 120) and doc["warmup_per_path"] == 20
          and doc["ordered_cases"] == CASES and doc["B"] == 1, "timing coverage")
    return "ACCEPTED"


def finish(d, c, rows, order):
    if not accepted(d,c).is_file():
        return False
    full = [rows[k] for k in order]
    doc = read(accepted(d,c))
    digest = doc.pop("signature_sha256")
    path = dest(d,c)/"episodes.jsonl"
    check(digest == sig(doc) and doc["status"] == "ACCEPTED" and doc["domain"] == d
          and doc["method"] == "E-"+c and doc["weight"] == model(d)
          and doc["valid"] == doc["denominator"] == len(rows) == TOTAL[d]
          and doc["protocol_sha256"] == sha(protocol(d)) and doc["episodes_path"] == str(path)
          and doc["episodes_sha256"] == sha(path)
          and doc["reused"] == 0
          and doc["successes"] == sum(x["success"] for x in full), "completion "+str(path))
    check(full == [json.loads(line) for line in path.read_bytes().splitlines()], "export mismatch")
    if d == T:
        check(doc["split"] == SPLIT and doc["manifest_sha256"] == sha(TW/"manifest.jsonl"), "Dev200 export")
    return True


def verify_queue(d, data, paths, plan):
    if d == T:
        done = {(c,r["cell"],r["trial_index"]) for c in CASES for r in data[c].values()}
        check(dev200.valid_prefix(done), "policy rows outside Dev200 ordering")
        todo = list(dev200.tasks(done))
        check(len(done)+len(todo) == 800, "Dev200 remainder")
        return todo[:1]
    with patch.object(tick, "rows", side_effect=lambda d,c: paths[c]):
        todo = list(tick.next_gr())
    spans = {(job["case"], job["cell"]): job for job in todo}
    check(len(spans) == len(todo), "duplicate queue")
    for c in CASES:
        start = Counter(x["cell"] for x in data[c].values())
        for cell in range(24):
            q = spans.get((c,cell))
            n = start[cell]
            check((n == 50 and q is None) or
                  (q and n == q["start"] < q["stop"] <= 50 and
                   all(f"{cell:03}-{i:03}" not in data[c] for i in range(n,q["stop"]))),
                  ("resume", c, cell))
    return todo[:1]


def domain(d, old, screen, plan, pending):
    folder = A/"checks"/d
    paths = {c: sorted((dest(d,c)/"rows").glob("*.json")) for c in CASES}
    gate_files = sorted((folder/"gates").glob("*.json"))
    check(all(p.parents[1].name in CASES for p in (A/"results"/d).glob("*/rows/*.json")), "unapproved route")
    if d == T and not screen["locked"]:
        check(not any(paths.values()) and not gate_files and not (folder/"gate.json").exists()
              and not any(accepted(T,c).exists() or (dest(T,c)/"signature.json").exists() for c in CASES)
              and not (A/"latency"/T/"acceptance.json").exists(), "Dev200 released before lock")
        return dict(stage="WAITING_FOR_LOCK" if screen["status"] == "READY" else "SCREENING",
                    committed=dict.fromkeys(CASES,0), reused=0, new=0, gates={}, timing="PENDING")
    cfg = ep.sim(d).protocol()
    check(cfg == read(protocol(d)) and tuple(cfg[k] for k in ("B","H","E","N","Kv","d")) ==
          (1,32,E[d],2,4,.5), "protocol parameters")
    layout = {ep.key(r):r for r in ep.layout(d)}
    check(len(layout) == TOTAL[d], "layout coverage")
    verified = gates(d,cfg,gate_files)
    entry = sha(A/"src/request19.py")
    requests = request_gates(d, verified, entry)
    n_plans = 0
    data = {c:{} for c in CASES}
    data["F60"].update(old)
    seen_inputs = {}
    sealed = []
    for c, files in paths.items():
        sign = dest(d,c)/"signature.json"
        if files or sign.is_file():
            m = ep.binding(d,c)
            check(read(sign) == m, "signature drift "+str(sign))
        for p in files:
            key = p.stem
            check(p.is_file() and not p.is_symlink() and key in layout and key not in data[c], p)
            row = layout[key]
            a = ep.validate(d,c,row,m)
            check((a["domain"], a["cell"], a["task"], a["mode"], a["trial_index"]) ==
                  (d, row["cell"], row["task"], row["condition"], row["trial"]), p)
            uid = a["hardware"]["uuid"]
            check(uid in requests, "missing fresh T5 gate "+uid)
            import placement19
            placement19.check_row(a)
            import parallel19
            parallel19.verify_row(a)
            gate = verified[uid]
            check(all(digest_ok(h) for h in a["commands"]), "control digest "+key)
            for q in a["plans"]:
                fresh_request(q, entry)
                n_plans += 1
                check(digest_ok(q["raw_sha256"]), "raw input "+key)
                io(d, q, gate["noise"])
            first = a["plans"][0]
            sensor = (first["image"], first["state"], first["raw_sha256"], first["noise"])
            check(sensor == seen_inputs.setdefault(key, sensor), "unpaired first plan "+key)
            for t in gate["tests"]:
                if t["id"] == key:
                    target = t["test"]["paths"][c]["io"]
                    check(all(first[k] == v for k,v in target.items()), "first command vs gate "+key)
            data[c][key] = dict({k:v for k,v in a.items() if k not in ("plans","commands")},
                                file=str(p), file_sha256=sha(p))
        if finish(d,c,data[c],layout):
            sealed.append(c)
    identities = {}
    for c in CASES:
        for k,row in data[c].items():
            ident = (row["task"],row["mode"],row["scene_digest"],row["pairing_key"])
            check(identities.setdefault(k,ident) == ident, "pairing mismatch "+k)
    check(len({x[-1] for x in identities.values()}) == len(identities), "duplicate identity")
    queue = verify_queue(d,data,paths,plan)
    closure=A/'results'/d/'closed_loop.acceptance.json'
    closed=closure.is_file()
    joint=(A/'results'/d/'acceptance.json').is_file()
    if closed or joint:
        from rollup import closure_receipt
        check(sealed==CASES and signed(closure)==closure_receipt(d),'closed loop receipt')
    if joint:
        doc = read(A/"results"/d/"acceptance.json")
        check(sealed == CASES and doc["domain"] == d and doc["status"] == "ACCEPTED", "domain completion")
        for f in [*doc["cases"].values(), *(doc[k] for k in ("protocol","summary","paired","timing","decision"))]:
            check(sha(f["path"]) == f["sha256"], f["path"])
    if pending:
        check("F60" not in sealed, "cannot accept historical E-F60 without static T5 evidence")
        for key in old:
            del data["F60"][key]
    latency_status=timing(d)
    if joint:check(closed and latency_status=='ACCEPTED','missing closure or B1 receipt')
    if closed:check(not queue and not old and n_plans==sum(x['queries'] for c in CASES for x in data[c].values()),'closed loop coverage')
    return dict(stage="ACCEPTED" if joint else "CLOSED_LOOP_ACCEPTED" if closed else "VERIFIED_PREFIX",
                closed_loop="ACCEPTED" if closed else "INCOMPLETE",joint="ACCEPTED" if joint else "PENDING",
                committed={c:len(r) for c,r in data.items()},
                reused=len(old)-pending, pending_reconfirmation=pending, new=sum(map(len,paths.values())),
                fresh_t5_requests=n_plans, request_gate_sha256=requests, entry_sha256=entry,
                paired_BS2={c:len(set(data[c]) & set(data["BS2-42"])) for c in CASES[:-1]},
                next_missing=queue, accepted=sealed, timing=latency_status,
                gates={uid:dict(tests=len(g["tests"]),sha256=sig(g)) for uid,g in verified.items()})


def snapshot():
    check(read(A/'control/GR1_ONLY.json')['active']==[G],"active scope")
    check(not any(recovery.resumed(G,c) for c in CASES),'old score dependency')
    check(read(A.parent/'control/FRESH_REQUEST.json')['carry_scores'] is False,'unapproved inheritance')
    import textaudit19
    domain_receipt=domain(G,{},{},queues(),0)
    text_checks=textaudit19.verify_all()
    check(text_checks['status']=='PASS' and text_checks['rows']>=domain_receipt['new'],'text provenance')
    if domain_receipt['new']==4800:check(text_checks['rows']==4800,'text service final coverage')
    return dict(historical_gr1={'reused':0},domains={G:domain_receipt},text_service=text_checks)

def publication():
    paths=[A/'checks'/G/'gate.json',A/'latency'/G/'acceptance.json',
           A/'results'/G/'closed_loop.acceptance.json',A/'results'/G/'acceptance.json']
    paths.extend(accepted(G,c) for c in CASES)
    return (tuple(p.is_file() for p in paths),tuple(sorted((A/'checks'/G).glob('*gates/*.json'))),
            tuple(sorted((A/'results'/G).glob('*/rows/*.json'))))

def main():
    source = official()
    # The supervisor publishes new immutable entries while this CPU scan runs.
    # Retry on an overlapping release or commit, never ignore a settled discrepancy.
    for attempt in range(3):
        before = publication()
        try:
            result = snapshot()
        except (KeyError, ValueError, FileNotFoundError):
            if attempt == 2 or publication() == before:
                raise
            continue
        if before == publication() or attempt == 2:
            check("torch" not in sys.modules, "verification must remain CPU-only")
            print(canon(dict(status="PASS", scope="read-only CPU verification of committed prefixes",
                             time=now(), source=source, **result)))
            return


if __name__ == "__main__":
    main()
