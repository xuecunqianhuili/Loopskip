"""Signed C-only plans and isolated entry to the pinned R13A simulator."""

from common13 import *
import tempfile
from backend_lock import backend, harness

require(BENCH in DOMAINS, "source shared/env.sh robotwin or robocasa_gr1 first")
HERE = Path(__file__).resolve().parent
require(TWIN and HERE.parent==D/"recovery","unexpected private protocol")
TRAINING_ROOT=D
TRAINING_CHECKS=C
D=HERE.parent
require(Path(os.environ["D"])==D,"recovery directory required")
P,C,R = D/"plans",D/"checks",D/"run"
sys.path.insert(0, str(A / "src"))
import ledger as L
import inspect13

B = "twin" if TWIN else "gr1"
CHECKS = C / "eval"
LOG = D / "logs/eval"
MERGED = TRAINING_ROOT / "weights/F10850_merged.pt"
STATS = WEIGHTS / "dataset_stats.json"
NWORKERS = 16
SAMPLES = L.sample(B)
T5 = "0"
os.environ["R13_NATIVE_T5"] = T5


def receipt(candidate, check=True):
    require(candidate in ["E", "F"], "unknown checkpoint")
    source = WEIGHTS / "policy.pt"
    expected = L.EXPECTED[str(source.relative_to(A / "weights"))]
    stat = L.EXPECTED[str(STATS.relative_to(A / "weights"))]
    if candidate == "F":
        m = read(TRAINING_CHECKS / "merge.json")
        require(
            m["status"] == read(TRAINING_CHECKS / "G4.json")["status"] == "PASS" and m["step"] == END,
            "G4 and terminal EMA merge must pass",
        )
        require(
            m["stats_sha256"] == stat and sha(MERGED.parent / "dataset_stats.json") == stat,
            "non-native normalization",
        )
        require(
            m["bench"] == BENCH
            and m["K"] == 4
            and m["N"] == 2
            and m["matrices"] == sha(TRAINING_CHECKS / "matrices.json")
            and m["comparison"] == sha(TRAINING_CHECKS / "comparison.json"),
            "unverified merge proof",
        )
        if check:
            require(m["checkpoint"] == sha(CK / "update_10850.pt"), "endpoint provenance")
        expected = m["sha256"]
        source = MERGED
    if check:
        require(sha(source) == expected and sha(STATS) == stat, "weight or statistic digest changed")
    return dict(candidate=candidate, weights=str(source), checkpoint_sha256=expected, stats_sha256=stat)


def protocol():
    source = [*HERE.glob("*.py"), HERE / "sim_env.sh", D / "env_stream.sh", OUT / "shared/env.sh", S / "common13.py"]
    source.extend(A / "src" / x for x in ("resources.py", "nvjobs.py", "fetch.py", "inspect13.py", "report13.py"))
    return dict(
        native=L.signature(B),
        instruction_rng="Python Random(42) dedicated per native task/condition stream. Unmodified NumPy choice after native setup.",
        recovery="Full native expert prefix, exact instruction + accepted/rejected candidate chain + state + three RGB byte comparison",
        prefix_probe=5,
        placement="locked policy and Vulkan UUIDs; permit disjoint devices, B1 socket transport",
        timing_order="same GPU, sequential E then F alternating native and graph",
        acceleration=backend(),
        cells_by_worker=shards(),
        deployment={str(p.relative_to(REPO)): sha(p) for p in source},
        route="C",
        B=1,
        Kv=4,
        Ka=4,
        N=2,
        seed=42,
        H=32,
        E=E,
        workers=NWORKERS,
    )


def root(kind, sid):
    return (D / "results" if kind == "full" else CHECKS) / sid


def plan(sid):
    return P / "eval" / sid


def shards():
    cells = list(range(len(L.cells(B))))
    ranks = [harness.shard(cells, NWORKERS, i) for i in range(NWORKERS)]
    require(ranks == [cells[i::NWORKERS] for i in range(NWORKERS)], "unexpected harness assignment")
    return ranks


def full_rows():
    # Logical assignment is independent of later physical GPU handoffs.
    owner = {cell: i for i, cells in enumerate(shards()) for cell in cells}
    rows = L.layout(B, [dict(worker=i, slot=0) for i in range(NWORKERS)])
    require(all(row["worker"] == owner[row["cell"]] for row in rows), "plan differs from harness")
    return rows


def create(candidate):
    weights = receipt(candidate)
    subprocess.run(
        [str(A / "env" / B / "bin/python"), str(HERE / "check_runtime.py")],
        env=dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES=""),
        check=True,
    )
    inspect13.validated(B)
    inspect13.check_wan()
    manifest = dict(protocol=protocol(), model=weights)
    sid = L.digest(manifest)
    base = plan(sid)
    L.seal(base / "manifest.json", manifest)
    rows = full_rows()
    L.seal(base / "layout.json", rows)
    L.seal(base / "sample.json", [r for r in rows if r["cell"] in SAMPLES and r["trial"] == 0])
    # Common initial scene bank across E and F. Write-once before the first request.
    bank = P / "eval" / L.digest(manifest["protocol"]) / "full"
    bank.mkdir(exist_ok=True, parents=True)
    link = base / "full"
    if not link.exists():
        link.symlink_to(bank, target_is_directory=True)
    require(link.resolve() == bank, "scene bank changed")
    L.seal(base / "layout_sha.json", dict(sha256=L.digest(rows), episodes=len(rows)))
    write(R / f"eval_{candidate}.json", dict(sig=sid))
    return sid


def validate(sid, check=True):
    require(len(sid) == 64 and all(c in "0123456789abcdef" for c in sid), "invalid run id")
    base = plan(sid)
    m = L.load(base / "manifest.json")
    require(L.digest(m) == sid and L.digest(m["protocol"]) == L.digest(protocol()), "protocol changed")
    require(m["model"] == receipt(m["model"]["candidate"], check), "model changed")
    require((base / "full").resolve() == P / "eval" / L.digest(m["protocol"]) / "full", "scene bank path")
    if check:
        rows = full_rows()
        require(
            L.load(base / "layout.json") == rows
            and L.load(base / "sample.json") == [t for t in rows if t["cell"] in SAMPLES and not t["trial"]],
            "trial assignment changed",
        )
    return m


def simulator_env(runtime, job):
    """R13A code, wheels, and large renderer assets remain read-only."""
    runtime = Path(runtime)
    require(runtime.resolve().is_relative_to(D.resolve()), "runtime escapes domain")
    for dirname in ["src", "env", "home", "cache", "tmp", "run"]:
        (runtime / dirname).mkdir(exist_ok=True, parents=True)
    (runtime / "src" / f"{B}_env.sh").symlink_to(HERE / "sim_env.sh")
    (runtime / "src/bridge.py").symlink_to(HERE / "sim_entry.py")
    (runtime / "env" / B).symlink_to(A / "env" / B, target_is_directory=True)
    if TWIN:
        # Includes a writable private copy of all scripts, descriptions and config.
        # Assets are already absolute links to immutable, content-addressed trees.
        shutil.copytree(
            A / "vendor/twin/RoboTwin",
            runtime / "RoboTwin",
            symlinks=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__"),
        )
    dev = job["device"].get("renderer",job["device"])
    write(runtime / "checks/devices.json", [dev])
    env = dict(
        os.environ,
        OUT=str(runtime),
        R13_GPU=str(dev["id"]),
        R13_VK=str(dev["vk"]),
        MUJOCO_EGL_DEVICE_ID=str(dev["egl"]),
        CUDA_VISIBLE_DEVICES=job["device"]["uuid"],
        R13_SIM_UUID=dev["uuid"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        R13_FULL_SCENES=str(plan(job["sid"]) / ("full" if job["kind"]=="full" else "selftest")),
    )
    env.pop("R13_RENDER_AUDIT", None)
    if not TWIN and job["kind"] != "full":
        env["R13_RENDER_AUDIT"] = str(render(job["sid"], dev, job["cell"], job["rep"]))
    return env


def gate(sid, dev):
    return root("cold", sid) / dev["uuid"]


def render(sid, dev, cell, rep):
    return gate(sid, dev) / "render" / f"{cell}-{rep}"


def artifact(job):
    sid, dev, cell = job["sid"], job["device"], job["cell"]
    loc = gate(sid, dev)
    if job["kind"] == "step0":
        return loc / "step0" / f"{cell}.json"
    if job["kind"] == "full":
        return L.rowfile(root("full", sid), "C", cell, L.N[B] - 1)
    return L.rowfile(loc, "C", cell, job.get("episodes",1)-1, job["rep"])

def probe_size(cell):
    return (5,2)[SAMPLES.index(cell)]

def prefix_files(loc,cell):
    return [L.rowfile(loc,"C",cell,i,2) for i in range(probe_size(cell)-1)]

def interrupt_file(loc,cell,resumed=False):
    return loc/("resumed" if resumed else "interrupted")/f"{cell}.json"

def validate_scene(t,scene,previous=None):
    r=dict(scene["replay"])
    chain=r.pop("chain")
    seed=scene["scene_seed"]
    start=4300000 if previous is None else previous["scene_seed"]+1
    require(chain==L.digest(r) and seed>=start and r["rejected"]==list(range(start,seed))
        and r["previous"]==(None if previous is None else previous["replay"]["chain"])
        and r["trial"]==t["trial"] and r["task"]==t["task"] and r["condition"]=="demo_"+t["condition"]
        and all(r[k]==scene[k] for k in ("initial_id","scene_seed","instruction"))
        and scene["step_limit"]==t["limit"] and scene["instruction_type"]=="unseen"
        and L.digest(scene["fields"])==scene["initial_obs"],"drift: invalid replay chain")
    import random
    draw=r["draw"]
    require(draw["before"]==(previous["replay"]["draw"]["after"] if previous else L.digest(random.Random(42).getstate()))
        and all(len(draw[k])==64 for k in ("before","after","params","pool","np_before","np_after")),"drift: instruction RNG")
