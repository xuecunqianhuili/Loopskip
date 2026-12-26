"""Signed C-only plans and isolated entry to the pinned R13A simulator."""

from common13 import *
import tempfile
from backend_lock import backend, harness

require(BENCH in DOMAINS, "source shared/env.sh robotwin or robocasa_gr1 first")
HERE = Path(__file__).resolve().parent
require(BENCH=="robocasa_gr1" and HERE.parent == D / "official_e_fp32", "private GR1 renderer")
TRAINING_ROOT=D
D=HERE.parent
require(Path(os.environ["D"]).resolve()==D,"wrong evaluation environment")
P,C,R=D/"plans",D/"checks",D/"run"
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
        m = read(TRAINING_ROOT / "checks/merge.json")
        require(
            m["status"] == read(TRAINING_ROOT / "checks/G4.json")["status"] == "PASS" and m["step"] == END,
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
            and m["matrices"] == sha(TRAINING_ROOT / "checks/matrices.json")
            and m["comparison"] == sha(TRAINING_ROOT / "checks/comparison.json"),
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
    source = [*HERE.glob("*.py"), HERE / "sim_env.sh", D / "env.sh", P / "native_reset_keys.json", OUT / "shared/env.sh", S / "common13.py"]
    source.extend(A / "src" / x for x in ("resources.py", "nvjobs.py", "fetch.py", "inspect13.py", "report13.py"))
    return dict(
        renderer="MuJoCo 3.2.6 EGL 4xMSAA RGBA32F color, native resolve to uint8",
        native=L.signature(B),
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


def check_reset(name,scene):
    # Check all non-image fields against the immutable original scene plan.
    a=dict(scene,fields=dict(scene["fields"]))
    a.pop("frame_evidence")
    a.pop("initial_obs")
    a["fields"].pop("video.ego_view")
    require(L.digest(a)==RESET["reset"][name],"changed initial physics, RNG or instruction "+name)

RESET=L.load(P/"native_reset_keys.json")
require(len(RESET["reset"])==1200 and L.digest(RESET["reset"])=="2b97c1b181010479b30eaa5a882d608478fdd865336d13cd7f0fd8d241e3fd04","reset registry")

def create(candidate):
    require(L.digest(full_rows())==RESET["layout"],"changed assignment")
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
    dev = job["device"]
    write(runtime / "checks/devices.json", [dev])
    env = dict(
        os.environ,
        OUT=str(runtime),
        R13_GPU=str(dev["id"]),
        R13_VK=str(dev["vk"]),
        MUJOCO_EGL_DEVICE_ID=str(dev["egl"]),
        CUDA_VISIBLE_DEVICES=dev["uuid"],
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONHASHSEED="0",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        R13_FULL_SCENES=str(plan(job["sid"]) / "full"),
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
    return L.rowfile(loc, "C", cell, 0, job["rep"])
