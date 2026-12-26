"""One-time lock generation against the reviewed, read-only shared checkout."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess


BASE = Path(__file__).resolve().parent
HARNESS = Path("/home/shared/RoboSIM/vla-evaluation-harness")
REV = "a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8"
FILES = ("__init__", "_version", "types", "specs", "model_servers/__init__", "model_servers/base",
         "model_servers/chunking", "model_servers/predict", "orchestrator")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", "--git-dir", str(HARNESS / ".git"), *args])


def main():
    assert git("rev-parse", "HEAD").decode().strip() == REV
    sources = {}
    for filename in FILES:
        name = "src/vla_eval/" + filename + ".py"
        data = (HARNESS / name).read_bytes()
        if filename != "_version":
            assert data == git("show", f"{REV}:{name}"), name
        sources[name] = digest(data)
    license_data = (BASE / "LICENSE.vla-eval").read_bytes()
    assert license_data == git("show", REV + ":LICENSE")
    source = (HARNESS / "src/vla_eval/orchestrator.py").read_bytes()
    nodes = [n for n in ast.parse(source).body
             if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_SHARD_SHUFFLE_SEED")
             or (isinstance(n, ast.FunctionDef) and n.name == "_shard_work_items")]
    assert len(nodes) == 2
    fragment = ast.Module(body=nodes, type_ignores=[])
    record = dict(commit=REV, source=str(HARNESS), sources_sha256=sources,
                  license_sha256=digest(license_data), shard_ast_sha256=digest(ast.dump(fragment).encode()),
                  wheels_sha256={p.name: digest(p.read_bytes()) for p in sorted((BASE / "wheels").glob("*.whl"))})
    path = BASE / "harness.lock.json"
    if path.is_file():
        assert json.loads(path.read_bytes()) == record
    else:
        path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
