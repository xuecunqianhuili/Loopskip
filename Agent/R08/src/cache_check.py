from common import ROOT, OUT, DATA, VAE, AUX, digest, read, save
from pathlib import Path

if __name__ == "__main__":
    paths = read(ROOT / "Agent/R04/training/inputs.sha256.json")
    checked = {}
    for name, sha in paths.items():
        if not (Path(name).is_relative_to(DATA) or Path(name) == VAE.resolve()):
            continue
        assert digest(name) == sha, name
        checked[name] = sha
    for f, h in [
        (VAE, "38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981"),
        (
            AUX / "models_t5_umt5-xxl-enc-bf16.pth",
            "7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d",
        ),
    ]:
        assert checked.get(str(f.resolve())) == h or digest(f) == h
        checked[str(f)] = h
    assert len(checked) >= 51
    save(OUT / "checks/cache_hashes.json", checked)
