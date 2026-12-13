import argparse
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from loopskip.models.depth_router import DepthRouter
from loopskip.eval.oracle_labeller import choose_gears
from loopskip.utils.runtime import seed_all, atomic_save, append_json, to_device, load_config


class OracleDataset(Dataset):
    def __init__(self, path, mode, allowed, epsilon_start, epsilon_end):
        self.root = Path(path)
        self.meta = json.loads((self.root / "manifest.json").read_text())
        self.ends = np.cumsum([s["count"] for s in self.meta["shards"]])
        self.mode, self.allowed = mode, tuple(allowed)
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.cache = OrderedDict()
        if not len(self.ends) or self.ends[-1] == 0:
            raise ValueError("Empty oracle dataset")

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        si = int(np.searchsorted(self.ends, index, side="right"))
        offset = int(index - (self.ends[si - 1] if si else 0))
        if si not in self.cache:
            data = torch.load(self.root / self.meta["shards"][si]["path"], weights_only=False)
            data["labels"], data["matched"] = choose_gears(data["errors"], data["t"], self.epsilon_start, self.epsilon_end, self.allowed)
            self.cache[si] = data
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(si)
        data = self.cache[si]
        return {"features": data[f"features_{self.mode}"][offset], **{k: data[k][offset] for k in ("proprio", "t", "labels", "matched")}}


class ShardSampler(Sampler):
    """Shuffle shards and rows while reading each shard once per epoch."""
    def __init__(self, dataset, seed):
        self.dataset, self.seed, self.epoch = dataset, seed, 0

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        for shard in torch.randperm(len(self.dataset.ends), generator=rng).tolist():
            start = int(self.dataset.ends[shard - 1]) if shard else 0
            count = int(self.dataset.ends[shard]) - start
            yield from (start + i for i in torch.randperm(count, generator=rng).tolist())


def load_router(path, device="cpu", backbone_hash=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if backbone_hash is not None and checkpoint["backbone_sha256"] != backbone_hash:
        raise ValueError("Router was trained on a different backbone checkpoint")
    model = DepthRouter(**checkpoint["router_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def train(config):
    seed_all(config["seed"])
    torch.set_num_threads(2)
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    rc = config["router"]
    common = (rc["mode"], rc["allowed_gears"], config["epsilon_start"], config["epsilon_end"])
    train_set = OracleDataset(config["data"]["train"], *common)
    val_set = OracleDataset(config["data"]["val"], *common)
    if train_set.meta["split"] != "train" or val_set.meta["split"] != "val":
        raise ValueError("Router needs trajectory-disjoint train/val oracle caches")
    if train_set.meta["checkpoint_sha256"] != val_set.meta["checkpoint_sha256"]:
        raise ValueError("Train and validation oracle caches use different backbones")
    device = config["train"]["device"]
    model = DepthRouter(**rc).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["train"]["lr"])
    train_sampler = ShardSampler(train_set, config["seed"])
    train_loader = DataLoader(train_set, batch_size=config["train"]["batch_size"], sampler=train_sampler)
    val_loader = DataLoader(val_set, batch_size=config["train"]["batch_size"])
    best = float("inf")
    for epoch in range(config["train"]["epochs"]):
        train_sampler.epoch = epoch
        model.train()
        for batch in train_loader:
            batch = to_device(batch, device)
            logits = model(batch["features"], batch["proprio"], batch["t"])
            loss = F.cross_entropy(logits, batch["labels"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        total_loss, correct, matched, count = 0., 0, 0, 0
        histogram = torch.zeros(7, dtype=torch.long)
        with torch.inference_mode():
            for batch in val_loader:
                batch = to_device(batch, device)
                logits = model(batch["features"], batch["proprio"], batch["t"])
                total_loss += float(F.cross_entropy(logits, batch["labels"], reduction="sum"))
                prediction = logits.argmax(-1)
                correct += int((prediction == batch["labels"]).sum())
                matched += int(batch["matched"].sum())
                count += len(prediction)
                histogram += torch.bincount(prediction.cpu(), minlength=7)
        row = {"epoch": epoch + 1, "val_ce": total_loss / count, "val_accuracy": correct / count,
               "oracle_tolerance_met_fraction": matched / count, "prediction_histogram": histogram.tolist()}
        append_json(out / "metrics.jsonl", row)
        print(json.dumps(row), flush=True)
        payload = {"model": model.state_dict(), "router_config": rc, "config": config,
                   "backbone_sha256": train_set.meta["checkpoint_sha256"], "metrics": row}
        atomic_save(payload, out / "latest.pt")
        if row["val_ce"] < best:
            best = row["val_ce"]
            atomic_save(payload, out / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args, overrides = parser.parse_known_args()
    train(load_config(args.config, overrides))

