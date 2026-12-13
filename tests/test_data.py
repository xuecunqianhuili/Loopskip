import h5py
import numpy as np
import torch
from loopskip.models import ModelConfig
from loopskip.data.robomimic_datamodule import TrajectoryDataset


def test_train_only_statistics_and_padding(tmp_path):
    path = tmp_path / "data.hdf5"
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        for i, scale in enumerate((1., 100.)):
            demo = data.create_group(f"demo_{i}")
            demo.create_dataset("actions", data=np.ones((3, 2), dtype=np.float32) * scale)
            demo.create_group("obs").create_dataset("state", data=np.ones((3, 2), dtype=np.float32) * scale)
    spec = {"proprio_keys": ["state"], "tasks": [{"name": "test", "path": str(path), "splits": {"train": ["demo_0"], "val": ["demo_1"]}}]}
    cfg = ModelConfig(action_dim=3, proprio_dim=4, horizon=4)
    train = TrajectoryDataset(spec, cfg)
    val = TrajectoryDataset(spec, cfg, "val", train.stats)
    assert train.stats["action"]["mean"][:2] == [1., 1.]
    assert train[2]["mask"].sum() == 2
    assert train[0]["mask"].sum() == 6
    assert torch.count_nonzero(train[0]["actions"][:, 2:]) == 0
    assert train[0]["trajectory"] != val[0]["trajectory"]
