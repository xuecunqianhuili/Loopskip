"""LIBERO uses the same demo_N/obs/actions HDF5 schema as robomimic.

Use ee_pos, ee_ori, gripper_states for proprio; agentview_rgb,
eye_in_hand_rgb for cameras. Language vectors are explicit manifest inputs,
and are stored in the checkpoint for identical rollout conditioning.
"""
from .robomimic_datamodule import TrajectoryDataset

LiberoDataset = TrajectoryDataset

