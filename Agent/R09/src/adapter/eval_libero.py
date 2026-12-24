"""R05 LIBERO observation convention, task limits and command conversion."""

from typing import List
import math
import numpy as np

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
MAX_STEPS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400, "libero_10": 700}
SETTLING_STEPS = 30
NOOP = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
RESOLUTION = 256


def wilson_ci95(successes: int, total: int):
    if total <= 0:
        return [None, None]
    z = 1.96
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64, copy=True)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def camera_images(obs):
    return (
        np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
        np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
    )


def format_views(views):
    import torch
    from torchvision.transforms.functional import resize

    views = [
        resize(torch.from_numpy(view).permute(2, 0, 1).float() / 255.0, [224, 224], antialias=True)
        for view in views
    ]
    return (torch.cat(views, dim=-1) * 2.0 - 1.0).contiguous()


def observation_state(obs):
    return np.concatenate(
        [obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]
    )


def format_observation(obs):
    return format_views(camera_images(obs)), observation_state(obs)


def to_libero_actions(chunk: np.ndarray) -> np.ndarray:
    actions = np.array(chunk, dtype=np.float32, copy=True)
    actions[:, -1] = np.sign(-(2.0 * actions[:, -1] - 1.0))
    return actions


def action_diff_mse(actions: List[List[float]], order: int):
    if len(actions) <= order:
        return None
    arr = np.asarray(actions, dtype=np.float64)
    return float(np.mean(np.diff(arr[:, :-1], n=order, axis=0) ** 2))
