LIMITS = {"lift": 400, "can": 400, "square": 400, "tool_hang": 700}


def tasks(names, rgb):
    filename = "image_v15.hdf5" if rgb else "low_dim_v15.hdf5"
    result = []
    for name in names:
        front = "sideview_image" if name == "tool_hang" else "agentview_image"
        keys = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
        result.append(dict(name=name, suite="robomimic", language=name, file=f"{name}/ph/{filename}",
                           keys=keys if rgb else keys + ["object"], grip="robot0_gripper_qpos",
                           cameras=[front, "robot0_eye_in_hand_image"] if rgb else [], limit=LIMITS[name]))
    return result
