"""One prior prediction per active session. Times are relative to its start."""
import numpy as np

def forecast(cmd, prior):
    grip = cmd[:, -1].astype(int).tolist()
    assert len(grip) == 32
    before = prior["last"] if prior is not None else grip[0]
    edges = np.flatnonzero(np.diff([before] + grip[:30])).tolist()
    floor = 5 if any(10 <= j < 20 for j in edges) else 4 if edges else 0
    return dict(last=grip[9], overlap=grip[10:20], edges=edges, floor=floor)

def apply(gears, history, early, mode, records):
    routed = []
    for i, (joint, prev) in enumerate(zip(gears, history, strict=True)):
        floor = prev["floor"] if prev is not None else 0
        if early is not None:
            est = early[i]
            records[i]["preview"] = est
            if prev is None:
                if len(set(est)) > 1:
                    floor = 5
            elif prev["overlap"] != est:
                floor = 6
        records[i]["joint"].append(joint)
        records[i]["floor"].append(floor)
        routed.append(min(3 if mode == "fast12" else 6, max(floor, joint)))
    return routed
