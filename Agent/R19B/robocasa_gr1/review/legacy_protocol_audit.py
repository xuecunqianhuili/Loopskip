"""CPU-only render identity comparison. No scoring or renderer execution."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from stats19 import *

def nonimage(scene):
    out={k:v for k,v in scene.items() if k not in ("initial_obs","frame_evidence")}
    out["fields"] = {k:v for k,v in out["fields"].items() if k != "video.ego_view"}
    return out

if __name__ == "__main__":
    dest=Path(__file__).resolve().parent
    file=A/f"{GR1}.protocol.json"
    protocol=read(file)
    require(protocol["status"] == "READY" and HIST_GR1 in protocol["incompatible_signatures"],"unexpected protocol")
    for pin in ("initial_states","layout","reset_manifest"):
        require(sha(Path(protocol[pin]["path"])) == protocol[pin]["sha256"],pin)
    prior=H/GR1/"plans/eval"/HIST_GR1/"full"
    corrected=Path(protocol["scene_bank"])
    index=read(Path(protocol["initial_states"]["path"]))
    layout=signed(Path(protocol["layout"]["path"]))
    reg=signed(Path(protocol["reset_manifest"]["path"]))
    require(len(index)==len(layout)==len(reg["reset"])==1200 and digest(layout)==reg["layout"],"layout")
    out = []
    for row,t in zip(index,layout):
        name=f'{t["cell"]:03d}-{t["trial"]:03d}'
        require(name==row["id"],name)
        old=signed(prior/(name+".json"))
        require(nonimage(old)==row["nonimage"] and digest(nonimage(old))==row["reset_sha256"]==reg["reset"][name],name)
        newer=corrected/(name+".json")
        if newer.exists():
            new=signed(newer)
            require(row["nonimage"]==nonimage(new),name)
            out.append(dict(name=name,reset=row["reset_sha256"],old_initial_obs=old["initial_obs"],new_initial_obs=new["initial_obs"],
                            old_rgb=old["frame_evidence"]["latest_rgb"]["sha256"],new_rgb=new["frame_evidence"]["latest_rgb"]["sha256"],
                            old_raw=old["frame_evidence"]["ego_upright"]["sha256"],new_raw=new["frame_evidence"]["ego_upright"]["sha256"]))
    rows=dest/"legacy_frame_comparison.jsonl"
    store(rows,jsonlines(out))
    doc=dict(utc=now(),scored=False,protocol_version=protocol["version"],handoff_sha256=sha(file),prior=str(prior),
             corrected=str(corrected),reset_identities=len(index),frames_available=len(out),ledger=str(rows),sha256=sha(rows),
             different_policy_rgb=sum(r["old_rgb"]!=r["new_rgb"] for r in out),different_raw=sum(r["old_raw"]!=r["new_raw"] for r in out),
             reuse_historical_score=False,reason=protocol["compatibility"])
    store(dest/"legacy_protocol_audit.json",doc)
    print(doc)
