"""Keep the complete previous JSONL when an interrupted run replays updates."""
import json
import uuid
from pathlib import Path


def align_training_log(path: Path, completed_updates: int = 0):
    """Called by the single writer before opening its log. Router fits restart at epoch one."""
    if not path.is_file() or not path.stat().st_size:
        return
    previous = path.read_bytes()
    committed = {}
    if completed_updates:
        for line in previous.splitlines():
            try:
                step = json.loads(line)["update"]
            except (json.JSONDecodeError, KeyError, TypeError, UnicodeDecodeError):
                continue
            if isinstance(step, int) and 1 <= step <= completed_updates:
                committed[step] = line
        if len(committed) != completed_updates:
            print(f"Warning: {path} lacks {completed_updates - len(committed)} saved updates", flush=True)
    retained = b"".join(committed[i] + b"\n" for i in sorted(committed))
    if retained == previous:
        return
    backup = path.with_name(f"{path.name}.before_resume.{uuid.uuid4().hex}")
    backup.write_bytes(previous)
    tmp = backup.with_suffix(".tmp." + backup.suffix[1:])
    tmp.write_bytes(retained)
    tmp.replace(path)
    print(f"Preserved original log in {backup}, retained {len(committed)} updates", flush=True)
