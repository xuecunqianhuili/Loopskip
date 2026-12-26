"""Run the current CPU-only scheduler suite."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[2] / "accel/tests/test_schedule.py"), run_name="__main__")
