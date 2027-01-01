"""Validate the probe counters against the small traversal examples."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
expected = {
    "positive": dict(Direct=128, Bounds=128, Empty=64),
    "escape": dict(Direct=64, Proven=0),
    "meta": dict(Proven=64, Bounds=0),
    "negative_step": dict(Bounds=64, Empty=32),
    "rebind": dict(Direct=64, Bounds=32, Empty=32),
    "stopped": dict(Empty=64, Observable=64, Candidate=0),
    "wrap": dict(Bounds=64, Empty=0),
}

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as out:
        files = [here / "fixtures" / (name + ".lua") for name in expected]
        subprocess.run([sys.executable, here / "measure.py", *sys.argv[1:],
                        "--out", out, *files], check=True)
        for name, checks in expected.items():
            totals = json.loads((Path(out) / (name + ".json")).read_bytes())["totals"]
            for key, count in checks.items():
                if totals[key] != count:
                    raise AssertionError(f"{name} expected {key}={count}, got {totals[key]}")
