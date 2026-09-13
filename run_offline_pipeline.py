"""
Root Entry Point for the Master Offline RAG Pipeline.

Delegates directly to offline/run_offline_pipeline.py.
"""

from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    offline_runner = Path(__file__).resolve().parent / "offline" / "run_offline_pipeline.py"
    if not offline_runner.exists():
        print(f"[ERROR] Offline runner not found at: {offline_runner}", file=sys.stderr)
        sys.exit(1)

    cmd = [sys.executable, str(offline_runner)] + sys.argv[1:]
    res = subprocess.run(cmd)
    sys.exit(res.returncode)
