from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMMANDS = [
    [sys.executable, "scripts/validate_data.py"],
    [sys.executable, "scripts/fit_exchange.py"],
    [sys.executable, "scripts/make_figure2.py"],
    [sys.executable, "scripts/make_figure3.py"],
    [sys.executable, "scripts/make_figure4.py"],
    [sys.executable, "scripts/make_figure5.py"],
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    [sys.executable, "scripts/checksums.py"],
]


def main() -> None:
    for command in COMMANDS:
        print(f"\n$ {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    print("\nComplete publication workflow reproduced successfully.")


if __name__ == "__main__":
    main()
