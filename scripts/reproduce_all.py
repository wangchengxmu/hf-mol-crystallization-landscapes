from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMMANDS = [
    [sys.executable, "scripts/validate_data.py"],
    [sys.executable, "scripts/fit_exchange.py"],
    [sys.executable, "scripts/make_exchange_figures.py"],
    [sys.executable, "scripts/canonical/summarize_aimnet2_profiles.py"],
    [sys.executable, "scripts/canonical/evaluate_active_learning.py"],
    [sys.executable, "scripts/canonical/make_figure3.py"],
    [sys.executable, "scripts/canonical/calculate_linkage_coordinates.py"],
    [sys.executable, "scripts/trial_analysis.py"],
    [sys.executable, "scripts/canonical/make_figure4.py"],
    [sys.executable, "scripts/map_checks.py"],
    [sys.executable, "scripts/check_layer_geometry.py"],
    [sys.executable, "scripts/bbc_debye.py", "--compare"],
    [sys.executable, "scripts/make_bbc_structure.py"],
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    [sys.executable, "scripts/verify_results.py"],
    [sys.executable, "scripts/checksums.py"],
]


def main() -> None:
    environment = os.environ.copy()
    environment.update(PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1", MPLBACKEND="Agg")
    for command in COMMANDS:
        print(f"\n$ {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True, env=environment)
    print("\nReaction, exchange, CIF and archived profile checks passed. Run calculations/solvent_dft/reproduce.py separately for solvent DFT.")


if __name__ == "__main__":
    main()
