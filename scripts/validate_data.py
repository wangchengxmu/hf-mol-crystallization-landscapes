from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hf_mol.data import validate_publication_data


def main() -> None:
    report = validate_publication_data()
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
