from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKSUM_FILE = ROOT / "CHECKSUMS.sha256"
INPUT_DIRS = ("data/processed", "data/reference", "data/structures", "assets")


def publication_inputs() -> list[Path]:
    paths: list[Path] = []
    for directory in INPUT_DIRS:
        paths.extend(path for path in (ROOT / directory).rglob("*") if path.is_file())
    return sorted(paths, key=lambda path: path.as_posix().lower())


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def expected_lines() -> list[str]:
    return [
        f"{digest(path)}  {path.relative_to(ROOT).as_posix()}"
        for path in publication_inputs()
    ]


def write_checksums() -> None:
    CHECKSUM_FILE.write_text(
        "\n".join(expected_lines()) + "\n",
        encoding="ascii",
        newline="\n",
    )
    print(CHECKSUM_FILE.relative_to(ROOT))


def verify_checksums() -> None:
    if not CHECKSUM_FILE.exists():
        raise FileNotFoundError("CHECKSUMS.sha256 is missing")
    observed = [
        line.strip()
        for line in CHECKSUM_FILE.read_text(encoding="ascii").splitlines()
        if line.strip()
    ]
    expected = expected_lines()
    if observed != expected:
        raise RuntimeError("Publication input checksums do not match")
    print(f"Verified {len(expected)} publication input files")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        write_checksums()
    else:
        verify_checksums()


if __name__ == "__main__":
    main()
