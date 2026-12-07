"""Assemble the audited DFT Figure 1e strip into the existing Figure 1 SVG.

This is a source-preserving integration utility.  It edits only the known d/e
labels and removes the superseded e groups; all a--c groups are copied as their
original XML substrings.  It never edits the source SVG or candidate strip.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

MASTER_SHA = "268346cac7a2bac57c1b89a4c1eabc533ecdb002db5b858520ec0efd df2fadf2".replace(" ", "")
CANDIDATE_SHA = "634d3b28f55b732df9e861dcbeafedc533e562f7db456fe1f17cff8834547052"
FIGURE_WIDTH = 516.96
FIGURE_HEIGHT = 710.0
STRIP_Y = 574.0
STRIP_HEIGHT = FIGURE_WIDTH * 46.0 / 182.4
SVG_NS = "http://www.w3.org/2000/svg"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_svg(path: Path) -> str:
    """Read SVG text without normalising CRLF/LF line endings."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return handle.read()


def group_substring(raw: str, ident: str) -> tuple[int, int, str]:
    """Return start/end/text of one nested <g id=...> without reserialization."""
    # Keep the match independent of whitespace after the id attribute.  A
    # quote followed by ``>`` is not a ``\b`` boundary, so putting ``\b``
    # after the closing quote would miss the ordinary ``<g id="...">`` form.
    opening = re.compile(r'<g\b[^>]*\bid="' + re.escape(ident) + r'"[^>]*>')
    found = opening.search(raw)
    if not found:
        raise ValueError(f"Missing group {ident}")
    token = re.compile(r'<g\b[^>]*>|</g>')
    depth = 0
    end = None
    for match in token.finditer(raw, found.start()):
        if match.group().startswith("<g"):
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                end = match.end()
                break
    if end is None:
        raise ValueError(f"Unclosed group {ident}")
    return found.start(), end, raw[found.start():end]


def replace_text(raw: str, old: str, new: str, *, expected: int = 1) -> str:
    count = raw.count(old)
    if count != expected:
        raise ValueError(f"Expected {expected} occurrences of {old!r}; found {count}")
    return raw.replace(old, new)


def candidate_element(candidate: str) -> str:
    """Prepare candidate's root <svg> for insertion, retaining its internals."""
    candidate = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", candidate, count=1)
    candidate = re.sub(r"^\s*<!DOCTYPE[^>]*>\s*", "", candidate, count=1)
    match = re.match(r"(?P<open><svg\b[^>]*>)", candidate)
    if not match:
        raise ValueError("Candidate does not start with an SVG root")
    opening = match.group("open")
    opening = re.sub(r'\s+x="[^"]*"', "", opening)
    opening = re.sub(r'\s+y="[^"]*"', "", opening)
    opening = re.sub(r'\s+width="[^"]*"', f' width="{FIGURE_WIDTH:.8f}"', opening, count=1)
    opening = re.sub(r'\s+height="[^"]*"', f' height="{STRIP_HEIGHT:.8f}"', opening, count=1)
    opening = opening[:-1] + f' x="0" y="{STRIP_Y:.8f}">'
    nested = opening + candidate[match.end():]
    # Align the panel letter with a–d and leave clearance from the first title.
    nested = place_label(nested, "e", "36.2", "10.091876")
    return place_label(nested, "Backbone torsions · gas DFT", "48.0", None)


def place_label(raw: str, label: str, x: str, y: str | None) -> str:
    pattern = re.compile(r'(<text\b[^>]*?\bx=")[^\"]+("\s+y=")([^\"]+)'
                         r'("\s+transform="rotate\(-?0 )[^\"]+(\)">)'
                         + re.escape(label) + r'(</text>)')
    modified, n = pattern.subn(lambda m: (m[1] + x + m[2] + (y or m[3]) + m[4]
                                            + x + " " + (y or m[3]) + m[5] + label + m[6]), raw)
    if n != 1:
        raise ValueError(f"Expected one positioned text label {label!r}, found {n}")
    return modified


def assemble(master: Path, candidate: Path, out: Path) -> dict:
    if sha(master) != MASTER_SHA:
        raise ValueError("Master SVG has changed; refusing to assemble")
    if sha(candidate) != CANDIDATE_SHA:
        raise ValueError("Candidate SVG has changed; refusing to assemble")
    raw = read_svg(master)
    original = raw

    # Capture immutable evidence for all unaffected a-c groups before edits.
    preserved_ids = ["axes_1", "axes_3", "axes_5", "axes_7", "axes_9", "axes_11",
                     "axes_13", "axes_15", "axes_17", "axes_19", "axes_21",
                     "axes_28", "axes_29", "axes_30"]
    preserved = {ident: group_substring(raw, ident)[2] for ident in preserved_ids}

    # Remove old e plots and the old e heading, highest occurrence first.
    for ident in ("axes_32", "axes_27", "axes_26"):
        start, end, _ = group_substring(raw, ident)
        raw = raw[:start] + raw[end:]

    # Remove the approximate sign and the old delta-theta matching annotation.
    for ident in ("text_17", "text_16"):
        start, end, _ = group_substring(raw, ident)
        raw = raw[:start] + raw[end:]

    # Change only literal labels; angle numbers and geometry remain untouched.
    raw = replace_text(raw, ">connection plane</text>", ">six-C plane</text>")
    raw = replace_text(raw, ">carboxylate plane</text>", ">O–C–O plane</text>")
    raw = replace_text(raw, ">central layer plane</text>", ">central aryl plane</text>")
    raw = replace_text(raw, ">terminal benzoate plane</text>", ">terminal aryl plane</text>")
    raw = replace_text(raw, "d  Matched local connection angles</text>",
                       "d  Reference plane angles</text>")
    # Place labels in clear space rather than across the tilted plane edges.
    for label, x, y in (("six-C plane", "169.0", "540.5"),
                        ("central aryl plane", "421.0", "540.5"),
                        ("O–C–O plane", "181.0", "490.2"),
                        ("terminal aryl plane", "429.0", "490.2")):
        raw = place_label(raw, label, x, y)

    # Shorten only the top-level background and viewBox.  The existing panel
    # geometry is not transformed; the new strip ends at 704.37 pt.
    raw = replace_text(raw, 'height="752.4pt"', f'height="{FIGURE_HEIGHT:.1f}pt"')
    raw = replace_text(raw, 'viewBox="0 0 516.96 752.4"',
                       f'viewBox="0 0 516.96 {FIGURE_HEIGHT:.1f}"')
    line_ending = "\r\n" if "\r\n" in raw else "\n"
    raw = replace_text(raw, f"M 0 752.4 {line_ending}L 516.96 752.4",
                       f"M 0 710.0 {line_ending}L 516.96 710.0")

    # Insert the candidate before the final closing tag of figure_1.  The
    # candidate is a self-contained nested SVG with namespaced IDs.
    figure_start, figure_end, _ = group_substring(raw, "figure_1")
    insertion_at = raw.rfind("</g>", figure_start, figure_end)
    if insertion_at < 0:
        raise ValueError("Could not locate figure_1 closing tag")
    nested = candidate_element(read_svg(candidate))
    raw = raw[:insertion_at] + "  " + nested + "\n" + raw[insertion_at:]

    # Source-preserving checks for all unchanged panels.
    unchanged = {}
    for ident, before in preserved.items():
        after = group_substring(raw, ident)[2]
        if after != before:
            raise ValueError(f"Unchanged group differs: {ident}")
        unchanged[ident] = sha_bytes(after.encode("utf-8"))
    if raw.count('id="axes_26"') or raw.count('id="axes_27"') or raw.count('id="axes_32"'):
        raise ValueError("Old e groups remain")
    if "Matched local connection angles" in raw or "Δθ = 0.2" in raw or ">≈</tspan>" in raw:
        raise ValueError("Old d/e annotations remain")
    if "six-C plane" not in raw or "O–C–O plane" not in raw or "Reference plane angles" not in raw:
        raise ValueError("Required replacement labels are absent")
    ids = set(re.findall(r'\bid="([^"]+)"', raw))
    if len(ids) != len(re.findall(r'\bid="([^"]+)"', raw)):
        raise ValueError("Duplicate SVG IDs")
    refs = []
    refs.extend(re.findall(r'url\(#([^)]*)\)', raw))
    refs.extend(re.findall(r'xlink:href="#([^"]+)"', raw))
    missing = sorted(set(refs) - ids)
    if missing:
        raise ValueError(f"Unresolved SVG references: {missing[:8]}")
    if abs(FIGURE_WIDTH / STRIP_HEIGHT - 182.4 / 46.0) > 1e-9:
        raise ValueError("Strip aspect ratio changed")

    out.mkdir(parents=True, exist_ok=False)
    svg = out / "Figure_01_DFT.svg"
    with svg.open("w", encoding="utf-8", newline="") as handle:
        handle.write(raw)
    audit = {
        "status": "ASSEMBLED_EDITABLE_FIGURE",
        "master": {"path": str(master), "sha256": sha(master)},
        "candidate": {"path": str(candidate), "sha256": sha(candidate)},
        "output": {"path": str(svg), "sha256": sha(svg)},
        "layout": {"root_width_pt": FIGURE_WIDTH, "root_height_pt": FIGURE_HEIGHT,
                    "insert_y_pt": STRIP_Y, "strip_width_pt": FIGURE_WIDTH,
                    "strip_height_pt": STRIP_HEIGHT, "strip_aspect_ratio": FIGURE_WIDTH / STRIP_HEIGHT},
        "removed_groups": ["axes_26", "axes_27", "axes_32", "text_16", "text_17"],
        "relabelled": {"text_19": "six-C plane", "text_20": "O–C–O plane",
                        "text_24": "central aryl plane", "text_25": "terminal aryl plane",
                        "text_69": "d  Reference plane angles"},
        "unchanged_groups_utf8_sha256": unchanged,
        "checks": {"old_labels_absent": True, "ids_unique": True,
                    "references_resolve": True, "svg_ratio_exact": True,
                    "a_to_c_groups_byte_preserved": True,
                    "source_bytes_read_only": True},
    }
    audit_path = out / "figure_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path,
                        default=Path(__file__).parents[1] / ".." / "Hf_MOL_ChemMater_revision_20260906" / "figures" / "Figure_01_geometry_flexibility.svg")
    parser.add_argument("--candidate", type=Path,
                        default=Path(__file__).parents[1] / "figure1e_dft_candidate_20261118" / "render_v1" / "figure1e_DFT.svg")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--png-dpi", type=int, default=300)
    args = parser.parse_args()
    audit = assemble(args.master.resolve(), args.candidate.resolve(), args.out.resolve())
    try:
        import cairosvg
    except ImportError as exc:
        raise RuntimeError("CairoSVG is required for the PNG preview") from exc
    cairosvg.svg2png(url=str(args.out.resolve() / "Figure_01_DFT.svg"),
                     write_to=str(args.out.resolve() / "Figure_01_DFT.png"), dpi=args.png_dpi)
    audit["output"]["png_path"] = str(args.out.resolve() / "Figure_01_DFT.png")
    audit["output"]["png_sha256"] = sha(args.out.resolve() / "Figure_01_DFT.png")
    (args.out.resolve() / "figure_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit["status"], "svg": audit["output"]["path"],
                      "svg_sha256": audit["output"]["sha256"],
                      "png_sha256": audit["output"]["png_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
