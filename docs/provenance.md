# Provenance and curation

The processed tables are frozen publication inputs derived from the source
experimental and computational records. Public sample identifiers are stable
within this release. Raw archives include a crosswalk from publication
identifiers to the deposited source records.

## Curation decisions represented in this release

- NTB and BTB use MOL-product detection by PXRD as the modeled endpoint. The
  historical Anderson-Darling Index greater than 1 remains documented as the
  operational screening criterion; the positive records correspond to MOL
  products but do not constitute phase-purity assignments.
- BBC PXRD outcomes are classified by a common four-category definition, with
  target-lattice presence used as the binary modeled endpoint.
- The BBC acquisition sequence contains 92 initial reactions followed by
  blocks of 12, 10, 10, and 10 reactions.
- Linker uptake is fitted with the site-equivalent Dai equation. The fitted
  coefficients are 7.1592 for NTB and 11.6429 for BTB and are not divided by
  three after fitting.
- AIMNet2 multistart torsional envelopes give a BBC target-angle penalty of
  1.7063464732 kcal mol-1.
- The Hf-BBC Debye comparison applies no fitted zero shift and is reported as
  structural support rather than a unique refinement.

Only the source records and derived quantities used in the publication are
included. Exploratory analyses and superseded intermediate exports are outside
the scope of this release.

## Integrity controls

`scripts/validate_data.py` checks counts, endpoints, formulation closure,
exchange measurements, and structural inputs. `scripts/verify_results.py`
compares regenerated numerical outputs with `data/reference/`.
`CHECKSUMS.sha256` covers all tracked processed data, reference targets,
structures, and figure assets.
