# Provenance and curation

The processed tables are frozen publication inputs derived from the source
experimental and computational records. Public sample identifiers are stable
within this release. Labels and stock definitions are supplied inputs, not independently
verified measurements. Some trace files recur across identifiers. A repeated
trace is not independent diffraction evidence. Preserve sample IDs in any
reanalysis and review original acquisition records before changing labels.

## Curation decisions represented in this release

- NTB and BTB use MOL-product detection by PXRD as the modeled endpoint. The
  historical Anderson-Darling Index greater than 1 remains documented as the
  operational screening criterion; positive records reflect the supplied labels but do not constitute phase-purity assignments.
- BBC PXRD outcomes are classified by a common four-category definition, with
  target-lattice presence used as the binary modeled endpoint.
- The BBC acquisition sequence contains 92 initial reactions followed by
  blocks of 12, 10, 10, and 10 reactions.
- Linker uptake is fitted with the site-equivalent Dai equation. The apparent
  coefficients are 7.1592 for NTB, 11.6429 for BTB, 8.7341 for BTC, and
  1.4628 for the monotonic low-loading BBC regime. The all-six-point BBC fit is
  retained as a sensitivity result rather than used for the reference linkage
  coordinates. No fitted coefficient is divided by three after fitting.
- The separate historical AIMNet2 multistart torsional envelopes give a BBC target-angle penalty of
  1.7063464732 kcal mol-1.
- The Hf-BBC Debye comparison applies no fitted zero shift and is reported as
  structural support rather than a unique refinement.

Solvent-DFT observations are grouped by linker: BTC (137), NTB (460), BTB
(83), and BBC (107). The neutral-linker calculations used implicit DMF.
See the [energy and population definitions](../calculations/solvent_dft/README.md)
before comparing these results with the AIMNet2 torsion envelopes.

## Integrity controls

`scripts/validate_data.py` checks counts, endpoints, formulation closure,
exchange measurements, and structural inputs. `scripts/verify_results.py`
compares regenerated numerical outputs with `data/reference/`.
`CHECKSUMS.sha256` covers all tracked processed data, reference targets,
structures, and figure assets.
