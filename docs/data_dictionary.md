# Data dictionary

## Formulation tables

For NTB, BTB, and BBC, each recipe is represented by five non-negative
stock-volume fractions that sum to one:

- `water_fraction`
- `hf_fraction`
- `linker_fraction`
- `formic_acid_fraction`
- `tea_fraction`

`water_mM`, `hf_mM`, `linker_mM`, `formic_acid_M`, and `tea_mM` are nominal
added concentrations calculated from the corresponding stock concentration and
stock-volume fraction. They are not measured free-solution activities.

`formulation_group_id` identifies duplicate or near-duplicate recipes kept in
the same cross-validation fold. `acquisition_order` gives chronological order,
and `acquisition_block` gives the publication-facing experimental block.

The BTC campaign contains additional programmed fractions for CTAB-containing
water, BDC, and ethanol. These are retained in `btc_formulations.csv`; the five
primary fractions therefore need not close to one for BTC.

## Analysis endpoints

Every formulation table includes `analysis_endpoint`, `analysis_positive`, and
`analysis_note` so that the modeled label is explicit.

### NTB and BTB

`analysis_endpoint = mol_product_detected_by_pxrd` is the modeled endpoint. An
Anderson-Darling Index greater than 1 was the historical operational screening
criterion, and the positive records correspond to MOL products. The legacy
`pxrd_outcome` strings are retained for traceability. This binary endpoint
supports MOL crystallization landscapes but is not a phase-purity assignment.

### BBC

`pxrd_class` uses four categories:

- `no_target_signature`
- `mixed_phase`
- `other_crystalline`
- `target_phase`

`target_lattice_present` and `analysis_positive` combine `mixed_phase` and
`target_phase`. The curated counts are 99 no-target, 18 mixed, 8 other
crystalline, and 9 target-phase reactions.

### BTC

`analysis_endpoint = target_hf_btc_mol_assigned`. All 201 recorded formulations
have `analysis_positive = false`. Historical classes are retained in
`original_class` but are not treated as target-Hf-BTC assignments.

## Linker-exchange table

`linker_exchange_site_equivalent.csv` contains five NTB and five BTB uptake
measurements. The fitted Dai response uses

```text
x = 3 C_linker / C_HCOOH
R = I_linker / (2 I_HCOO)
R = f K x / [1 + (1 - f) K x]
```

The factors of three and two put the axes on benzoate/formate site equivalents.
The fitted site coefficients are used directly: `K = 7.1592` for NTB and
`K = 11.6429` for BTB. No additional division by three is applied.

## AIMNet2 tables

`aimnet2_profiles/` contains compact multistart torsional envelopes used to
regenerate Figure 1. `candidate_archive_name` identifies the selected raw NPZ
record by basename; the complete trajectory archives will be deposited on
Zenodo.

`aimnet2_target_angle_energies.csv` gives the minimum energy found within
the defined target-angle tolerance. The BBC two-torsion target penalty is
1.7063464732 kcal mol-1.

## Reference tables

`data/reference/` contains frozen current-manuscript regression targets. They
are compared with regenerated outputs by `scripts/verify_results.py` and are
not additional experimental observations.

The common-domain positive fractions use a fixed score cutoff of 0.5 and a
uniform Dirichlet reference measure restricted to the intersection of the
observed componentwise fraction ranges.

## BBC structural tables

`bbc_representative_pxrd.csv` contains four processed class-representative
traces. `hf_bbc_pxrd_comparison.csv` contains the processed 3-20 degree
experimental profile and finite-monolayer Debye profile. No zero shift is
fitted or applied, and the profiles are normalized independently.

`hf_bbc_reflections.csv` contains periodic reference positions and nearby
finite-sheet Debye maxima. Reflection labels guide the assignment but do not
constitute a full crystallographic refinement.

`hf_bbc_structural_model.cif` is the structural model used for the Debye
comparison and top-view illustration.
