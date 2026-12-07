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
criterion, and the positive records correspond to MOL products. The original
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

`linker_exchange_site_equivalent.csv` contains five NTB, five BTB, five BTC,
and six BBC uptake measurements. The fitted Dai response uses

```text
x = 3 C_linker / C_HCOOH
R = recovered benzoate/formate site-equivalent ratio
R = f K x / [1 + (1 - f) K x]
```

For NTB and BTB, the resolved six-proton linker signal gives
`R = I_linker/(2 I_HCOO)`. The corresponding resolved linker regions and
proton counts are used for BTC and BBC. The factor of three in `x` places all
four tritopic linkers on the same benzoate/formate site scale.

The primary apparent site coefficients are `K_site,app = 7.1592` for NTB,
`11.6429` for BTB, `8.7341` for BTC, and `1.4628` for BBC. The BBC primary fit
uses the four monotonic low-loading measurements with molecular linker/FA
ratios no greater than 0.667. A fit to all six BBC measurements gives
`K_site,app = 3.2873` with substantially poorer R-squared and leave-one-out
Q-squared values and is retained only as a sensitivity analysis. No additional
division by three is applied to any fitted coefficient.

## AIMNet2 tables

`aimnet2_profiles/` contains multistart torsional-energy envelopes.
`candidate_archive_name` identifies the selected raw NPZ by basename in the
[trajectory deposit](https://doi.org/10.5281/zenodo.21867906).

`aimnet2_target_angle_energies.csv` gives the minimum energy found within
the defined target-angle tolerance. The BBC two-torsion target penalty is
1.7063464732 kcal mol-1.

## Reference tables

For the coupled solvent-DFT torsion models, use the
[solvent-DFT dataset guide](../calculations/solvent_dft/README.md). Its
energy convention and plane-angle definition are independent of the
AIMNet2 profile tables.

`data/reference/` contains frozen publication regression targets. They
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
