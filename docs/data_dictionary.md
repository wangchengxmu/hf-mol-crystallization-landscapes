# Data dictionary

## Formulation convention

Each screening formulation is represented by five non-negative stock-volume
fractions that sum to one:

- `water_fraction`
- `hf_fraction`
- `linker_fraction`
- `formic_acid_fraction`
- `tea_fraction`

The fixed recipe unit is 1.00 mL. Three identical recipe units were loaded to
form one 3.00 mL reaction plug. Nominal added concentrations are calculated
from the corresponding stock concentration and stock-volume fraction.

## NTB and BTB outcomes

`pxrd_outcome` is the audited binary outcome used in the manuscript:

- `product_diffraction_detected`
- `product_diffraction_not_detected`

It refers to diffraction assigned to the intended product family, not generic
crystallinity or phase purity.

`formulation_group_id` identifies repeated recipes with the same five
composition fractions. It is used to keep matched formulations together during
cross-validation.

## BBC outcomes

`pxrd_class` uses one publication-wide four-category definition:

- `no_target_signature`
- `mixed_phase`
- `other_crystalline`
- `target_phase`

`target_lattice_present` combines `mixed_phase` and `target_phase` and is the
endpoint modelled in the retrospective BBC occurrence field.

`acquisition_block` is a chronological publication label (`initial`,
`block_1`, ..., `block_4`). It does not expose historical folder numbering.

## Concentration columns

- `water_mM`: nominal water concentration from the dispensed water fraction.
- `hf_mM`: nominal Hf precursor concentration.
- `linker_mM`: nominal linker concentration.
- `formic_acid_M`: nominal total added formic-acid concentration.
- `tea_mM`: nominal triethylamine concentration.

These are added concentrations, not independently measured free-solution
activities.

## Representative BBC PXRD

`bbc_representative_pxrd.csv` contains the four traces displayed in Figure 4.
All traces use the same minimum-filter baseline correction, Gaussian smoothing
and unit-maximum normalization. The complete, unprocessed PXRD archive will be
released on Zenodo under the corresponding `raw_pxrd_record_id` values.

## Hf-BBC structural comparison

`hf_bbc_pxrd_comparison.csv` contains the processed 3–20 degree experimental
PXRD profile and the finite-monolayer Debye profile used in Figure 5. No zero
shift is fitted or applied. The two profiles are independently normalized.

`hf_bbc_reflections.csv` contains the periodic reference positions and the
corresponding maxima in the finite-sheet Debye profile. Reflection labels are
used as structural guides rather than as a full crystallographic refinement.

`hf_bbc_structural_model.cif` is the PXRD-constrained finite-sheet model used
for the Debye calculation and top-view structural illustration.
