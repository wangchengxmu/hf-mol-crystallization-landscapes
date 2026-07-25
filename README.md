# Hf-MOL crystallization landscapes

This repository contains the curated data and reproducible analysis workflow
for the accompanying study of automated Hf-carboxylate metal-organic layer
crystallization.

The public workflow has two purposes:

1. reconstruct the experimentally supported NTB and BTB crystallization
   landscapes and their validation; and
2. reproduce the linker-exchange, cluster-linker preassociation, BBC target
   localization, and finite-sheet Debye analyses reported in the manuscript.

Only the canonical publication workflow is retained here. Raw PXRD, NMR, and
microscopy files will be deposited separately on Zenodo and linked by DOI
before release.

## Reproduce the analysis

Create the locked Conda environment and run the complete workflow:

```bash
conda env create -f environment.yml
conda activate hf-mol-landscapes
python scripts/reproduce_all.py
```

This validates the curated tables, fits the linker-exchange model, regenerates
Figures 2–5, runs the numerical regression tests, and verifies the checksums of
all frozen publication inputs. Generated files are written under `outputs/`.

## Validate the curated data

```bash
python scripts/validate_data.py
```

The validation checks sample counts, formulation closure, publication outcome
counts, acquisition blocks, the exchange-measurement table, and the optimized
BBC recipe.

## Repository layout

```text
data/processed/   Curated, model-ready publication tables
data/structures/  PXRD-constrained Hf-BBC structural model
data/raw/         Zenodo download instructions only
assets/           Frozen molecular-structure and microscopy panels
docs/             Data definitions and scientific scope
src/hf_mol/       Reusable analysis modules
scripts/          Figure and validation entry points
tests/            Numerical and provenance checks
zenodo/           Deposit manifest template
```

## Scientific scope

The displayed probability fields are crystallization-outcome landscapes at
fixed experimental conditions, not thermodynamic equilibrium phase diagrams.
The Hf-BBC model is constrained by the experimental PXRD pattern and is not
presented as a unique crystallographic refinement.

The finite-monolayer Debye profile is calculated without a fitted zero shift.
Experimental and calculated PXRD intensities are normalized independently, so
their relative intensities are interpreted qualitatively.
