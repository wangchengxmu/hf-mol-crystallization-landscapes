# Linker Conformational Flexibility in the Assembly of Hafnium Metal-Organic Layers

This repository contains the curated publication data and reproducible analysis
workflow for the accompanying Hf-carboxylate metal-organic layer (MOL) study.
It connects automated synthesis records, campaign-specific PXRD outcomes,
composition-aware machine learning, AIMNet2 torsional profiles, site-equivalent
linker-exchange fits, and linkage-coordinate calculations.

The repository is intentionally limited to the data, analysis, and source
assets required to reproduce the publication results.

## What is reproduced

- Figure 1 molecular geometry and AIMNet2 torsional-energy panels.
- Figure 3 five-component synthesis maps and retrospective reconstruction of
  the recorded acquisition sequences.
- Figure 4 site-equivalent Dai exchange fits for NTB, BTB, BTC, and BBC,
  solution-speciation estimates, linkage coordinates, and the conformational
  assembly-window illustration.
- Supporting Hf-BBC PXRD/Debye and microscopy panels.
- Numerical regression targets for model performance, common-domain positive
  fractions, active-learning reconstruction, exchange fits, linkage
  coordinates, and AIMNet2 profiles.

Figure 2 is a static platform schematic and is retained as
`assets/figure2/Figure_02_platform.svg`; it is not generated from numerical
data.

## Reproduce the analysis

Create the locked Conda environment and run the complete workflow:

```bash
conda env create -f environment.yml
conda activate hf-mol-landscapes
python scripts/reproduce_all.py
```

If the environment already exists, update it with:

```bash
conda env update -n hf-mol-landscapes -f environment.yml --prune
```

Generated files are written under `outputs/`, which is intentionally ignored
by Git. A complete run validates the curated inputs, regenerates all numerical
figures, runs the unit tests, compares the results with frozen regression
targets, and verifies input checksums.

Individual checks can be run with:

```bash
python scripts/validate_data.py
python -m unittest discover -s tests -v
python scripts/verify_results.py
python scripts/checksums.py
```

## Endpoint definitions

The three modeled systems do not share one universal PXRD endpoint.

- NTB and BTB use `MOL product detected by PXRD` as the modeled endpoint. The
  historical Anderson-Darling Index greater than 1 was the operational
  screening criterion, and the positive records correspond to MOL products.
  The binary label does not establish phase purity.
- BBC uses target-lattice presence, combining the target phase and mixtures
  that contain its low-angle diffraction fingerprint.
- The BTC table records 201 formulations, none assigned to the target Hf-BTC
  MOL. BTC is not included in the five-component classifier comparison because
  its campaign also varied auxiliary CTAB, BDC, and ethanol inputs.

Accordingly, the NTB and BTB fields are linker-specific MOL crystallization
scores, whereas the BBC field is a target-lattice score. These synthesis
landscapes are not thermodynamic equilibrium phase diagrams.

## Interpretation of the common-domain comparison

The reported 92.7%, 68.3%, and 3.3% values are median model-positive fractions
for NTB, BTB, and BBC, respectively, evaluated at a fixed score cutoff of 0.5.
The reference compositions are sampled from a uniform Dirichlet measure
restricted to the intersection of the observed componentwise fraction ranges.
These values are model-dependent reference-domain summaries, not measured
phase volumes or ligand-specific optimal thresholds.

## Repository layout

```text
assets/             Frozen molecular, platform, and microscopy assets
data/processed/     Curated model-ready publication tables
data/reference/     Frozen numerical regression targets
data/structures/    Hf-BBC structural model used for the Debye comparison
data/raw/           Zenodo archive instructions only
docs/               Data definitions, provenance, and claim boundaries
scripts/canonical/  Current Figure 1, Figure 3, and Figure 4 workflows
src/hf_mol/         Reusable validation and exchange-fit functions
tests/              Dataset and numerical regression tests
zenodo/             Deposit-ready raw-data manifest
```

## Data availability

Compact processed tables sufficient to reproduce the reported analyses are
tracked here. Raw PXRD, NMR, microscopy, AIMNet2 trajectories, and sanitized
automation-platform source files are organized in a deposit-ready Zenodo data
package with sample crosswalks and SHA-256 checksums. The DOI will be added
after the dataset record is published.

The finite-monolayer Debye profile is calculated without a fitted zero shift.
The Hf-BBC comparison supports a layered structural assignment but is not a
unique crystallographic refinement.

The linker-exchange comparison provides an apparent site-scale descriptor,
not a complete crystallization model. BTC exchanges strongly but does not form
the target Hf-BTC MOL under the screened conditions, consistent with an
additional conformational requirement. BBC is represented by the monotonic
low-loading regime; its nonmonotonic high-loading response is retained as a
separate sensitivity analysis.
