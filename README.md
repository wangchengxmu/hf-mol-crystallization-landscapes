# Hafnium metal–organic layer crystallization landscapes

How do linker conformation and reagent concentrations affect the formation of hafnium–carboxylate layers? This repository contains experimental synthesis records for BTC, NTB, BTB, and BBC, models of the observed crystallization conditions, and calculations of the energy required for a free linker to adopt a selected coordination geometry.

| Question | Inputs and analysis |
| --- | --- |
| Under which conditions is the target detected? | [Reaction records and diffraction labels](docs/data_dictionary.md), five-component classification models, and reconstruction of the active-learning sequence |
| How readily can a neutral linker reach the target orientation? | [Solvent-DFT conformational analysis](calculations/solvent_dft/README.md): optimized structures, periodic torsional energy models, constrained target energies, and one-arm and simultaneous three-arm populations |
| How do acid, base, linker, and node concentrations affect exchange? | [Uptake data and site-equivalent exchange equation](docs/data_dictionary.md#linker-exchange-table), speciation estimates, and linkage coordinates |

## Data

- [Experimental records and AIMNet2 trajectories](https://doi.org/10.5281/zenodo.21867906): synthesis conditions, PXRD, uptake measurements, and characterization.
- [Download the solvent-DFT supplement](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/releases/download/solvent-dft-v2/hf-mol-solvent-dft-v2.zip) · [Sampling instructions and checksums](calculations/solvent_dft/README.md). The ZIP contains electronic energies and geometries for the neutral linkers in implicit DMF, fitted torsional models, and integration samples. These data are separate from the AIMNet2 trajectories.

## Run the analyses

Start from the [complete source ZIP](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/archive/refs/heads/main.zip) or a fresh clone. Two independent commands use different numerical environments. Neither calls a remote service.

### Solvent DFT

Download the [v2 data ZIP](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/releases/download/solvent-dft-v2/hf-mol-solvent-dft-v2.zip) to the repository root. Keep it compressed. With Python 3.10, run:

```bash
python -m pip install -r calculations/solvent_dft/requirements-sampling.txt
python calculations/solvent_dft/reproduce.py hf-mol-solvent-dft-v2.zip --out dft-results --full --jobs 2
```

This checks the Gaussian records, refits the selected surfaces, reoptimizes target costs, regenerates the samples for all four linkers and verifies both populations per seed. Use a new results directory. Omit `--full` only to use saved samples. For reference frequencies, tilt checks and event support, run `python calculations/solvent_dft/diagnostics.py hf-mol-solvent-dft-v2.zip --out dft-results/diagnostics`. [Methods, assumptions and result files](calculations/solvent_dft/README.md).

### Synthesis, uptake and reaction conditions

The inputs for this part are distributed in the source tree. Use the pinned environment:

```bash
conda env create -f environment.yml
conda activate hf-mol-landscapes
python scripts/reproduce_all.py
```

Results are written under `outputs/`. Use [trial-level results](docs/trial_analysis.md) for linkage coordinates and acid distributions. [Scope and limitations](docs/reproducibility_scope.md) distinguishes supplied observations, intermediate inputs, fitted scores and sensitivity checks. Archived AIMNet2 scans are summarized separately; they are not the solvent-DFT results.

### Hf–BBC finite monolayer

Run `python scripts/bbc_debye.py` to compute a 3–20° powder pattern from
the [CIF](data/structures/hf_bbc_structural_model.cif) alone, or add
`--compare` to check it against the archived simulation and processed scan.
The [independent implementation](docs/bbc_debye.md) reproduces the five
assigned maxima on the 0.005° grid but not all intensity digits. The original
profile is retained separately. No DFT download is needed.

## Interpret the results

For NTB and BTB the binary diffraction label means that the MOL product was detected; it does not establish phase purity. For BBC the positive label includes mixtures with the target-lattice signature. None of the 201 BTC conditions was assigned to the target layer. The resulting synthesis maps describe observed outcomes, not thermodynamic equilibrium phase boundaries.

For the free-linker calculations, the target is the acute angle between the central molecular plane and the terminal O–C–O plane of a specified arm. The lowest electronic energy found at 51.4° and the fraction of torsional configurations within 51.4° ± 5° answer different questions. A second integral requires all three arms to fall in the same band simultaneously. Each fraction is conditional on the fitted energy and angle models; it is not a predicted synthesis yield.
