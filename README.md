# Hafnium metal–organic layer crystallization landscapes

How do linker conformation and reagent concentrations affect the formation of hafnium–carboxylate layers? This repository contains experimental synthesis records for BTC, NTB, BTB, and BBC, models of the observed crystallization conditions, and calculations of the energy required for a free linker to adopt a selected coordination geometry.

| Question | Inputs and analysis |
| --- | --- |
| Under which conditions is the target detected? | [Reaction records and diffraction labels](docs/data_dictionary.md), five-component classification models, and reconstruction of the active-learning sequence |
| How readily can a neutral linker reach the target orientation? | [Solvent-DFT conformational analysis](calculations/solvent_dft/README.md): optimized structures, coupled torsional energy models, constrained target energies, and one-arm populations |
| How do acid, base, linker, and node concentrations affect exchange? | [Uptake data and site-equivalent exchange equation](docs/data_dictionary.md#linker-exchange-table), speciation estimates, and linkage coordinates |

## Data

- [Experimental records and AIMNet2 trajectories](https://doi.org/10.5281/zenodo.21867906): synthesis conditions, PXRD, uptake measurements, and characterization.
- [Download the solvent-DFT supplement](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/releases/download/solvent-dft-v1/hf-mol-solvent-dft-v1.zip) · [Sampling instructions and checksums](calculations/solvent_dft/README.md). The ZIP contains electronic energies and geometries for the neutral linkers in implicit DMF, fitted torsional models, and integration samples. These data are separate from the AIMNet2 trajectories.

## Run the analyses

For the experimental and AIMNet2 analyses, create the environment and run:

```bash
conda env create -f environment.yml
conda activate hf-mol-landscapes
python scripts/reproduce_all.py
```

Results are written under `outputs/`. For the solvent-DFT integrations, use the [separate Python environment and commands](calculations/solvent_dft/README.md). Generating new torsional samples using the fitted surfaces does not require Gaussian, a GPU, or access to a computing cluster.

## Interpret the results

For NTB and BTB the binary diffraction label means that the MOL product was detected; it does not establish phase purity. For BBC the positive label includes mixtures with the target-lattice signature. None of the 201 BTC conditions was assigned to the target layer. The resulting synthesis maps describe observed outcomes, not thermodynamic equilibrium phase boundaries.

For the free-linker calculations, the target is the acute angle between the central molecular plane and the terminal O–C–O plane of one specified arm. The lowest electronic energy found at 51.4° and the fraction of torsional configurations within 51.4° ± 5° answer different questions. The latter is conditional on the fitted energy and angle models; it is not a predicted synthesis yield.
