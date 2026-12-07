# Torsional energetics of neutral linkers in DMF

This dataset describes how four tritopic carboxylic acids adopt a selected metal-binding geometry. Gaussian 16 optimizations used ωB97X-D/def2-SVP and SMD(DMF) for neutral, fully protonated molecules. The fitted surfaces use 137 BTC, 460 NTB, 83 BTB, and 107 BBC geometries. All three arms are represented, including terminal carboxylic-acid rotations.

Two quantities describe different aspects of the same orientation:

- **Electronic cost:** The lowest energy found when the angle between the central molecular plane and one specified terminal O–C–O plane is 51.4°. Values from a constrained Gaussian optimization and from a fitted torsional surface are tabulated separately.
- **Target-band fraction:** The normalized Boltzmann weight for that arm to fall between 46.4° and 56.4° at 378.15 K. The denominator includes the entire sampled torsional space. Nonuniform sampling requires dividing each Boltzmann weight by its proposal density. Unresolved angle predictions remain in the denominator and set bounds on the fraction.

These are free-linker quantities. The torsional model does not integrate over explicit solvent configurations, other protonation states, or all vibrational modes.

| Linker | Lowest fitted cost at 51.4° (kcal/mol) | Direct constrained DFT cost (kcal/mol) | One-arm target-band fraction at 105 °C |
| --- | ---: | ---: | ---: |
| BTC | 3.35 | 3.19 | 0.58% |
| NTB | 0.11 | 0.10 | 15.89% |
| BTB | 0.14 | 0.14 | 14.2–14.7% |
| BBC | 0.25 | 0.28 | 9.17% |

The fitted and direct optimizations allow different coordinates to relax. For BTC, NTB, and BBC the displayed fraction is the mean of the two seed estimates, rounded. For BTB the interval also includes probability mass whose predicted angle cannot be assigned; it is not a confidence interval.

## Data

Download the [solvent-DFT supplement](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/releases/download/solvent-dft-v1/hf-mol-solvent-dft-v1.zip) and check its SHA-256 against [SHA256SUMS](SHA256SUMS). The archive separates geometries and atom-indexed coordinates (`observations/`), Gaussian input and output records (`gaussian/`), integration arrays (`integrations/`), and target energies and prediction tests (`results/`). For BTB and BBC, `sampling/` supplies the models and proposal data necessary to generate the samples again.

## Run the calculations

Use Python 3.10 and the pinned numerical packages in [requirements-sampling.txt](requirements-sampling.txt). From this directory:

```bash
python -m pip install -r requirements-sampling.txt
python target_band.py hf-mol-solvent-dft-v1.zip
python -m zipfile -e hf-mol-solvent-dft-v1.zip solvent-data
python regenerate_sampling.py --supplement solvent-data --output fresh-samples --jobs 4
python verify_sampling_archive.py --archive hf-mol-solvent-dft-v1.zip --output fresh-samples --report archive-check.json
```

`target_band.py` reads the saved samples, calculates the one-arm fraction separately for two integration seeds per linker, and checks sample counts, effective sample sizes, and the numerical bounds against the reference table.

`regenerate_sampling.py` tests a different step: it generates new scrambled Sobol sequences from the stored seeds, transforms them using the proposal, and evaluates the fitted models. It does not use the saved angles or energies to generate predictions. Those arrays provide the comparison after sampling. Choose a new output directory. Neither command launches Gaussian, runs a geometry optimization, or refits the energy surface.

The 1,024-bin proposal is used for the main BTB and BBC estimates; the 2,048-bin proposal tests sensitivity to the sampling grid. The [verification record](verification/sampling_audit.json) covers eight integrations (two linkers × two seeds × two grids). Each regenerated all 65,536 points, including the first 16,384, without reusing predictions. The archive check also compares that prefix to the precursor arrays. Matching the stored arrays checks the implementation, not the accuracy of the fitted surface as a physical model.

## Source code and results

- [Per-seed reference fractions](reference/analysis/final_population_summary.csv) and [target electronic energies](reference/figures/final_target_costs.csv).
- [Fitted-surface search algorithm](reference/analysis/search_final_target.py) and [fit and prediction source code](source/reanalysis/ikkem_dft_conformers_20261110/).
- [BTB and BBC importance-sampling provenance](cache_generation_provenance/README.md).

To compare with experiment, use the [reaction records and diffraction endpoint definitions](../../docs/data_dictionary.md). A target-band fraction for one free-linker arm is not a probability of crystallization.
