# Torsional energetics of neutral linkers in DMF

This dataset describes how four tritopic carboxylic acids adopt a selected metal-binding geometry. Gaussian 16 optimizations used ωB97X-D/def2-SVP and SMD(DMF) for neutral, fully protonated molecules. The fitted surfaces use 137 BTC, 460 NTB, 83 BTB, and 107 BBC geometries. All three arms are represented, including terminal carboxylic-acid rotations.

Two quantities describe different aspects of the same orientation:

- **Electronic cost:** The lowest energy found when the angle between the central molecular plane and one specified terminal O–C–O plane is 51.4°. Values from a constrained Gaussian optimization and from a fitted torsional surface are tabulated separately.
- **Target-band fraction:** The normalized Boltzmann weight for that arm to fall between 46.4° and 56.4° at 378.15 K. The denominator includes the entire sampled torsional space. Nonuniform sampling requires dividing each Boltzmann weight by its proposal density. Unresolved angle predictions remain in the denominator and set bounds on the fraction.

These are free-linker quantities. The torsional model does not integrate over explicit solvent configurations, other protonation states, or all vibrational modes.

| Linker | Fitted cost | Direct DFT cost | Arm 0 (%) | All three (%) |
| --- | ---: | ---: | ---: | ---: |
| BTC | 3.3474 | 3.1863 | 0.573–0.596 | 0.0000067–0.0000134 |
| NTB | 0.1086 | 0.1006 | 15.890–15.894 | 0.352–0.356 |
| BTB | 0.1373 | 0.1431 | 14.213–14.688 | 0.275–0.322 |
| BBC | 0.2508 | 0.2837 | 9.099–9.246 | 0.060–0.073 |

Electronic energies in kcal/mol. Ranges span both seeds and, for BTB, unresolved membership. They are not confidence intervals. The BTC joint event has just 6 and 16 hits. The BTB and BBC joint estimates depend strongly on extrapolation in torsion space. Convergence of a numerical integral is not independent validation of the potential.

## Fresh download

Download the [source ZIP](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/archive/refs/tags/solvent-dft-v2.zip) and [data ZIP](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/releases/download/solvent-dft-v2/hf-mol-solvent-dft-v2.zip). Extract only the source. Place the data ZIP in `calculations/solvent_dft` and run there with Python 3.10 and a new output directory:

```bash
python -m pip install -r requirements-sampling.txt
python reproduce.py hf-mol-solvent-dft-v2.zip --out results --full --jobs 2
```

The program verifies [SHA256SUMS](SHA256SUMS) before extracting any kernels. Local disk space is required for the archive, intermediate arrays and outputs. A CPU suffices. No Gaussian, GPU, private checkout, prior outputs or network access are needed after downloading the packages and files. `results/verification.json` is written only after all requested checks succeed. Omitting `--full` skips sample regeneration and reports zero fresh predictions.

## What each calculation checks

1. [refit.py](refit.py) checks the manifest and all 825 final Gaussian logs against the input decks, atomic indices, energies, geometries and torsions. It solves the selected regularized kernel systems again, leaving the kernel families, hyperparameters and fitted branch selections fixed. It compares fitted predictions, exports coefficients in `models/` and tests archived validation forecasts against the corresponding DFT labels. Sequential forecasts are not independent holdouts. There are two BTC, zero NTB, one BTB and three BBC independent checks. This step does not replay model selection or submit electronic-structure jobs.
2. [Target search](target_search.md) separately calculates direct DFT energy differences and searches the selected fitted surfaces from 88 starting vectors. The archived coefficients are used after the refit check. See `targets/target_costs.csv`. Numerical agreement of multistart minima is not a proof of global optimality.
3. [target_band.py](target_band.py) recomputes eight per-seed intervals, effective sample sizes, convergence, 2° histograms and ±3° to ±7° sensitivity from the numerical arrays. See `integrals/` and the [per-seed reference](reference/analysis/final_population_summary.csv). For just this step, run `python target_band.py hf-mol-solvent-dft-v2.zip --out bands`.
4. Full mode regenerates [BTC and NTB](btc_ntb.md) and the BTB/BBC scrambled Sobol sequences and model predictions. For BTB and BBC, the primary proposal has 1,024 bins per torsion; a second calculation uses 2,048 bins. Both grids use 65,536 samples for each of two seeds. All eight 16,384-point prefixes are also checked. The 819,200 fresh evaluations include 262,144 on the secondary grid. `fresh_integrals.csv` uses only the newly generated primary arrays. Reference predictions are not inputs to the draws.

## Geometry and sampling diagnostics

For per-job frequencies, predictions on the six independent structures, the BBC
fitting example and effective sample sizes within each event, run
`python diagnostics.py hf-mol-solvent-dft-v2.zip --out diagnostics` from the main
source tree's calculations/solvent_dft directory. The two CSVs distinguish
requested torsions (holdouts) from optimized torsions (references and example).
The residual column uses degrees for NTB, log odds for BBC and squared-cosine
units for BTC/BTB. An invalid squared cosine has no predicted angle or membership.
The fraction beyond 30° RMS quantifies support using the stored nearest-distance
metric for confirmed hits only; it does not measure prediction error.

## Model definitions

Energies use an anchored periodic kernel averaged over cyclic arm permutations and global reflection. With scale ℓ, each grouped factor is exp[−2 Σ sin²(π Δ/360)/ℓ²]. The angle correction uses exp[−Σ sin²(π Δ/360)/ℓ²] on cyclically ordered features and their reflections. The rigid tilt follows rotations of the terminal O–C–O plane normal about the arm bonds. NTB uses (2φ, φ+ψ) modulo 360° for the selected learned corrections. For 79 BTC and 59 BBC rows the tilt regression uses the requested torsions rather than values extracted from rounded optimized coordinates. The refit verifies these against the input geometries before using the saved full-precision matrix.

| Linker | Energy | Correction to rigid tilt | Selected array |
| --- | --- | --- | --- |
| BTC | within arm | bounded endpoint blend | raw_primary |
| NTB | coupled | orientation residual in degrees | raw_orientation |
| BTB | separable | additive squared-cosine residual | raw_primary |
| BBC | separable | logit residual | raw_primary |

Use the numerical selections above, not historical model-development status flags. Two nearby BBC holdouts cross the upper band edge on optimization. Predictions outside [0,1] for a squared cosine are unresolved, never clipped into a class. For a joint hit every arm must qualify in the **same** conformation. A conformation with an invalid arm and a known miss cannot qualify. See [denominator and scope](supplement_scope.md).

The versioned runners above are the supported interfaces. Files under `source/`, `cache_generation_provenance/`, `reference/figures/`, `reference/data/`, `export_sampling_models.py` and the v1 sampling audit records document development or rendering and can depend on historical directories. They are not required to execute the calculations. [build_supplement.py](build_supplement.py) repackages v1 with the additional NTB proposal, corrected coordinate dictionary and revised joint-event tables; it is not part of a normal run.
