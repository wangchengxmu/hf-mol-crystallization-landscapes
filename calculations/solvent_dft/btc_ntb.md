# Recreate the BTC and NTB integrations

Use the [numerical environment](requirements-sampling.txt) and the unextracted
v2 supplement. From this directory, choose a new output directory and run:

```bash
python -m unittest test_btc_ntb
python regenerate_btc_ntb.py --archive hf-mol-solvent-dft-v2.zip --output fresh-btc-ntb --jobs 2
```

For a quick installation check, append `--prefix 128` and choose a different
output directory. This checks only 128 samples per linker and seed, **not**
the final populations. Use the full command above for the numerical results.

The full calculation draws 16,384 configurations of BTC and 131,072 of NTB
for each of two scrambled Sobol seeds (20261123 and 20261124). All 294,912
configurations are evaluated from the fitted models, without Gaussian or a
GPU. The script does not import code from the supplement. It opens the
stored predictions for each seed only after writing the regenerated arrays.

- **BTC:** The three signed torsions are uniform on [−180°, 180°). The
  selected energy includes within-arm correlations. The terminal tilt uses
  an endpoint-blended residual on the squared cosine of the plane angle.
  The calculation is conditional on the cis/cis/cis carboxylic-acid branch.
- **NTB:** The sampling density uses 1,024 bins per raw torsion. For each
  torsion type, the script recomputes the relative energies at the bin
  centers using the separable energy model and checks the normalized
  Boltzmann masses. It uses the saved double-precision masses when inverting
  the cumulative distribution, avoiding amplification of roundoff. The
  **coupled** energy and angle models are evaluated at the transformed
  torsions (2φ, φ + ψ), modulo 360°, for each arm. No density change is
  applied to the drawn raw torsions. The selected tilt uses the residual
  in degrees (`raw_orientation`); the separate squared-cosine residual
  (`raw_primary`) is retained for comparison only.

The target band is 46.4°–56.4° between the central plane and the terminal
O–C–O plane. At 378.15 K each sample receives weight exp[−E/(RT)] divided
by the proposal density (constant for BTC). Both the named-arm fraction
and the fraction for simultaneous agreement of all three arms use the sum
of weights over all samples as denominator. No arm independence is assumed.

The output contains four NPZ files and `btc_ntb_audit.json`. The report
checks torsions, proposal densities where applicable, predictions, distances
to training structures, and both fractions against the supplement. Fractions
are reported on a 0–1 scale. The numerical tolerances in the report are
reproducibility checks, not estimates of model uncertainty.
