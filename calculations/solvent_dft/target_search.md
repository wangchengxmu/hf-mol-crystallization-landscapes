# Plane-constrained electronic energies

Use the numerical environment in [requirements-sampling.txt](requirements-sampling.txt).
From this directory, using the downloaded ZIP (no extraction required):

```bash
python reference/analysis/search_final_target.py hf-mol-solvent-dft-v2.zip --out targets
python reference/analysis/search_final_target.py hf-mol-solvent-dft-v2.zip --evaluate-only
python -m unittest -v test_target_search
```

The first command creates a **new** directory containing one JSON record per
linker, a CSV table of energies and a summary JSON. Without `--out` it prints
the summary and checks without saving files. Use `--linker BTC` (repeatable)
to run a subset. A failed numerical comparison exits with an error.

## What is computed

1. For each linker the **direct** cost is the lowest final SCF energy of eight
   constrained optimizations minus the lowest of two optimized references in
   the Gaussian logs, multiplied by 627.5094740631 kcal mol⁻¹ per hartree.
2. For the **fitted** cost, the code reads the selected energy model, the
   physical reference geometry and the angle correction in `models/`. It
   reconstructs the rigid O–C–O plane tilt from nested rotations about the
   specified axes. Its squared normal projection is represented exactly by
   harmonics through order two on each torsion. The model adds a learned
   correction to that mapping. BTC uses the bounded endpoint blend, NTB the
   orientation residual in degrees, BTB the ordinary squared-cosine residual
   and BBC the logit residual. NTB uses the paired half-turn representation
   for the selected energy and residual, but the original torsions for the
   rigid reference.
3. The free fit is minimized by bounded L-BFGS-B from the first six starts;
   the reference is the lesser of the successful energies and the observed
   energy minimum. SLSQP then minimizes the same energy at
   cos²(arm-0 tilt) = cos²(51.4°), to an absolute tolerance of 10⁻⁶ in cos².
   No other angle is constrained. The 24/20/22/22 initial configurations
   (BTC/NTB/BTB/BBC) are the `starts` arrays from `results/target_search/`,
   not the stored solutions. Each is tried unchanged and with two opposite
   subdegree perturbations. The difference between the lowest feasible energy
   and the free reference is a multistart estimate, not a certified global
   minimum.

The optimizer uses central differences with a 0.0001° step to limit cancellation
when differentiating the kernel expansion. Local paths and the last digits of
the minima can differ from the stored searches. The fitted costs must agree
within 0.00005 kcal mol⁻¹ and the feasible-start counts must match. The
`--evaluate-only` command does **not** optimize: it evaluates all stored
solutions and the direct SCF differences. Both commands check stored energy
agreement within 10⁻⁸ kcal mol⁻¹ and squared-cosine agreement within 10⁻⁹.
Neither command launches Gaussian or treats the electronic cost as a free
energy.

| Linker | Fitted cost (kcal mol⁻¹) | Direct cost (kcal mol⁻¹) |
| --- | ---: | ---: |
| BTC | 3.3474 | 3.1863 |
| NTB | 0.1086 | 0.1006 |
| BTB | 0.1373 | 0.1431 |
| BBC | 0.2508 | 0.2837 |
