# Reproducibility scope

## Exactly reproduced numerical results

The regression suite checks the following publication values:

- grouped held-out ROC-AUC and balanced accuracy for NTB, BTB, and BBC;
- fixed-cutoff common-domain positive fractions of 0.92696, 0.68296, and
  0.03293;
- cumulative active-learning map-reconstruction summaries;
- site-equivalent Dai exchange fits for NTB, BTB, BTC, and both reported BBC
  fit domains;
- AIMNet2 torsional-profile summaries and target-angle energies; and
- solution-speciation and linkage-coordinate domain summaries.

## What the workflow does not establish

- The campaign-specific classifier scores are not one universal probability
  of forming any MOL.
- The common-domain fractions are not thermodynamic phase volumes.
- Retrospective active-learning reconstruction is not a controlled comparison
  with random or space-filling sampling efficiency.
- The ideal-solution linkage coordinates are conditional descriptors, not
  measured reaction free energies.
- The BBC low-loading coefficient is an apparent conditional descriptor. Its
  nonmonotonic high-loading response is not described by the two-parameter
  exchange model.
- The finite-sheet Debye comparison is not a unique structural refinement.

The [solvent-DFT integration workflow](../calculations/solvent_dft/README.md)
distinguishes numerical reproducibility of the integrals from the physical
accuracy of the fitted torsional surfaces.
