# BTB and BBC importance sampling

The scripts in this directory document the generation and bookkeeping of the stored BTB and BBC integration arrays. The original numerical kernels extend a factorized importance proposal on a scrambled Sobol sequence. Their record identifiers connect the arrays to their generating models; `SHA256SUMS` identifies these three source files.

For a portable numerical reproduction, follow the [solvent-DFT instructions](../README.md). Fresh draws should be generated from the two seeds, then compared to the saved torsions, proposal densities, energies, angle predictions, and weighted populations. Reading only the saved arrays tests the last step, not the sampling procedure.
