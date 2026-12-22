## Reproducing the results

Use the [matching release of the calculation code](https://github.com/wangchengxmu/hf-mol-crystallization-landscapes/tree/solvent-dft-v2/calculations/solvent_dft) and its SHA256SUMS. Keep the ZIP intact. Install requirements-sampling.txt in Python 3.10, then run from calculations/solvent_dft:

    python reproduce.py /path/to/hf-mol-solvent-dft-v2.zip --out new_results --full

The source release provides the executables; this data ZIP contains the inputs and numerical references. The fitted torsion order is axes_1based, not the rotatable-bond enumeration in graphs. Within each linker the energy_models.json selected_model and the designated angle residual are used. NTB uses angle_orientation_model.json. BTC and BBC use bounded residuals; BTB uses an additive correction to the squared cosine. Historical model-development flags do not select the calculation.

For each seed the CSV columns are fractions, not percentages. A lower bound counts only confirmed hits. The upper bound adds only unresolved events that have no confirmed miss on a required arm. all_three_invalid_mass is that possible extra weight, whereas any_invalid_mass includes every row with an invalid prediction. Both use the same normalization over all sampled configurations, never the product of separate arm probabilities. The mass and sensitivity tables and the 2° histograms are recomputed from the supplied arrays. Bounds reflect missing angle membership, not statistical confidence or model error.

This version corrects the torsion dictionary, includes the NTB sampling proposal and distinguishes unresolved joint events from any invalid prediction. Gaussian records, fitted models, target searches and sampled numerical arrays are unchanged from v1. No additional electronic-structure calculations are required.
