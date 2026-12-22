# Numerical scope

Run `python scripts/reproduce_all.py` from the repository root in the pinned
environment. It evaluates the distributed numerical tables, not laboratory
instruments. The [solvent calculation](../calculations/solvent_dft/README.md)
is a separate workflow. All laboratory labels are inputs. The code does
not infer missing traces, replace repeats or reassign phases.

| Output under outputs/ | Calculation |
| --- | --- |
| exchange | Fit the 21 site-equivalent ratios and the BBC low-loading subset. |
| figure3_atlas | Tune a radial-basis SVC within each training split. Export outer assignments, predictions, selected parameters, grouped ROC curves and sensitivity to grouping and cutoff. |
| active_learning | Retrospective recovery over 27 cumulative stages. The fixed-initial scores use 10 repeats; the agreement bands use 40 group bootstraps. The fixed anchor grid is a numerical comparison grid, not the binned display. |
| figure3 | Binned maps. Each populated tile averages over distinct observed acid/linker stock-fraction pairs. Empty tiles use a faded anchor estimate. Markers keep stock concentrations and residence times distinct within an ID; repeated coordinates may overlap. |
| trials, figure4 | [Reaction-level coordinates, positive acid distributions and DMF sensitivity](trial_analysis.md). Use these rather than the pooled linkage tables. |
| linkage | Legacy grouped calculations retained for comparison only. A pooled label must not be interpreted as a trial at the first member's concentrations. |
| layer_geometry.csv | Cartesian checks for 54 terminal groups. The layer is XY in the finite drawing models. Terminal six-carbon aromatic planes and O–C–O planes are fitted separately; distances are measured to the nearest Hf. |
| bbc_structure | The profile comparison uses 3.25–15.00° 2θ on the tabulated grid. It reports Pearson and cosine similarity and five assigned low-angle maxima. The 3–20° display also includes unassigned higher-angle search windows; the eight-window diagnostic is reported separately. |
| aimnet2 | Summaries of precomputed AIMNet2 envelopes, separate from the solvent-DFT models. The optional historical renderer in scripts/canonical/make_figure1.py is not a DFT calculation. |

## Map interpretation

- The common-domain reference has 50,000 points. At a score cutoff of 0.5
  the medians of the 20 model fractions are 0.92696, 0.68296 and 0.03293
  (NTB, BTB and BBC). These are not thermodynamic phase volumes.
- An AUC is computed from the averaged held-out scores. The retrospectively
  selected threshold optimizes balanced accuracy on those same labels.
  Use validation_sensitivity.csv for the fixed 0.5 rule. Threshold optima
  can shift when nearly tied scores are recomputed on another build.
  The pinned build gives BTB AUC 0.86359427, threshold 0.40752853 and
  balanced accuracy 0.79213483. The archived table in data/reference has
  0.86356340, 0.41113769 and 0.79207310, respectively. Both give the same
  map fraction at 0.5. Regression tests compare the regenerated metrics
  with tests/map_reference_pinned.csv at 1e-8 absolute tolerance rather
  than treating a change in cutoff as a rounding error.
- map_cutoffs.csv uses the same reference points for recorded groups and
  the connected components formed by linking identical group IDs and any
  stock vectors differing by at most 0.0001 in every component. This second
  grouping is a sensitivity analysis, not an asserted dosing precision.
  fold_assignments.csv identifies every held-out row and score. The two-input
  comparison uses log acid and linker stock fractions with exactly the same
  outer splits as the recorded five-component comparison. It is a matched
  reanalysis, not a reconstruction of a separate historical ROC graphic.
- Retrospective agreement with the completed-data classifier is 100% at the
  last step by construction. These calculations do not replay the original
  hardware decisions, candidate rankings or a randomized comparison.

## Starting data and boundaries

The raw experimental deposit is separate. The analysis starts with the
supplied stock tables, diffraction outcomes, uptake ratios, structural model
and processed diffraction trace. The [finite-sheet calculation](bbc_debye.md)
starts from the CIF. Its regression check compares the new pattern to a
separate archived simulation; bbc_structure retains the archived profile for
the historical comparison. The analysis does not re-integrate NMR spectra
or independently assign PXRD patterns. Agreement does not uniquely establish
the layer structure.
Archived AIMNet2 trajectories are not recomputed. These scripts generate
numerical analyses and diagnostic plots, not a pixel-for-pixel typeset layout.
The fitted torsion integrals are conditional on the selected energy and angle
models. No Gaussian job is launched by the reproduction commands.
