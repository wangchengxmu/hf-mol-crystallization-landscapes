# Reaction-level linkage and DMF calculations

From the repository root, use the environment in `environment.yml`:

```bash
python scripts/trial_analysis.py
python -m unittest discover -s tests -p "test_trial*.py" -v
```

No downloads or previous outputs are needed. The first command creates the
tables and diagnostic plots in `outputs/trials/`. Use `--output PATH` for
another destination, `--no-plots` to omit graphics, or `--skip-dmf` to skip
the separate conversion sweep and its validation models. A partial run does
not remove old outputs; choose an empty output directory for a clean test.

## What is counted

The four `data/processed/*_formulations.csv` tables supply one record per
sample ID. The calculations retain the reported concentrations, residence
time and outcome together, including repeated stock-volume fractions and
discordant outcomes. No majority vote, relabeling or substitution of a
different trial's concentrations is applied. For example, BBC-016 (negative,
18 min, 1.67054 mM linker) and BBC-040 (mixed positive, 21 min, 2.50581 mM)
have the same stock-volume group but different χL (2.78365 and 2.60756).

A positive label indicates the target diffraction signature, including BBC
mixtures, not phase purity. A row is a recorded recipe, not independent
confirmation of an experimental assignment. The 201 BTC rows are flagged
`exploratory_BTC_record`: the supplied concentrations can be evaluated as
a simplified calculation but the chemistry excludes auxiliary reagents
and does not resolve ambiguous premix annotations. BTC is not used in the
three-linker medians, acid windows, plots or DMF sweep.

## Full node demand and exchange coordinates

The program refits the [site-equivalent uptake equation](data_dictionary.md#linker-exchange-table)
from the rows marked `primary_fit`, including the four low-loading BBC
points. The resulting K is already per site. With concentrations in mol/L
and the 1 M standard state:

```text
F = added HCOOH + fixed formate background − 2 × node fraction × total Hf
Hf6 supply = total Hf / 6
χloop = log10([HCOOH]/1 M) − log10(K)
χL    = χloop − log10([LCOOH sites]/1 M)
χSBU  = χloop − log10([Hf6 supply]/1 M)
```

Twelve bound formates per Hf₆ give a demand of twice the Hf concentration.
For F > 0 the ideal charge balance solves for H⁺ with the formic acid pool F,
three independent acid sites per linker, TEA, and water. The reference pKa
values are 3.75, 4.20 and 10.75; Kw = 10⁻¹⁴. These aqueous reference
parameters are approximate in hot DMF mixtures. The model omits Hf
hydrolysis, counterions, nonideal activities and bound-state terms; the
coordinates are not measured exchange rates or full step free energies.
The Hf₆ supply represents the precursor stoichiometry even when the
assumed fraction of sites occupied by formate varies.

- `activity_scenarios.csv`: 631 rows per scenario. No, half and full capped-node
  demand, then full demand plus a fixed 5, 10 or 25 mM formate-equivalent
  background. These additive tests do not add base.
- `activity_coordinates.csv`: full demand, no background. If F ≤ 0,
  `formate_supply_limited` is true; the deficit is recorded, and free
  species and χ values are blank, not finite approximations to log(0).
- `activity_medians.csv`: count and medians for each outcome among rows with
  a defined χ. The positive/other counts are 116/31 NTB, 71/77 BTB, 27/107 BBC.
- `positive_formic_acid_windows.csv`: min, 5th and 95th percentiles (linear
  interpolation) and max for all positive records, including NTB-029.
  The central 90% ranges in M are NTB 0.80164–9.71667 (117), BTB
  1.99950–9.71667 (71) and BBC 2.17400–4.84353 (27). These are sampled
  distributions, not fitted synthesis boundaries.
- `trial_linkage.pdf` and `.png`: upper plots show only defined coordinates;
  the lower plot shows each reported positive, with bars taken from the
  window table. Markers can overlap. Small vertical offsets in the lower
  plot separate trials; they do not encode a measured variable.

## Separate DMF sensitivity calculation

An assumed uniform 0–2 mol% of the initial DMF generates one retained
formate equivalent and one dimethylamine equivalent per molecule:

```text
DMF₀ (M) = (944 g/L ÷ 73.095 g/mol) × (Hf + linker + TEA stock fractions)
background = conversion fraction × DMF₀
effective formate = added HCOOH + background
effective base = TEA + background
```

This is a sensitivity calculation, not a measured extent of hydrolysis.
For the free-anion classifier the **total** effective formate and combined
base enter the charge balance before binding; no capped-node sink is
subtracted. It uses pKa 3.739, 4.201 and 10.75, with the same pKa for
both protonated bases. Full node demand divided by total effective
formate is a separate stoichiometric check. For NTB-029 the assumed
conversion required to fill the 9.221 mM deficit is 0.1621 mol%.

The classification checks here use weighted logistic regression, not the
five-component synthesis-map classifier. The grouping key is the five
stock fractions rounded to nine decimals. Each row receives weight
1/(number of rows with that key within the linker). NTB validation uses
shuffled stratified grouped fivefold splits (seeds 0–29), training-only
weighted standardization, L2 regularization (C=1), and the weighted
ROC-AUC of the combined held-out decision scores for each repeat. Repeated
split percentiles describe variation across splits, not confidence limits.
Rounding at nine decimals does not guarantee that nearby but distinct
recipes are held out together.

- `dmf_scenarios.csv`: trial concentrations, effective pools, competition
  for formate, and conversion assumptions for all 430 comparison rows.
- `dmf_formate_background_sensitivity.csv`: summaries at each conversion.
  Median and maximum mass-balance summaries count one row per rounded
  stock vector. The descriptive score is −log10(effective formate / 2[Hf]).
  The two NTB held-out models use log10([LCOO⁻ sites]/[HCOO⁻]) alone or
  together with log10([LCOO⁻ sites]/1 M).
- `dmf_ntb_proxy_grouped_cv_summary.csv`: baseline features are log10(linker
  in mM) and log10(added acid / 2[Hf]); augmentations are log10(DMF₀ in M),
  water fraction, both, or log10(DMF₀ × added acid × water fraction)
  using molar numerical values. The five-input alternative uses log10
  added concentrations of water, Hf, linker, HCOOH and TEA.
- `dmf_ntb_folds.csv` and `dmf_ntb_cv_repeats.csv`: held-out folds and 720
  repeat scores (30 repeats for six proxy models and two free-anion
  models at nine conversions). The proxy models do not assume a hydrolysis
  percentage; their conversion field is blank.
- `dmf_conversion.pdf` and `.png`: the source, ranking, demand and
  feature-comparison diagnostics. The baseline median NTB ROC-AUC is
  0.7315. Small differences in close score rankings can change the last
  decimal; the regression test allows 0.0002 on this statistic.
