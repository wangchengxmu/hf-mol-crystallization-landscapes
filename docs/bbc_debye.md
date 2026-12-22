# Hf–BBC: finite-monolayer Debye scattering

This is a reconstruction, not the recovered historical program. The original
simulated trace is preserved as a comparison, not a source of intensities.
The geometry is a powder-diffraction-constrained hypothesis. Agreement with
the scan used to construct it is not an independent structure determination.

## Running the calculation

The normal command uses only Python, NumPy and SciPy. Use environment.yml
for the reference versions. From the repository root:

```text
python scripts/bbc_debye.py --out outputs/bbc_cif_only
python scripts/bbc_debye.py --compare --out outputs/bbc_debye
```

The first command also works with only the script and the [CIF](../data/structures/hf_bbc_structural_model.cif):
supply `--cif path/to/model.cif --out results`. The CIF reader is intentionally
specific to the deposited full-occupancy P1 model. The command produces
`from_cif.csv` (2θ in degrees and normalized intensity) and `check.json`.
The second command additionally reads the [archived profiles](../data/processed/hf_bbc_pxrd_comparison.csv)
after simulation and writes `profile_comparison.csv` with the signed residual.
It is included in `scripts/reproduce_all.py`. The separate
`scripts/make_bbc_structure.py` still plots the archived comparison.

## Geometry and scattering

- Keep the fractional boundary images as written (including 1.00000000);
  convert to Cartesian coordinates using a = b = 27.657848 Å, γ = 120°,
  c = 30 Å. Retain Hf₆C₉₆O₃₂, omitting H. Translate by ia + jb over integer
  indices |i|, |j|, |i+j| ≤ 24, without replication along c. This oblique
  cut has 1,801 cells and 241,334 heavy sites, spanning
  203.058 × 117.367 × 0.756 nm along the Cartesian axes. The sign in |i+j|
  matters with a 120° basis. The cut was inferred from the documented sheet
  dimensions; it does not imply a regular hexagonal particle or a measured
  crystallite shape. Boundary images are not interchangeable for a finite cut.
- Set Q = 4π sin(θ)/λ, λ = 1.5406 Å. Use [neutral Waasmaier–Kirfel
  coefficients](https://xraypy.github.io/XrayDB/python.html) at Q/(4π).
  I(Q) = Σᵢ fᵢ² + 2 exp[−BQ²/(8π²)] Σᵢ<ⱼ fᵢ fⱼ sin(Qrᵢⱼ)/(Qrᵢⱼ),
  B = 1.5 Å². The self term is undamped, following DebyeCalculator.
- The autocorrelation of the cell mask counts each translation difference.
  Accumulate translated motif-pair distances in 0.04 Å bins represented by
  their midpoints. This counts all N(N−1) ordered nonself pairs, including
  those near edges, without a full 241,334 × 241,334 matrix. No minimum-image
  distances, reciprocal-lattice sticks or fitted peak shifts are used.
- Evaluate 3–20° in 0.005° steps. Convolve with a Gaussian of 0.08° FWHM
  (reflected ends, four standard deviations). Subtract the minimum and divide
  by the intensity range over the full grid. No fit to experimental intensities
  or pointwise adjustment to the archived trace is performed.

## Regression checks

At 3,401 angles the calculated and archived simulations have Pearson
r = 0.99999738, normalized RMSE = 0.00028434 and maximum absolute
difference = 0.00135616. This is a close numerical reconstruction, not
bitwise recovery. The exact historical boundary images, binning and
numerical implementation are unknown. The simulation check requires
r > 0.99999, maximum difference < 0.002 and identical maxima for the five
assignments. These are regression tolerances, not experimental error bars.

| Comparison with the processed scan | Pearson r | Cosine similarity |
| --- | ---: | ---: |
| Reconstructed from CIF | 0.789555 | 0.857564 |
| Archived simulation | 0.789389 | 0.857444 |

Both comparisons retain the original floating-point mask (3.25 ≤ 2θ ≤ 15,
2,350 samples; the nominal 3.25° point lies just below the cutoff).
The five assigned simulated maxima are 3.720°, 6.425°, 7.405°, 9.800° and
12.830° for (100), (110), (200), (210) and (220). The corresponding
experimental maxima are 3.72°, 6.42°, 7.40°, 9.80° and 12.84°. The position
RMSE is 0.005477°. These are maxima in fixed ±0.15° windows near the
specified reflections, not a global peak search.

## Optional independent direct sum

Use a separate Python 3.10 environment for
[DebyeCalculator 1.0.14](https://pypi.org/project/debyecalculator/1.0.14/);
it is not required in the main environment. With PyTorch installed, run:

```text
python -m pip install debyecalculator==1.0.14
python scripts/bbc_debye.py --compare --backend --out outputs/bbc_direct
```

The backend calculates the unbinned sum for seven cells (938 sites) in
double precision on CPU. The script assigns the nonuniform Q grid before
form-factor evaluation. The other path uses the same geometry with 0.01 Å
distance bins. Both use the same broadening and normalization. The extra
file `small_sheet.csv` contains both curves and their difference. The check
requires r > 0.9999999 and maximum absolute difference < 0.0001. Reference
run (PyTorch 2.7.1, DebyeCalculator 1.0.14 wheel, NumPy 2.2.6, SciPy 1.15.3):
r = 0.9999999831, maximum difference = 0.00009051. This checks the numerical
approximation on the small sheet, not the physical correctness of the CIF.
