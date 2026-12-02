# Denoising diagnostic: what we did, and the Gaussian-reference exercise

Script: [scripts/denoise_bands.py](../scripts/denoise_bands.py). Results: `evalstore/denoise_bands/plots/`
(single-level variables), `evalstore/denoise_bands_levels/plots/` (Z, U, T, Q at all 13 levels).
Line numbers below are from 2026-11-30 and shift as the file changes; the function names do not.

---

## Part A: What we did and why

### A1. The question

The generative model's samples have too little large-scale amplitude: at 3–5 days, Z500 members
carry only 13–22 % of the target's power at k 1–9. The suspicion was that this comes from the
flow-matching noise levels, so we asked:

> At which noise level σ does the network "decide" each spatial scale, and how often does it see
> that noise level in training and sampling?

### A2. The flow-matching setup (`lightning_modules/diffusion.py`)

The network learns the residual $x$, normalised exactly as in training. It sees a noisy version
and outputs a clean estimate:

$$
x_\sigma=(1-\sigma)\,x+\sigma\,\varepsilon,\qquad
\hat x=f_\theta(x_\sigma,\ \sigma T,\ \text{cond})\;\approx\;\mathbb E\big[x\mid x_\sigma,\text{cond}\big]
$$

- **Training** draws $\operatorname{logit}\sigma\sim\mathcal N(0,1)$, where $\operatorname{logit}\sigma=\ln\frac{\sigma}{1-\sigma}$.
- **Sampling** goes from σ = 1 to 0 in 25 Euler steps.

So the natural axis is logit σ, the log of the noise weight over the signal weight. On that axis
the training density is a standard Gaussian (the grey area in the plots).

| logit σ | σ | Noise weight / signal weight |
|---|---|---|
| −2 | 0.12 | 0.14 |
| 0 | 0.5 | 1 |
| 2 | 0.88 | 7 |
| 3 | 0.95 | 20 |
| 4 | 0.982 | 55 |
| 5.3 | 0.995 | 200 |
| +∞ | 1 | ∞ |

### A3. The experiment: one network call per noise level

We did not run the sampler. For 24 dates of 2019 and 2 noise draws each, we noised the true
target at 16 values of σ and called the network once per value. This measures what the network
knows at each noise level, separately from what the 25-step sampler makes of it.

### A4. Splitting into scales

For each variable we computed the zonal FFT along every latitude row in 25–65° N/S, of the target,
the output and the error. We then summed the power over samples, latitudes and the wavenumbers of
a band:

$$
P_y(B)=\sum_{d,j}\ \sum_{\varphi\in\Phi}\ \sum_{k\in B} c_k\cos\varphi\ \big|Y_{d,j,\varphi}(k)\big|^2
$$

These sums are the columns `P_x`, `P_err`, `P_xhat` and `cross` in the CSVs. They are written by
`band_sums` ([denoise_bands.py:74](../scripts/denoise_bands.py#L74)).

### A5. R² per band

$$
R^2(B,\sigma)=1-\frac{P_{\hat x-x}(B)}{P_x(B)}
$$

| Value | Meaning |
|---|---|
| R² = 1 | Band fully recovered |
| R² = 0 | Same error as outputting zero (no information) |
| R² < 0 | Worse than zero: amplitude without the right pattern |

Splitting it into coherence ρ and amplitude ratio a gives $R^2=2\rho a-a^2$. An optimal denoiser
has $a=\rho$, which gives $R^2=\rho^2$.

### A6. σ\*: where a band is decided

σ\* is where R² is halfway between its value at pure noise and 1, interpolated in logit σ
(`sigma_star`, [:181](../scripts/denoise_bands.py#L181)). The share of training samples that are
noisier than that is $1-\Phi(\operatorname{logit}\sigma^*)$.

**Result:** large scales are decided at logit σ ≈ 3–4, which is σ ≈ 0.95–0.98.

- Training puts at most 0.1 % of its samples there for Z500 and MSLP.
- The 25-step sampler takes only 2 steps there.

### A7. The same for every pressure level

We extended the experiment from 8 single-level variables to Z, U, T and Q at all 13 levels:

- `compute --channels levels`;
- `plot-levels`, with 13 level panels plus a σ\*-vs-pressure profile.

Submitted with `CHANNELS=levels OUT=evalstore/denoise_bands_levels sbatch submit_denoise_bands.sh`.

### A8. The open question, and what the exercise answers

Why are large scales decided at so much higher noise than small scales? The textbook answer
considers a single Fourier coefficient on its own.

**One coefficient.**

- $X$ has signal variance $S$; it is measured in units of the noise variance, so the noise has variance 1.
- The network sees $Y=aX+\sigma E$, with $a=1-\sigma$.
- The best linear guess is $\hat X=gY$:

$$
g=\frac{\operatorname{Cov}(X,Y)}{\operatorname{Var}(Y)}=\frac{aS}{a^2S+\sigma^2},\qquad
\operatorname{Var}(X-\hat X)=\frac{S\,\sigma^2}{a^2S+\sigma^2}
$$

$$
R^2_W=1-\frac{\operatorname{Var}(X-\hat X)}{S}=\frac{r}{1+r},\qquad r=\frac{(1-\sigma)^2S}{\sigma^2}
$$

Written directly in logit σ (call it $z$), using $\frac{1-\sigma}{\sigma}=e^{-z}$:

$$
R^2_W(z)=\frac{1}{1+e^{2z}/S}=\operatorname{sigmoid}\big(\ln S-2z\big),
\qquad R^2_W=\tfrac12\ \Leftrightarrow\ z^*=\tfrac12\ln S
$$

**Why large scales survive more noise.** White noise puts the same variance into every
wavenumber. Atmospheric spectra are red, so $S$ is large at small k. A larger $S$ means the band
is decided at a higher σ.

**Measuring S for a band.** Compute signal and noise power with the same FFT, weights and sums.
Then $S_B=P_x(B)/P_\varepsilon(B)$.

- $P_x$ is already in the CSV.
- $P_\varepsilon$ needs no simulation. For unit white noise,
  $\mathbb E\lvert\text{FFT}(\varepsilon)(k)\rvert^2=N$ for every k, because
  $\mathbb E\big\lvert\sum_\lambda\varepsilon_\lambda e^{-2\pi ik\lambda/N}\big\rvert^2=\sum_\lambda 1=N$.
  Therefore:

$$
P_\varepsilon(B)=n_s\cdot N\cdot\sum_{\varphi\in\Phi}\cos\varphi\cdot\sum_{k\in B}c_k
$$

**What the comparison tells us:**

- **The curve is a floor.** It belongs to a simple estimator that uses only the band's own
  coefficients. An optimal network must sit at or above it, so measured R² below it means the
  network is provably suboptimal.
- **The gap above the floor** is information the network uses beyond those coefficients:
  coherence between latitude rows, other channels, other scales, and the conditioning.

### Symbols

| Symbol | Meaning |
|---|---|
| $x$, $\hat x$ | Normalised target residual; network output |
| $\varepsilon$, $E$ | Unit white noise (on the grid; one Fourier coefficient of it) |
| $\sigma$, $z=\operatorname{logit}\sigma$ | Noise level; its logit (0 ↔ σ = 0.5) |
| $T$ | 1000 training timesteps (the network gets $\sigma T$) |
| $d$, $j$ | Date (24), noise draw (2) |
| $n_s$ | Number of samples summed: $24\times2=48$ |
| $\varphi\in\Phi$ | Latitude rows with $25^\circ\le\lvert\varphi\rvert\le65^\circ$ (82 rows) |
| $N$ | Longitudes per row (360) |
| $k$, $B$ | Zonal wavenumber; band |
| $c_k$ | One-sided factor: 1 for $k=0$ and $k=180$, else 2 |
| $P_y(B)$ | Weighted power of field $y$ in band $B$ |
| $\rho$, $a$ | Coherence and amplitude ratio of $\hat x$ against $x$ |
| $\sigma^*$ | Noise level where the band is half decided |
| $\Phi(\cdot)$ | Standard normal CDF |
| $X$, $Y$, $g$ | One true coefficient, its noisy version, the linear gain |
| $S$, $S_B$ | Signal-to-noise variance ratio (one coefficient; band $B$) |
| $r$ | SNR at noise level σ |
| $R^2_W$ | R² of the optimal linear estimator (the reference) |

---

## Part B: The exercise

The goal is a dashed reference curve $R^2_W$ in every R² panel, plus columns $\tfrac12\ln S_B$ and
$\Delta$ in the σ\* tables.

### Step 1: `noise_power` ([:96](../scripts/denoise_bands.py#L96))

Return a dict `{band: P_eps}` using the formula for $P_\varepsilon(B)$ above.

The current draft has three issues:

- `np.abs()` has no argument. It should be `np.abs(lat)`.
- `lat_grid` is unused. Either use the `lat` you pass in, or build it inside; don't do both. The
  grid must be the same as in compute: `np.linspace(90, -90, 181)` ([:135](../scripts/denoise_bands.py#L135)).
- It returns nothing yet.

Sub-steps (`band_sums` already has the first two pieces):

1. Select the rows with `sel` and compute $\sum\cos\varphi$ over them.
2. Build `c` with length `n_lon // 2 + 1`: 2 everywhere, 1 at the first entry and, if `n_lon` is
   even, at the last.
3. For each band in `BANDS`, sum `c` over its k range, as in the last line of `band_sums`.
4. Multiply everything: `n_samples * n_lon * sum_cos * sum_c`.

Test it on its own before going further:

| Check | Expected |
|---|---|
| $\sum c_k$ per band | k0 1, k1–3 6, k4–9 12, k10–20 22, k21–60 80, k61+ 239 (total 360) |
| $\sum\cos\varphi$ | 56.76 |
| `P_eps["k1-3"]` with $n_s=48$ | 5.885 × 10⁶ |

### Step 2: $S_B$ and the reference in `load_bands` ([:200](../scripts/denoise_bands.py#L200))

1. Add a parameter `n_samples=48` to `load_bands`.
2. After the `R2` line ([:205](../scripts/denoise_bands.py#L205)), call `noise_power` and map it
   onto the band column: `df.band.map(pe)`.
3. Add the columns `S_B = P_x / P_eps`, `half_ln_S = 0.5 * np.log(S_B)`, and `R2_gauss` from
   $r/(1+r)$.
4. Sanity check: 1d-base, MSLP, k1–3 should give $S_B\approx10.65$, $\tfrac12\ln S_B\approx1.18$.

Pitfall: masked channels (`P_x = 0`) give `log(0)`. Leave the NaN or `-inf`; the plots skip those
anyway.

### Step 3: σ\* defined the same way for both curves

The measured σ\* uses the halfway point, but the reference has $R^2(1)=0$, so its half point is
R² = 0.5.

1. Give `sigma_star(d, level=None)` the option `half = level` when `level` is set
   ([:186](../scripts/denoise_bands.py#L186)).
2. In `star_table`, call it a second time with `level=0.5`.
3. Add `logit_sigma_half`, `half_ln_S` (the same for every σ, so take the first row) and
   `delta = logit_sigma_half - half_ln_S` to the `star.append` dict
   ([:216](../scripts/denoise_bands.py#L216)).

Since `plot` and `plot-levels` both use these two functions, Steps 2 and 3 apply to both
automatically.

### Step 4: the dashed curves

Draw the smooth version on the existing x-grid, $R^2_W(z)=\operatorname{sigmoid}(\ln S_B-2z)$.
Because $S_B$ is one number per panel and band, you need no σ points. Add one
`ax.plot(zgrid, ..., ls="--", color=bcol[bd])` per band:

- in `plot` ([:259](../scripts/denoise_bands.py#L259));
- in `plot_levels` ([:352](../scripts/denoise_bands.py#L352)).

### Step 5: run and check

Run `python scripts/denoise_bands.py plot evalstore/denoise_bands` (CPU, about 20 s). Then check:

- `half_ln_S` is identical for base and ft at the same lead. It depends only on the target, so
  this catches bugs.
- The 1d-base MSLP k1–3 check value above.

Start with Step 1 and get it reviewed before integrating it. Most mistakes happen in the $c_k$ and
$\cos\varphi$ details, and they are easy to catch in isolation.

---

## Further reading

- Sander Dieleman, [Diffusion is spectral autoregression](https://sander.ai/2024/09/02/spectral-autoregression.html) (blog, 2024): the shortest intuition.
- Wang & Vastola, [Diffusion models generate images like painters](https://arxiv.org/abs/2303.02490) (2023): the Gaussian theory behind σ\*.
- Falck et al., [A Fourier Space Perspective on Diffusion Models](https://arxiv.org/abs/2505.11278) (2025): per-frequency SNR.
- Esser et al. 2024 (SD3), Hoogeboom et al. 2023 (simple diffusion), Chen 2023: logit-normal sampling and schedule shifts.
- Karras et al. 2022 (EDM, loss per σ), Kingma & Gao 2023 (weighting as a function of log-SNR).
- Most papers use log-SNR $\lambda=-2\operatorname{logit}\sigma$ as the axis.
