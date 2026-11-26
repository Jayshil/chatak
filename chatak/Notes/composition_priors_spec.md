# Spec: composition priors for free-chemistry retrievals

This document specifies four prior schemes for the bulk atmospheric composition, to be added to an existing Python retrieval framework that uses petitRADTRANS (pRT) forward models and a nested sampler with a unit-hypercube prior transform. The decisions below were worked out in advance; implement them as written, and ask before changing any of them.

**Before writing code:** inspect the repository to find (a) how parameters and priors are currently defined, (b) the prior-transform / log-likelihood interface used by the sampler, (c) the pRT version and how abundances and the mean molar mass are passed to it. Propose a plan that fits the existing structure, then implement.

---

## 1. Notation and conventions

- $X_i$ = **volume mixing ratio** (mole fraction) of species $i$. All priors below are defined on VMRs, never on mass fractions. This matters: Dirichlet, Beta and uniform priors give very different implied priors on the mean molecular weight if defined on mass fractions instead.
- $m_i$ = molar mass of species $i$ (take from pRT / a single shared table, not hard-coded in several places).
- Mean molar mass: $\mu = \sum_i X_i m_i$.
- Mass fractions, needed by pRT for opacities: $w_i = X_i m_i / \mu$. Convert **after** sampling; this is a deterministic transform and does not change the prior.
- Abundances are vertically constant (one value per species for all layers), unless the framework already supports something else.

### Background component

One bulk component is designated the **background** ("bg"). It is a configurable gas or fixed mixture of gases, not necessarily H$_2$ + He. Examples:

- H$_2$ + He with a fixed He/H$_2$ number ratio (solar He/H$_2 \approx 0.17$), the usual choice for H$_2$-rich atmospheres;
- a single gas such as N$_2$, CO$_2$ or H$_2$O (e.g. for secondary atmospheres);
- any other fixed-ratio mixture, e.g. N$_2$ + O$_2$.

The background is specified as a list of species $b$ with fixed relative number fractions $q_b$ (normalised so that $\sum_b q_b = 1$; a single gas has $q = 1$). Then

$$
m_{\mathrm{bg}} = \sum_{b} q_b\, m_b, \qquad X_b = q_b\, X_{\mathrm{bg}} .
$$

For H$_2$ + He with He/H$_2$ number ratio $r$, this gives $q_{\mathrm{H_2}} = 1/(1+r)$ and $q_{\mathrm{He}} = r/(1+r)$.

Rules:

- The implementation is identical whatever the background is; nothing in the four schemes may assume that bg is H$_2$/He or that it is the lightest component. All masses come from $m_{\mathrm{bg}}$ computed as above.
- A species may not appear both in the background and as a separate free bulk component; validate this in the config.
- The abundance floor (below) applies to $X_{\mathrm{bg}}$, the sampled component, not separately to each background species.

### Species sets

- **Bulk components**: the components on the simplex, i.e. the free bulk species plus bg. Example: CO, H$_2$O, CO$_2$, N$_2$, bg. The list must be configurable.
- **Non-background components**: the bulk components other than bg, used by the fraction schemes (C and D). When bg is H$_2$ + He these are the "metals"; with another background they are simply the non-background gases, and the same code applies.
- Optional extension (implement only if simple in this framework): **trace species** (e.g. CH$_4$, NH$_3$, SO$_2$) with independent log-uniform priors $X_j = 10^{\theta_j}$, kept outside the simplex; the bulk components then share $1 - \sum_j X_j$. If the trace sum exceeds 1, treat the point as invalid (see §3).

### Floor

A minimum abundance $X_{\min}$ (configurable, default $10^{-10}$) defined **in VMR space**. Before passing abundances to pRT, clip at $X_{\min}$ wherever a log is taken; never pass exact zeros.

---

## 2. The four prior schemes

Let $n$ be the number of bulk components. Each scheme maps a vector $\mathbf{u}$ from the unit hypercube to the VMRs $X_1, \dots, X_n$ with $\sum_i X_i = 1$.

### Scheme A: CLR (centred log-ratio)

Free parameters: $\xi_1, \dots, \xi_{n-1}$ ($n - 1$ dimensions).

1. Bounds (use the exact form, not only the symmetric approximation):
$$
\xi_{\max} = \frac{n-1}{n}\Big[\ln\!\big(1-(n-1)X_{\min}\big) - \ln X_{\min}\Big], \qquad
\xi_{\min} = \frac{n-1}{n}\ln\frac{(n-1)\,X_{\min}}{1 - X_{\min}} .
$$
2. $\xi_k = \xi_{\min} + u_k(\xi_{\max} - \xi_{\min})$ for $k = 1, \dots, n-1$.
3. $\xi_n = -\sum_{k=1}^{n-1}\xi_k$.
4. $X_i = \exp(\xi_i) / \sum_j \exp(\xi_j)$. Compute in log space with `scipy.special.logsumexp` to avoid overflow: $\ln X_i = \xi_i - \mathrm{logsumexp}(\boldsymbol{\xi})$.
5. **Validity:** the point is invalid if any $X_i < X_{\min}$ (this also covers $\xi_n$ falling outside the bounds). See §3 for how to handle invalid points.

Do **not** try to obtain CLR as a Dirichlet with $\alpha = 0$; `beta.ppf(u, 0, 0)` returns NaN and the limit is not the CLR prior.

### Scheme B: Dirichlet (stick-breaking)

Free parameters: $u_1, \dots, u_{n-1}$ ($n - 1$ dimensions). Concentration $\alpha > 0$ (configurable; recommended 0.1 to 0.3; $\alpha = 1$ is uniform on the simplex but gives essentially zero prior weight to abundances below $\sim 10^{-3}$).

1. $v_k = F^{-1}_{\mathrm{Beta}}\big(u_k;\ \alpha,\ (n - k)\,\alpha\big)$ for $k = 1, \dots, n-1$ (1-based $k$).
2. $X_1 = v_1$, $\;X_k = v_k \prod_{j<k}(1 - v_j)$ for $k = 2, \dots, n-1$, $\;X_n = \prod_{j=1}^{n-1}(1 - v_j)$.

Reference implementation (verified against `numpy.random.Generator.dirichlet`):

```python
import numpy as np
from scipy.stats import beta

def dirichlet_from_cube(u, alpha):
    """Map n-1 unit-cube values to an n-component symmetric Dirichlet(alpha) sample."""
    n = len(u) + 1
    v = beta.ppf(u, alpha, alpha * (n - 1 - np.arange(n - 1)))
    rem = np.concatenate([[1.0], np.cumprod(1 - v)])
    return np.append(v, 1.0) * rem
```

No rejection is needed. For small $\alpha$ some components can underflow to exactly 0; clip at $X_{\min}$ before the forward model (the clipped vector need not be renormalised; the error is $\lesssim X_{\min}$).

### Scheme C: non-background fraction + CLR on the other components

Free parameters: $f$ plus $n_{\mathrm{nb}} - 1$ CLR parameters ($n_{\mathrm{nb}}$ dimensions in total, where $n_{\mathrm{nb}} = n - 1$ is the number of non-background components). With an H$_2$ + He background, $f$ is the metal fraction by volume.

1. Non-background fraction **by volume**: $f = F^{-1}_{\mathrm{Beta}}(u_0;\ \beta_f, \beta_f)$, with $\beta_f$ configurable (default 0.5; $\beta_f = 1$ gives $f \sim \mathcal{U}(0,1)$).
2. Composition of the non-background components $Y_1, \dots, Y_{n_{\mathrm{nb}}}$ (summing to 1) from Scheme A applied to those components only, using the remaining $u$'s and $n = n_{\mathrm{nb}}$ in the bounds.
3. $X_{\mathrm{bg}} = 1 - f$, $\;X_i = f\, Y_i$ for each non-background component $i$.
4. Validity: as in Scheme A, applied to the $Y_i$ (floor on $Y_i$). Additionally clip $X$ at $X_{\min}$ before the forward model.

Optional alternative prior on $f$ (configurable): uniform in $\ln[f/(1-f)]$ between $\pm\ln(1/X_{\min})$. It covers the steam-world and primordial end-members much better but puts little weight on intermediate $\mu$.

Do **not** define $f$ by mass (e.g. as the metal mass fraction $Z$ for an H$_2$ + He background). A uniform or Beta prior on $Z$ puts more than half of the prior mass at $\mu < 5$.

### Scheme D: non-background fraction + Dirichlet on the other components

Same as Scheme C, but the non-background composition $Y$ comes from Scheme B (`dirichlet_from_cube(u[1:], alpha)`) with $n = n_{\mathrm{nb}}$. No rejection. This is the intended **baseline** configuration: $\beta_f = 0.5$, $\alpha = 0.3$.

```python
def composition_from_cube(u, alpha=0.3, beta_f=0.5):
    f = beta.ppf(u[0], beta_f, beta_f)       # non-background fraction by volume
    Y = dirichlet_from_cube(u[1:], alpha)    # composition of the non-background components
    return f * Y, 1.0 - f                    # X_nonbg, X_bg (expand bg into its species afterwards)
```

---

## 3. Invalid points (Schemes A and C)

A prior transform cannot reject a point. Handle CLR invalid points by having the transform return the abundances plus a validity flag, and make the log-likelihood return a very large negative value (e.g. `-1e100`, or `-np.inf` if the sampler accepts it) for invalid points **without** calling pRT.

Note for evidence comparisons: this truncates the prior, so $\ln Z$ carries a factor equal to the acceptance fraction of the CLR box. It cancels only between models with the same bulk-component set. Log the acceptance fraction for each configuration (with the exact bounds of §2: about 0.32 for 4 components and 0.17 for 5 components at $X_{\min} = 10^{-10}$, and 0.09 for 6 components at $X_{\min} = 10^{-12}$).

---

## 4. Interface requirements

- One function per scheme, each with signature roughly `(u_slice, config) -> (X_dict, valid)`, where `X_dict` maps species name to VMR and already expands bg into its constituent species.
- A config option selects the scheme and its hyperparameters: `scheme in {"clr", "dirichlet", "fraction_clr", "fraction_dirichlet"}`, `X_min`, `alpha`, `beta_f`, `f_prior in {"beta", "logit_uniform"}`, the background definition (species and fixed number fractions, e.g. `{"H2": 0.855, "He": 0.145}` or `{"N2": 1.0}`), list of free bulk species.
- Parameter names reported in output files should make clear which sampled quantity they are ($\xi_k$, $u_k$, $f$), and the post-processing should save **derived** quantities for every posterior sample: all $X_i$ (including each background species separately), $\log_{10} X_i$, $\mu$, mass fractions $w_i$, the non-background fraction $f$, and the metal mass fraction $Z$ = total mass fraction of everything except H$_2$ and He (defined this way regardless of which background is used).
- Conversion to pRT input: compute $\mu$ and $w_i = X_i m_i / \mu$ for every species; pass mass fractions and $\mu$ as constant-with-altitude arrays in whatever form the installed pRT version expects (check the version; pRT 3 has helper functions in `petitRADTRANS.chemistry.utils` that may be reused). Species names must map to the opacity names used in the framework.

---

## 5. Tests (write these as automated tests, plus one prior-only diagnostic script)

Unit tests:

1. All schemes: every output sums to 1 (to $10^{-12}$), all components $\ge 0$, no NaNs, for random $\mathbf{u}$ and for edge values $u = 10^{-12}$ and $1 - 10^{-12}$.
2. Scheme A, $n = 2$: $\xi_{\min} = -\xi_{\max}$ and $\xi_{\max} = \tfrac12\ln[(1-X_{\min})/X_{\min}]$.
3. Scheme B: for $n = 6$ and $\alpha \in \{1, 0.3, 0.1\}$, the marginals agree with $\mathrm{Beta}(\alpha, (n-1)\alpha)$ (KS test), and with `numpy` Dirichlet samples. Expected $P(X_i < 10^{-3})$ for $n = 6$: about 0.005 ($\alpha = 1$), 0.147 ($\alpha = 0.3$), 0.44 ($\alpha = 0.1$).
4. Scheme A acceptance fraction with the exact bounds: about 0.088 for $n = 6$, $X_{\min} = 10^{-12}$, and about 0.32 for $n = 4$, $X_{\min} = 10^{-10}$.
5. Background handling: with bg = N$_2$ alone or CO$_2$ alone, outputs sum to 1, the background species gets $X = X_{\mathrm{bg}}$, and $m_{\mathrm{bg}}$ equals that species' mass; a config listing the same species in the background and as a free component raises an error.
6. Unit conversion: for $X$ = {CO 0.24, H$_2$O 0.18, CO$_2$ 0.06, N$_2$ 0.07, bg 0.45} with He/H$_2$ = 1/3.4, $\mu \approx 15.7$ and $Z \approx 0.93$.

Prior-only diagnostic script (draw ~$10^5$ prior samples per scheme, no likelihood) that plots histograms of $\log_{10} X_i$ for each species and of $\mu$, and prints the prior probability of $\mu$ in the bins $[<5, 5\text{–}10, 10\text{–}20, 20\text{–}30, >30]$. Reference values for bulk = {CO, H$_2$O, CO$_2$, N$_2$, bg} with bg = H$_2$ + He at He/H$_2$ = 1/3.4:

| Scheme | $\mu<5$ | 5–10 | 10–20 | 20–30 | $>30$ |
|---|---|---|---|---|---|
| A: CLR, $X_{\min}=10^{-10}$ | 0.13 | 0.04 | 0.20 | 0.41 | 0.22 |
| B: Dirichlet, $\alpha = 1$ | 0.00 | 0.01 | 0.22 | 0.64 | 0.14 |
| C: $f \sim \mathcal{U}(0,1)$, CLR metals, $X_{\min}=10^{-10}$ | 0.10 | 0.20 | 0.39 | 0.22 | 0.08 |
| C: $f \sim \mathrm{Beta}(\tfrac12,\tfrac12)$, CLR metals, $X_{\min}=10^{-10}$ | 0.21 | 0.17 | 0.29 | 0.24 | 0.10 |
| D: $f \sim \mathcal{U}(0,1)$, $\alpha = 0.3$ | 0.10 | 0.20 | 0.39 | 0.26 | 0.06 |
| D: $f \sim \mathrm{Beta}(\tfrac12,\tfrac12)$, $\alpha = 0.3$ | 0.20 | 0.16 | 0.27 | 0.27 | 0.10 |

Values should match to within ~0.01 to 0.02 (Monte Carlo noise). The CLR $\mu$ histogram should show spikes at the masses of the individual components (the spike at 28 is roughly doubled because CO and N$_2$ share that mass); the Dirichlet $\alpha = 1$ histogram should be a single broad peak near 24.

---

## 6. Out of scope

- Changing the sampler, the forward model physics, or other parameter priors.
- Chemical-equilibrium parameterisations.
