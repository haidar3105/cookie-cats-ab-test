# Python Cheatsheet — A/B Testing & Causal Inference
### Quick reference for the Cookie Cats project (and any binary-metric experiment)

> **How to use this.** Each block is a copy-paste-ready pattern with a one-line purpose and terse comments. It's the lookup companion to the full study module: the module explains *why*, this sheet reminds you *how*. All code is verified against the project's real numbers. Convention throughout: **control listed first, so a positive difference means control wins.**

---

## Imports (everything the project uses)

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chisquare, norm
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
from statsmodels.stats.power import NormalIndPower
```

---

## A · Load & inspect

```python
df = pd.read_csv(url)          # load (use a raw URL for reproducibility)

df.shape                       # (rows, cols) -> (90189, 5)
df.head()                      # first 5 rows
df.info()                      # dtypes + non-null counts
df.isnull().sum()              # missing values per column
df.duplicated().sum()          # count of duplicate rows
df['userid'].nunique() == len(df)   # True => one row per entity (the grain)
```

---

## B · Explore & aggregate

```python
df['version'].value_counts()                    # group sizes

df[['retention_1', 'retention_7']].mean()       # overall rates (bool mean = proportion)

# The core comparison: metric by variant
df.groupby('version')[['retention_1', 'retention_7']].mean()

# Successes + totals per group (feeds the stats tests)
counts = df.groupby('version')['retention_7'].agg(['sum', 'count'])
s30, n30 = counts.loc['gate_30', 'sum'], counts.loc['gate_30', 'count']
s40, n40 = counts.loc['gate_40', 'sum'], counts.loc['gate_40', 'count']

df['sum_gamerounds'].describe()                 # spot extreme values / outliers
```

> **Trick:** the mean of a boolean column *is* the proportion of `True` — no need to map to 0/1 first.

---

## C · Filter & compute the metric

```python
# Boolean mask (outlier handling: keep for proportions, drop only for plots)
engagement = df[df['sum_gamerounds'] < 10000]

# Absolute vs relative gap — always report both
rates   = df.groupby('version')['retention_7'].mean()
abs_gap = rates['gate_30'] - rates['gate_40']    # 0.0082  -> 0.82 percentage points
rel_gap = abs_gap / rates['gate_40']             # 0.0451  -> 4.51% relative
```

---

## D · Validity — Sample Ratio Mismatch (SRM)

```python
observed = df['version'].value_counts().sort_index().values   # [44700, 45489]
expected = [observed.sum() / 2] * 2                           # intended 50/50
chi2, p = chisquare(f_obs=observed, f_exp=expected)
# chi2 = 6.9024, p = 0.0086
```

**Read it:** compare `p` to **0.0005** (not 0.05 — SRM runs on every test, so it needs a strict bar). `p > 0.0005` → split is healthy → **pass**.

---

## E · Power — Minimum Detectable Effect (MDE)

```python
p, n = 0.1902, 44700          # baseline rate, smaller arm
z_a = norm.ppf(1 - 0.05/2)    # 1.96  (two-sided alpha)
z_b = norm.ppf(0.80)          # 0.84  (80% power)
se  = np.sqrt(2 * p * (1 - p) / n)
mde = (z_a + z_b) * se        # 0.0074  (3.87% relative)

# statsmodels cross-check (Cohen's h)
h = NormalIndPower().solve_power(nobs1=n, alpha=0.05, power=0.80,
                                 ratio=45489/44700, alternative='two-sided')
```

**Read it:** if the observed effect (0.82pp) > MDE (~0.74pp), the test was powered for it. Never compute "observed power" from the observed effect — it's circular.

---

## F · Frequentist estimate (z-test + CI)

```python
# Two-proportion z-test (control first => positive diff = control better)
z, p_val = proportions_ztest([s30, s40], [n30, n40])

# 95% CI for the difference in proportions
lo, hi = confint_proportions_2indep(s30, n30, s40, n40, method='wald')
# z = 3.1644, p = 0.0016, CI = [0.0031, 0.0133]
```

**Read it:** `p < 0.05` **and** a CI that excludes 0 are the same fact. The CI is the decision input — plausible true effect is +0.3pp to +1.3pp.

---

## G · Bayesian estimate (Beta-posterior)

```python
rng = np.random.default_rng(42)                      # reproducible

# Posterior = Beta(1 + successes, 1 + failures) under a flat Beta(1,1) prior
post30 = rng.beta(1 + s30, 1 + (n30 - s30), size=200_000)
post40 = rng.beta(1 + s40, 1 + (n40 - s40), size=200_000)

diff = post30 - post40
prob_30_better  = (diff > 0).mean()                  # 0.9992
cred_low, cred_high = np.percentile(diff, [2.5, 97.5])   # [0.0031, 0.0133]
posterior_mean  = diff.mean()                        # 0.0082
```

**Read it:** `P(control > treatment)` is the direct probability a p-value can't give. With big n, the credible interval ≈ the frequentist CI.

---

## H · Plot the posteriors

```python
plt.figure(figsize=(9, 5))
plt.hist(post30, bins=200, density=True, alpha=0.6, label='gate_30 (control)')
plt.hist(post40, bins=200, density=True, alpha=0.6, label='gate_40 (treatment)')
plt.xlabel('Day-7 retention rate'); plt.ylabel('Posterior density')
plt.legend(); plt.show()
```

---

## I · Business translation

```python
M = 1_000_000                                        # illustrative installs
lost_point = M * diff.mean()                         # 8,194
lost_lo, lost_hi = M * cred_low, M * cred_high       # 3,089 .. 13,277
risk = (diff < 0).mean()                             # 0.0008  (P treatment better)
```

---

## Quick reference — question → tool → function

| Business / stats question | Tool | Function |
|---|---|---|
| Did randomisation split correctly? | Chi-square GOF | `scipy.stats.chisquare` |
| Smallest effect we could detect? | Power / MDE | `norm.ppf` + formula · `NormalIndPower` |
| Is the gap distinguishable from zero? | Two-proportion z-test | `proportions_ztest` |
| How big could the true effect be? | Confidence interval | `confint_proportions_2indep` |
| How probable is it control is better? | Bayesian posterior | `np.random.default_rng().beta` |
| Proportion of a boolean column? | Vectorised mean | `series.mean()` |
| Successes & totals per group? | Grouped aggregate | `groupby(...).agg(['sum','count'])` |

---

## Reusable helpers (self-contained: scipy + numpy only, no statsmodels)

Drop these into any future binary-metric experiment. **Tested — they reproduce this project's numbers exactly.**

```python
import numpy as np
from scipy.stats import norm, chisquare

def check_srm(counts, expected_ratio=None, threshold=0.0005):
    """Sample-ratio-mismatch check. Pass counts like [n_ctrl, n_treat]."""
    counts = np.asarray(counts, float)
    if expected_ratio is None:                       # default: equal split
        expected_ratio = np.ones_like(counts) / len(counts)
    expected = counts.sum() * np.asarray(expected_ratio, float)
    chi2, p = chisquare(f_obs=counts, f_exp=expected)
    return {"chi2": chi2, "p": p, "passed": p > threshold}

def mde_two_prop(p_base, n, alpha=0.05, power=0.80):
    """Minimum detectable effect for a two-proportion test at fixed n."""
    z_a, z_b = norm.ppf(1 - alpha/2), norm.ppf(power)
    m = (z_a + z_b) * np.sqrt(2 * p_base * (1 - p_base) / n)
    return {"mde_abs": m, "mde_rel": m / p_base}

def ab_test_binary(s_ctrl, n_ctrl, s_treat, n_treat,
                   alpha=0.05, n_draws=200_000, seed=42):
    """Frequentist + Bayesian A/B test for a binary metric.
    effect = control - treatment  (positive => control better)."""
    p_c, p_t = s_ctrl/n_ctrl, s_treat/n_treat
    diff = p_c - p_t
    # pooled two-proportion z-test
    p_pool  = (s_ctrl + s_treat) / (n_ctrl + n_treat)
    se_pool = np.sqrt(p_pool*(1-p_pool)*(1/n_ctrl + 1/n_treat))
    z = diff / se_pool
    p_value = 2 * (1 - norm.cdf(abs(z)))
    # unpooled Wald 95% CI
    se_un = np.sqrt(p_c*(1-p_c)/n_ctrl + p_t*(1-p_t)/n_treat)
    zc = norm.ppf(1 - alpha/2)
    ci = (diff - zc*se_un, diff + zc*se_un)
    # Bayesian Beta(1,1) posterior, Monte-Carlo compare
    rng = np.random.default_rng(seed)
    bd = (rng.beta(1+s_ctrl,  1+(n_ctrl-s_ctrl),  n_draws)
          - rng.beta(1+s_treat, 1+(n_treat-s_treat), n_draws))
    return {"diff": diff, "z": z, "p_value": p_value, "ci95": ci,
            "prob_ctrl_better": (bd > 0).mean(),
            "credible95": tuple(np.percentile(bd, [2.5, 97.5]))}
```

**Usage:**

```python
check_srm([44700, 45489])
# {'chi2': 6.9024, 'p': 0.0086, 'passed': True}

mde_two_prop(0.1902, 44700)
# {'mde_abs': 0.0074, 'mde_rel': 0.0387}

ab_test_binary(8502, 44700, 8279, 45489)
# {'diff': 0.0082, 'z': 3.1644, 'p_value': 0.0016, 'ci95': (0.0031, 0.0133),
#  'prob_ctrl_better': 0.9992, 'credible95': (0.0031, 0.0133)}
```

---

## Common pitfalls (learned on this project)

| Pitfall | Fix |
|---|---|
| Judging SRM at α = 0.05 | Use **p < 0.0005** — it runs on every test, so a loose bar cries wolf. |
| Computing "observed power" | Circular. Compare **MDE** to an independently chosen meaningful effect. |
| Dropping an outlier before a proportion | One binary row can't move a proportion — **keep it**; drop only for means/plots. |
| Reading a raw point-estimate gap as "the answer" | A single sample wobbles — attach a **CI** and/or posterior before concluding. |
| Testing many metrics, reporting the best | Declare the **primary metric first**; treat others as exploratory. |
| Pooled vs unpooled SE confusion | z-**test** uses the **pooled** SE; the **CI** uses the **unpooled** SE. |
| Unseeded Monte-Carlo | Set `np.random.default_rng(42)` so results are reproducible. |
| Mixing up effect sign | Fix a convention (**control first**) and keep it everywhere. |

---

## What I learned from this step

A good project cheatsheet isn't a list of functions — it's a map from **questions to tools**. For binary-metric experiments, the whole workflow reduces to a handful of reusable moves: `chisquare` for validity, `norm.ppf` + a formula for power, `proportions_ztest`/`confint_proportions_2indep` for the frequentist estimate, and `rng.beta` + `percentile` for the Bayesian view. Wrapping those into three tested helper functions (`check_srm`, `mde_two_prop`, `ab_test_binary`) turns this one project into a toolkit you can run on the *next* experiment in minutes — which is exactly what makes a portfolio project compound into a skill.

---

*Companion to the full study module · Muhammad Haidar Abdurrahman · Business Intelligence & Data Analytics.*
