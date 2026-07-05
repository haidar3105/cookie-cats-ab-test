# A/B Test Analysis & Causal Inference — Cookie Cats
### End-to-End Project Study Module (code + explanation, beginning to end)

> **What this document is.** A complete walkthrough of the project, organised by CRISP-DM phase. Every stage states its *objective*, the *concept* behind it, the *code* that was run, the *result* it produced, and *how to read that result* both technically and for the business. Each stage closes with a short **"What I learned"** recap for review. It is written to double as a GitHub study note and an interview preparation script.

---

## 0. Project at a Glance

**One-line summary.** A mobile game (Cookie Cats) tested moving its progression *gate* from level 30 to level 40; this project measures whether the later gate hurts player retention and makes a data-backed ship / don't-ship decision.

| Core question | Answer |
|---|---|
| **1. What problem does it solve?** | Whether to move the game's progression gate from level 30 → 40 without hurting retention. |
| **2. Why does it matter?** | Retention drives long-term revenue in free-to-play games; shipping a worse gate silently bleeds returning players. |
| **3. What data is used?** | Cookie Cats A/B test: 90,189 players, randomly split into `gate_30` (control) and `gate_40` (treatment). |
| **4. What methodology?** | CRISP-DM, framed as a controlled experiment / causal-inference workflow. |
| **5. What steps?** | Load → EDA → validity (SRM) → power (MDE) → frequentist estimate → Bayesian estimate → decision. |
| **6. What tools?** | Python, pandas, NumPy, SciPy, statsmodels, matplotlib (Google Colab). |
| **7. Expected result?** | A statistically defensible estimate of the retention difference, with uncertainty. |
| **8. How to interpret it?** | `gate_30` retains better by ~0.82pp on day 7; the effect is small, real, and low-risk to act on. |
| **9. How to improve it?** | Add a revenue metric, segment by engagement, extend the observation window. |
| **10. How to pitch it?** | "I ran an end-to-end experiment: validated the test, quantified the effect two ways, and turned it into a costed business decision." |

**Headline result:** keep the gate at level 30. Shipping `gate_40` would cost an estimated **~8,200 day-7 returners per million installs** (95% plausible range 3,100–13,300), against only a **~0.08%** chance `gate_40` is actually better.

---

## The Flow (CRISP-DM map)

```mermaid
flowchart TD
    A["1 · Business Understanding<br/>Ship gate_40 or keep gate_30?"] --> B["2 · Data Understanding<br/>Load + EDA, declare the metric"]
    B --> C["3 · Data Preparation<br/>Outlier decision, compute the gap"]
    C --> D{"4a · Validity gate — SRM<br/>Did randomisation work?"}
    D -->|pass| E["4b · Power analysis<br/>Detectable floor vs observed effect"]
    E --> F["4c · Frequentist estimate<br/>z-test, p-value, confidence interval"]
    F --> G["4d · Bayesian estimate<br/>P(better), credible interval"]
    G --> H["5 · Evaluation<br/>Both frameworks agree"]
    H --> I["6 · Deployment / Decision<br/>Keep gate_30 + quantified risk"]
```

The one non-obvious ordering choice: **validity and power (4a–4b) come *before* estimating the effect (4c–4d).** You confirm the experiment is trustworthy first; only then do you read the result. This is what separates a credible analysis from "run a test and hope."

---

## 1. Business Understanding

**Objective.** Turn a vague product question ("should we move the gate?") into a precise, testable decision.

**The situation.** A "gate" pauses progression and nudges the player to wait or pay. Moving it *later* (level 40) lets players go further before the first friction — which could either help retention (more early fun) or hurt it (the barrier now lands after players are more invested). We don't know the sign in advance, which is exactly why an experiment is warranted.

**The decision framing.** The output isn't a p-value; it's a choice: **ship `gate_40`, or keep `gate_30`.** Framing the decision first keeps every later step pointed at something actionable.

**Primary vs secondary metric — declared before looking at results.**

- **Primary (decision) metric: day-7 retention** — did the player come back a week after install? Harder to move and more tied to long-term value than day-1.
- **Secondary (context only): day-1 retention** — a directional check, never allowed to drive the decision on its own.

Declaring the primary metric *before* analysis is the single most important integrity move in the whole project. It stops the "test every metric, report whichever looks significant" anti-pattern.

**Hypotheses (for the primary metric).**

- H₀ (null): day-7 retention is equal for `gate_30` and `gate_40`.
- H₁ (alternative): day-7 retention differs between the two.

> **What I learned — Business Understanding.** A good experiment starts from a *decision*, not a dataset. Naming the primary metric up front, before seeing any split, is what makes the eventual result honest rather than cherry-picked.

---

## 2. Data Understanding

**Objective.** Learn the grain, size, quality, and shape of the data before touching statistics.

**Dataset schema.**

| Column | Type | Meaning |
|---|---|---|
| `userid` | int | Unique player ID (defines the grain: one row per player). |
| `version` | str | `gate_30` (control) or `gate_40` (treatment). |
| `sum_gamerounds` | int | Rounds played in the first 14 days. |
| `retention_1` | bool | Returned **1 day** after install. |
| `retention_7` | bool | Returned **7 days** after install (**primary metric**). |

### Step 1 — Load the data reproducibly

```python
import pandas as pd

# Load from a public raw-CSV URL so the notebook runs anywhere,
# with no manual download or Kaggle authentication.
url = ("https://raw.githubusercontent.com/ryanschaub/"
       "Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats.csv")
df = pd.read_csv(url)

print(df.shape)   # (90189, 5)
df.head()
```

**Result:** `(90189, 5)` — 90,189 players (rows) across 5 columns.

### Step 1 (cont.) — Data-quality checks

```python
df.info()                 # dtypes + non-null counts
df.isnull().sum()         # -> 0 missing values in every column
df.duplicated().sum()     # -> 0 duplicate rows
df['userid'].nunique() == len(df)   # -> True: userid is unique
```

**How to read it.** No missing values, no duplicate rows, and `userid` is unique — so the grain is confirmed as **one row per player**. Clean data means later surprises will come from *statistics*, not *plumbing*.

### Step 2 — Exploratory Data Analysis

```python
# 1) Group sizes — how many players landed in each variant
df['version'].value_counts()
# gate_30    44700
# gate_40    45489

# 2) Overall retention (context before splitting)
df[['retention_1', 'retention_7']].mean()
# retention_1    0.4452
# retention_7    0.1861

# 3) THE core comparison: retention by variant
df.groupby('version')[['retention_1', 'retention_7']].mean()
#           retention_1  retention_7
# gate_30      0.448188     0.190201
# gate_40      0.442283     0.182000

# 4) Engagement distribution — look for extreme values
df['sum_gamerounds'].describe()
# max = 49854  ->  a single extreme outlier (userid 6390605)
```

**How to read it.**

- **Retention drops with depth:** ~44.5% come back on day 1, but only ~18.6% on day 7. Day-7 is the scarcer, more meaningful signal.
- **The raw comparison:** on day 7, `gate_30` = 19.02% vs `gate_40` = 18.20%. The control looks higher — but this is a single sample, so the honest reaction is *"is that gap real, or noise?"* That question is the entire rest of the project.
- **One extreme outlier** in `sum_gamerounds` (49,854 rounds) — handled next.

> **What I learned — Data Understanding.** Profile before you model. Confirming the grain (one row per player), the metric scale (day-7 is scarcer than day-1), and the raw direction of the gap tells you what to expect *and* keeps you from over-reacting to a raw point estimate.

---

## 3. Data Preparation

**Objective.** Make the small number of judgement calls that shape every downstream number.

**Outlier decision (stated, not silent).**

```python
# The 49,854-round player is real, not corrupt.
# - KEEP it for retention analysis: retention is binary, so one row
#   cannot distort a proportion across ~45k players.
# - EXCLUDE it only for engagement plots/summaries, so the x-axis
#   stays readable.
engagement = df[df['sum_gamerounds'] < 10000]   # for plots only
```

**Why this matters.** Dropping a genuinely retained player to "clean" the data would throw away real signal. The rule is *context-dependent*: exclude the outlier where it distorts a **mean** (engagement), keep it where it can't distort a **proportion** (retention).

**Compute the gap — both lenses.**

```python
rates   = df.groupby('version')['retention_7'].mean()
abs_gap = rates['gate_30'] - rates['gate_40']   # 0.0082  -> 0.82 percentage points
rel_gap = abs_gap / rates['gate_40']            # 0.0451  -> 4.51% relative
```

**How to read it.** The *same* difference has two framings: **absolute** (0.82 percentage points) and **relative** (4.5% of the `gate_40` baseline). Report both — absolute for "how many players," relative for "how big compared to where we started." At 1M installs, 0.82pp ≈ **8,200 fewer day-7 returners**.

> **What I learned — Data Preparation.** Data cleaning is a set of defensible decisions, not a reflex. The outlier rule ("keep for proportions, drop for means") and reporting the gap in both absolute and relative terms are small choices that a reviewer will respect precisely because they were made deliberately.

---

## 4. Analysis & Modeling

This is the core, in four sub-steps. The logic: **prove the experiment is trustworthy (4a–4b), then estimate the effect two independent ways (4c–4d).**

### 4a. Validity — Sample Ratio Mismatch (SRM)

**Objective.** Confirm players were split as intended (~50/50). A skewed split signals an assignment or logging bug that would invalidate *every* downstream comparison.

**Concept.** If assignment is truly random and 50/50, the observed group sizes should be close to equal. A chi-square goodness-of-fit test compares the observed counts against the expected 50/50 and asks how surprising the imbalance is.

```python
from scipy.stats import chisquare

observed = df['version'].value_counts().sort_index().values   # [44700, 45489]
total    = observed.sum()
expected = [total / 2, total / 2]                             # intended 50/50

chi2, p = chisquare(f_obs=observed, f_exp=expected)
print(f"chi2 = {chi2:.4f}, p = {p:.4f}")
# chi2 = 6.9024, p = 0.0086
```

**Result:** χ² = 6.9024, p = 0.0086.

**How to read it — the key teaching point.** At a naïve α = 0.05, p = 0.0086 *looks* like a failure. But **0.05 is the wrong bar for SRM.** SRM is a diagnostic you run on *every* experiment; at a 5% false-alarm rate you would flag perfectly healthy tests constantly. The industry standard (Microsoft / Kohavi–Tang–Xu) is **p < 0.0005**. Since 0.0086 > 0.0005, the split is within normal random variation:

> **SRM check: PASSED — the groups are balanced and safe to compare.**

*(Caveat: this assumes the intended split really was 50/50, which the dataset doesn't document. Stated as an assumption.)*

> **What I learned — Validity.** The right significance threshold depends on the *job* the test is doing. A routine health check that runs on every experiment needs a far stricter bar (p < 0.0005) than a one-off hypothesis test (p < 0.05), or it cries wolf. Checking validity *before* estimating the effect is non-negotiable.

### 4b. Power Analysis — Minimum Detectable Effect (MDE)

**Objective.** With the sample size already fixed, ask the useful question: *what is the smallest effect this experiment could reliably detect?*

**Concept.** Statistical power (conventionally 80%) is the chance of detecting a real effect of a given size. Because *n* is fixed here, we don't solve for sample size — we solve for the **MDE**: the smallest true difference that, at 80% power and α = 0.05, we'd expect to catch. If the effect we later observe sits *above* the MDE, the test was adequately powered for it.

```python
import numpy as np
from scipy.stats import norm

p     = 0.1902     # baseline day-7 retention (gate_30)
n     = 44700      # smaller arm, conservative
alpha = 0.05
power = 0.80

z_alpha = norm.ppf(1 - alpha / 2)   # 1.96  (two-sided significance)
z_power = norm.ppf(power)           # 0.84  (80% power)

se  = np.sqrt(2 * p * (1 - p) / n)  # SE of the difference under H0
mde = (z_alpha + z_power) * se
print(f"MDE (absolute) = {mde:.4f}  ({mde / p:.2%} relative)")
# MDE (absolute) = 0.0074  (3.87% relative)
```

**Cross-check with statsmodels (Cohen's h):**

```python
from statsmodels.stats.power import NormalIndPower

h  = NormalIndPower().solve_power(nobs1=44700, alpha=0.05, power=0.80,
                                  ratio=45489/44700, alternative='two-sided')
phi1 = 2 * np.arcsin(np.sqrt(0.1902))    # convert Cohen's h back to a gap
p2   = np.sin((phi1 - h) / 2) ** 2
print(f"Cohen's h = {h:.4f}, MDE ≈ {0.1902 - p2:.4f} ({(0.1902 - p2)/0.1902:.2%} relative)")
# Cohen's h = 0.0187, MDE ≈ 0.0073 (3.82% relative)
```

**Result:** MDE ≈ **0.0074** (hand-rolled) and **0.0073** (statsmodels) — two methods agree. The effect that later appears (**0.82pp**) sits just above this ~0.74pp floor.

**How to read it.** The test could reliably detect effects of ~0.74pp or larger, and the observed 0.82pp clears that bar. So a significant result here will be **trustworthy**, and a null would have been **informative** (a genuine "no meaningful effect"), not just "too little data."

> **What I learned — Power.** When the sample is fixed, reframe power as the *minimum detectable effect*. Compare the MDE to an independently chosen meaningful effect — never compute "observed power" from the observed effect, which is circular. Two independent methods agreeing on the MDE is a good reproducibility signal.

### 4c. Frequentist Effect Estimate

**Objective.** Attach uncertainty to the 0.82pp gap: a p-value and a confidence interval from a two-proportion z-test.

**Concept.**

- **p-value** answers a narrow question: *if the true difference were exactly zero, how surprising is a gap this large?* Small p → "rarely happens by chance." It does **not** measure effect size.
- **Confidence interval (CI)** is the decision input: a range of plausible values for the *true* difference. A 95% CI that **excludes zero** is the mirror image of p < 0.05.

```python
from statsmodels.stats.proportion import (
    proportions_ztest, confint_proportions_2indep
)

counts = df.groupby('version')['retention_7'].agg(['sum', 'count'])
s30, n30 = counts.loc['gate_30', 'sum'], counts.loc['gate_30', 'count']
s40, n40 = counts.loc['gate_40', 'sum'], counts.loc['gate_40', 'count']

# Two-proportion z-test (gate_30 first -> positive diff means gate_30 > gate_40)
z_stat, p_val = proportions_ztest([s30, s40], [n30, n40])

# 95% CI for the difference in proportions (gate_30 - gate_40)
ci_low, ci_high = confint_proportions_2indep(s30, n30, s40, n40, method='wald')

print(f"difference (30 - 40): {s30/n30 - s40/n40:.4f}")
print(f"z = {z_stat:.4f}, p-value = {p_val:.4f}")
print(f"95% CI for difference: [{ci_low:.4f}, {ci_high:.4f}]")
# difference (30 - 40): 0.0082
# z = 3.1644, p-value = 0.0016
# 95% CI for difference: [0.0031, 0.0133]
```

**Result:** difference = +0.0082, **z = 3.1644, p = 0.0016, 95% CI = [0.0031, 0.0133]**.

**How to read it.**

- **p = 0.0016:** if day-7 retention were truly identical, a gap this big would arise by chance less than 0.2% of the time → reject the null of "no difference."
- **CI = [0.31pp, 1.33pp]:** the plausible true effect lies between +0.3 and +1.3 percentage points, entirely above zero. Moving to `gate_40` plausibly *costs* 0.3–1.3pp of day-7 retention — not trivially tiny, and not a huge missed effect.

**Secondary metric (day-1) — the instructive contrast.**

```python
c1 = df.groupby('version')['retention_1'].agg(['sum', 'count'])
s30_1, n30_1 = c1.loc['gate_30', 'sum'], c1.loc['gate_30', 'count']
s40_1, n40_1 = c1.loc['gate_40', 'sum'], c1.loc['gate_40', 'count']

z1, p1 = proportions_ztest([s30_1, s40_1], [n30_1, n40_1])
lo1, hi1 = confint_proportions_2indep(s30_1, n30_1, s40_1, n40_1, method='wald')
print(f"diff = {s30_1/n30_1 - s40_1/n40_1:.4f}, z = {z1:.4f}, p = {p1:.4f}, "
      f"CI = [{lo1:.4f}, {hi1:.4f}]")
# diff = 0.0059, z = 1.7841, p = 0.0744, CI = [-0.0006, 0.0124]
```

**How to read the contrast.** Day-1 shows the *same direction* (gate_30 higher) but **does not reach significance** (p ≈ 0.074; CI includes zero). Same experiment, two metrics, two verdicts — exactly why declaring day-7 as primary *before* analysis mattered.

> **What I learned — Frequentist.** The p-value is a screening gate ("is it distinguishable from zero?"); the CI is the decision input ("how big could it plausibly be?"). A zero-excluding CI and p < 0.05 are the same fact viewed two ways. The day-1 vs day-7 split shows why a pre-declared primary metric protects you from metric-shopping.

### 4d. Bayesian Effect Estimate

**Objective.** Answer the question the business actually asks — *what is the probability `gate_30` is the better variant?* — which the frequentist framework cannot state directly.

**Concept.** Frequentist inference treats the true effect as a fixed unknown, so it can't put a probability on a hypothesis. Bayesian inference treats each group's true retention rate as an unknown **distribution**, updates it with the data, and lets us read off P(gate_30 > gate_40) directly.

- **Prior:** `Beta(1, 1)` — flat; every retention rate equally plausible before data.
- **Update (conjugacy):** posterior = `Beta(1 + retained, 1 + churned)`, closed-form.
- **Compare:** draw many samples from each posterior; the fraction where `gate_30` exceeds `gate_40` is the probability it's better.

```python
import numpy as np

rng = np.random.default_rng(42)   # reproducible

s30, n30 = df[df.version=='gate_30'].retention_7.sum(), (df.version=='gate_30').sum()
s40, n40 = df[df.version=='gate_40'].retention_7.sum(), (df.version=='gate_40').sum()

# Posteriors under a flat Beta(1,1) prior: Beta(1 + successes, 1 + failures)
post30 = rng.beta(1 + s30, 1 + (n30 - s30), size=200_000)
post40 = rng.beta(1 + s40, 1 + (n40 - s40), size=200_000)

diff = post30 - post40                      # posterior of the difference
prob_30_better       = (diff > 0).mean()
ci_low, ci_high      = np.percentile(diff, [2.5, 97.5])

print(f"P(gate_30 > gate_40) = {prob_30_better:.4f}")
print(f"95% credible interval: [{ci_low:.4f}, {ci_high:.4f}]")
print(f"Posterior mean difference: {diff.mean():.4f}")
# P(gate_30 > gate_40) = 0.9992
# 95% credible interval: [0.0031, 0.0133]
# Posterior mean difference: 0.0082
```

**Optional — visualise the two posteriors:**

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 5))
plt.hist(post30, bins=200, density=True, alpha=0.6, label='gate_30 (control)')
plt.hist(post40, bins=200, density=True, alpha=0.6, label='gate_40 (treatment)')
plt.xlabel('Day-7 retention rate'); plt.ylabel('Posterior density')
plt.title('Posterior distributions of day-7 retention by group')
plt.legend(); plt.show()
```

**Result:** **P(gate_30 > gate_40) = 99.9%**, 95% credible interval **[0.0031, 0.0133]**, posterior mean **0.0082**.

**How to read it.** Given the data, we're ~99.9% sure the control retains better — the direct statement a p-value can't make. The credible interval is **numerically identical** to the frequentist CI, and the posterior mean equals the point estimate. With ~90k players the flat prior is swamped by the data, so the two frameworks converge on the same numbers; what differs is *interpretation* (a probability about the effect vs. a statement about the procedure's long-run coverage). The two narrow, barely-overlapping posteriors make the tiny ~0.08% "gate_40 is actually better" sliver visible.

> **What I learned — Bayesian.** The Beta distribution is the natural model for an unknown probability, and its conjugacy with binary data gives a closed-form posterior — no heavy machinery. Reporting a result two independent ways (frequentist + Bayesian) shows the conclusion isn't an artifact of one statistical philosophy.

---

## 5. Evaluation

**Objective.** Read the combined evidence and pressure-test it before deciding.

**Both frameworks agree.**

| Framework | Question it answers | Headline | Interval (day-7 gap) |
|---|---|---|---|
| Frequentist | "If the effect were zero, how surprising is this data?" | p = 0.0016 | 95% CI [0.31pp, 1.33pp] |
| Bayesian | "How probable is it that gate_30 is better?" | P = 99.9% | 95% credible [0.31pp, 1.33pp] |

The effect is **real, positive, and modest**. Convergence across two philosophies is a robustness signal.

**The multiple-comparisons question (be ready for it).** Two metrics were tested (day-7 and day-1). A strict view says testing several metrics inflates the false-positive rate. The built-in defence: day-7 was pre-declared as the *single decision metric*, so it pays no correction penalty; day-1 is exploratory context. This is why the primary/secondary split in Phase 1 was worth the discipline.

> **What I learned — Evaluation.** Trust rises when independent methods agree. And anticipating the obvious critique ("didn't you just test until something was significant?") with a pre-registered primary metric is what makes the analysis defensible under questioning.

---

## 6. Deployment / Decision

**Objective.** Translate statistics into a business recommendation with the risk spelled out. No new statistics here — this is the judgement layer.

```python
# Reuse the Bayesian posterior for an uncertainty-aware business impact.
abs_effect      = diff.mean()                       # posterior mean gap
ci_low, ci_high = np.percentile(diff, [2.5, 97.5])
monthly_installs = 1_000_000                        # illustrative assumption

print(f"Lost day-7 returners per {monthly_installs:,} installs if gate_40 ships:")
print(f"  point estimate: {monthly_installs * abs_effect:,.0f}")
print(f"  95% range:      {monthly_installs * ci_low:,.0f} to "
      f"{monthly_installs * ci_high:,.0f}")
print(f"P(gate_40 actually better) = {(diff < 0).mean():.4f}  <- risk we accept")
# point estimate: 8,194
# 95% range:      3,089 to 13,277
# P(gate_40 actually better) = 0.0008
```

**Recommendation: keep the gate at level 30 — do not ship `gate_40`.**

- **Magnitude:** shipping `gate_40` costs ~0.82pp of day-7 retention ≈ **~8,200 fewer day-7 returners per 1M installs** (plausible range **3,100–13,300**).
- **Risk of this call:** only **~0.08%** chance `gate_40` is truly better — a small, quantified risk accepted in exchange for avoiding a likely retention loss.

**Scope — what this analysis does *not* claim.**

- **Day-7 retention only**, within a 14-day window — no claim about long-term retention or lifetime value.
- **No revenue effect.** A later gate might monetise differently; that is unmeasured here and would need its own test.
- The **day-1** secondary metric pointed the same way but wasn't significant, so no day-1 claim is made.

> **What I learned — Deployment.** The deliverable is a *decision*, not a statistic. Converting an abstract 0.82pp into "≈8,200 returners per million installs," carrying the uncertainty into that business figure, and naming what you *didn't* test is what makes an analysis read as an analyst's work rather than a student's.

---

## 7. Results Summary

| Stage | Metric | Value | Meaning |
|---|---|---|---|
| EDA | Day-7 retention (gate_30 / gate_40) | 19.02% / 18.20% | Control higher |
| Prep | Absolute / relative gap | 0.82pp / 4.51% | Small but non-zero |
| Validity | SRM χ² / p | 6.9024 / 0.0086 | **Pass** (bar is p<0.0005) |
| Power | MDE (abs / rel) | 0.0074 / 3.87% | Effect clears the floor |
| Frequentist | z / p / 95% CI | 3.1644 / 0.0016 / [0.31pp, 1.33pp] | Significant, CI excludes 0 |
| Frequentist (day-1) | p / 95% CI | 0.0744 / [−0.06pp, 1.24pp] | Not significant |
| Bayesian | P(30>40) / credible interval | 99.9% / [0.31pp, 1.33pp] | Same interval, direct probability |
| Decision | Impact / risk | ~8,200 per 1M / 0.08% | Keep gate_30 |

---

## 8. How This Project Could Be Improved

1. **Add a revenue / monetisation metric.** Retention is only half the story; a later gate could raise spend even if it slightly lowers retention. This is the biggest open question.
2. **Segment the effect.** Estimate the gap for low- vs high-engagement players (e.g., by `sum_gamerounds` bands) — the average may hide heterogeneity.
3. **Extend the window.** Day-7 within a 14-day dataset says nothing about day-30+; a longer horizon would test durability.
4. **Sequential / peeking safeguards.** In a live rollout, add sequential testing so the experiment can stop early without inflating false positives.
5. **Guardrail metrics.** Track crash rate, session length, and support tickets so a retention "win" isn't hiding a UX regression.

---

## 9. Portfolio / CV / Interview Framing

**CV bullet (résumé-ready).**
> Designed and analysed an end-to-end A/B test on 90,189 players (Cookie Cats gate placement): validated the split with a sample-ratio-mismatch check, ran a power/MDE analysis, and estimated the effect with both a two-proportion z-test (p ≈ 0.0016) and a Bayesian posterior (99.9% probability), delivering a costed ship/don't-ship recommendation (~8,200 retained users per million installs at stake).

**Portfolio blurb (2–3 sentences).**
> A mobile game tested moving its progression gate from level 30 to 40. I ran the full experiment workflow — validity, power, frequentist and Bayesian estimation — and converted the result into a business decision with quantified downside risk. Recommendation: keep gate-30; both statistical frameworks agree the effect is real, small, and low-risk to act on.

**Likely interview questions — and crisp answers.**

- *"Why check SRM, and why not at p < 0.05?"* → SRM catches assignment/logging bugs before you trust anything. It runs on every test, so at 5% you'd flag healthy experiments constantly; the standard bar is p < 0.0005.
- *"What does your confidence interval mean?"* → If we reran the experiment many times, ~95% of such intervals would contain the true difference; here it's entirely above zero, so the effect is distinguishable from noise and bounded to ~0.3–1.3pp.
- *"Why also run a Bayesian analysis?"* → To state P(gate_30 better) directly — the question stakeholders ask — which the p-value can't. With this much data both frameworks agree, which is itself reassuring.
- *"Didn't you just test until something was significant?"* → No — day-7 was the pre-declared decision metric; day-1 was exploratory context and wasn't significant.
- *"The effect is tiny — why act on it?"* → Because it's real and one-directional, and 0.82pp is ~8,200 returners per million installs; keeping gate-30 avoids that loss at ~0.08% risk of being wrong.

---

## 10. Appendix

**Environment / requirements.**

```text
python >= 3.9
pandas
numpy
scipy
statsmodels
matplotlib
```

**Reproducibility notes.**

- Data loaded from a fixed public URL — no manual download.
- Bayesian sampling seeded with `np.random.default_rng(42)`; 200,000 draws, so Monte-Carlo error is negligible at the reported precision.
- `gate_30` is placed first throughout, so a **positive** difference always means the control retained better.

**Concept glossary.**

| Term | Plain-English meaning |
|---|---|
| A/B test | A randomised experiment comparing two variants. |
| Causal inference | Using randomisation so the measured difference *is* the causal effect. |
| SRM | Sample Ratio Mismatch — a check that the split matched the intended ratio. |
| Power / MDE | Power = chance of catching a real effect; MDE = smallest effect detectable at fixed n. |
| p-value | Probability of data this extreme *if* the null (no effect) were true. |
| Confidence interval | Range of plausible true values; 95% of such intervals cover the truth over many repeats. |
| Bayesian posterior | Updated distribution of an unknown after combining prior + data. |
| Credible interval | Range containing the true value with a stated probability (e.g., 95%). |
| Conjugate prior | A prior (Beta) that yields a closed-form posterior for the likelihood (binary). |

---

*Project by Muhammad Haidar Abdurrahman · Business Intelligence & Data Analytics.*
