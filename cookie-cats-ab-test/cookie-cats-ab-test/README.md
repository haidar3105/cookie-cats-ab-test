# 🍪 Cookie Cats A/B Test — Gate Placement & Player Retention

> An end-to-end **A/B testing & causal-inference** project: does moving a mobile game's progression *gate* from level 30 to level 40 hurt player retention — and should we ship it?

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Libraries](https://img.shields.io/badge/stack-pandas%20%7C%20SciPy%20%7C%20statsmodels%20%7C%20NumPy-teal)
![Method](https://img.shields.io/badge/method-CRISP--DM-8A1538)
![Analysis](https://img.shields.io/badge/analysis-Frequentist%20%2B%20Bayesian-C8973A)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📌 TL;DR

A mobile game tested moving its progression gate later (level 30 → 40). Using a **90,189-player** randomised experiment, this project validates the test, quantifies the effect **two independent ways**, and turns it into a costed business decision.

| | |
|---|---|
| **Decision** | **Keep the gate at level 30 — do not ship `gate_40`.** |
| **Effect** | `gate_30` retains **0.82pp** better on day 7 (19.02% vs 18.20%). |
| **Confidence** | Frequentist **p = 0.0016**; Bayesian **P(gate_30 better) = 99.9%**. |
| **Business impact** | Shipping `gate_40` costs ≈ **8,200 day-7 returners / 1M installs** (range 3,100–13,300). |
| **Risk of the call** | ≈ **0.08%** chance `gate_40` is actually better. |

---

## ❓ The Problem

In free-to-play games, a **gate** pauses progression and nudges the player to wait or pay. Moving it *later* could help retention (more early fun) or hurt it (friction lands after players are invested) — the sign is unknown, so it's a question for an experiment, not an opinion.

The deliverable isn't a p-value; it's a **decision**: ship `gate_40`, or keep `gate_30`? The **primary metric — day-7 retention — was declared before looking at the data**, which is what keeps the result honest.

---

## 🔄 The Analytical Flow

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

**The key design choice:** validity and power (4a–4b) are checked *before* the effect is estimated (4c–4d). You confirm the experiment is trustworthy first, then read the result.

---

## 📊 Key Results

| Stage | Metric | Value | Meaning |
|---|---|---|---|
| EDA | Day-7 retention (gate_30 / gate_40) | 19.02% / 18.20% | Control higher |
| Validity | SRM χ² / p | 6.9024 / 0.0086 | **Pass** (bar is p < 0.0005) |
| Power | MDE (abs / rel) | 0.0074 / 3.87% | Observed effect clears the floor |
| Frequentist | z / p / 95% CI | 3.1644 / 0.0016 / [0.31pp, 1.33pp] | Significant; CI excludes 0 |
| Bayesian | P(30 > 40) / credible interval | 99.9% / [0.31pp, 1.33pp] | Same interval, direct probability |
| Decision | Impact / risk | ≈ 8,200 per 1M / 0.08% | Keep gate_30 |

**Posterior distributions of day-7 retention** — two narrow, barely-overlapping curves; the sliver of overlap *is* the ~0.08% chance `gate_40` is better:

![Posterior distributions](docs/images/posterior_distributions.png)

---

## 🗂️ Repository Structure

```
cookie-cats-ab-test/
├── README.md                       ← you are here
├── requirements.txt                ← dependencies
├── LICENSE
├── notebooks/
│   └── cookie_cats_ab_test.ipynb   ← the full analysis (run top to bottom)
├── src/
│   └── ab_testing.py               ← reusable, tested helpers (importable)
├── docs/
│   ├── study_module.md             ← deep-dive walkthrough (the "why")
│   ├── python_cheatsheet.md        ← quick code reference (the "how")
│   └── images/
└── data/
    └── README.md                   ← data source & how to obtain it
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce the headline numbers with the reusable helpers
python src/ab_testing.py
```

Expected output:

```text
SRM  : {'chi2': 6.9024, 'p': 0.0086, 'passed': True}
MDE  : {'mde_abs': 0.0074, 'mde_rel': 0.0387}
AB   : diff=0.0082  z=3.1644  p=0.0016
       CI95=(0.0031, 0.0133)  P(ctrl better)=0.9992
```

Use the helpers on **any** binary-metric experiment (retention, conversion, click-through):

```python
from src.ab_testing import check_srm, mde_two_prop, ab_test_binary

check_srm([n_control, n_treatment])          # is the split healthy?
mde_two_prop(baseline_rate, n_per_group)     # smallest detectable effect?
ab_test_binary(s_ctrl, n_ctrl, s_treat, n_treat)   # full frequentist + Bayesian test
```

To explore the full analysis with narrative, open **`notebooks/cookie_cats_ab_test.ipynb`** (also runnable in Google Colab).

---

## 🎓 Using This Repo as a Learning Resource

This project is structured so you can learn the workflow, not just read the result:

1. **Start with the [study module](docs/study_module.md).** It walks every CRISP-DM phase with objective → concept → code → output → interpretation, and a *"What I learned"* recap per stage.
2. **Keep the [cheatsheet](docs/python_cheatsheet.md) open beside it.** It maps each *question* to the right *tool* and *function* — the fastest way to recall the mechanics.
3. **Read `src/ab_testing.py`.** Seeing the three helpers implemented from scratch (SRM, MDE, the full test) is where the statistics become concrete.
4. **Re-derive it.** The real test of understanding: can you rebuild the SRM check, the MDE reasoning, the two-proportion z-test, and the Beta-posterior comparison from a blank notebook, explaining the *why* at each step?

**Interview-ready talking points** (with answers) live at the end of the study module — including the classic *"didn't you just test until something was significant?"* and *"why also run a Bayesian analysis?"*

---

## 🧠 What This Project Demonstrates

- **Causal inference** from a randomised experiment (randomisation ⇒ the measured difference *is* the causal effect).
- **Validity gating (SRM)** and **power analysis** *before* estimation — the discipline that separates a credible test from "run and hope."
- **Frequentist *and* Bayesian** estimation, and the ability to explain *why* they answer different questions yet converge here.
- **Translating statistics into a business decision** with quantified downside risk and explicit scope.

---

## 🔧 Possible Improvements

- Add a **revenue / monetisation** metric — a later gate may raise spend even if it slightly lowers retention (the biggest open question).
- **Segment** the effect by engagement (`sum_gamerounds` bands) to check for heterogeneity behind the average.
- **Extend the window** beyond 14 days to test durability of the effect.
- Add **sequential-testing** safeguards and **guardrail metrics** (crashes, session length) for a live rollout.

---

## 🛠️ Tech Stack

**Python** · pandas · NumPy · SciPy · statsmodels · matplotlib · Jupyter / Google Colab

---

## 👤 Author

**Muhammad Haidar Abdurrahman** — Business Intelligence & Data Analytics
📧 haidarmuhammad15@gmail.com · 🔗 [linkedin.com/in/abdurrahmanhaidar](https://linkedin.com/in/abdurrahmanhaidar)

## 📄 License

Released under the [MIT License](LICENSE). The Cookie Cats dataset belongs to its respective owners and is used here for educational purposes.
