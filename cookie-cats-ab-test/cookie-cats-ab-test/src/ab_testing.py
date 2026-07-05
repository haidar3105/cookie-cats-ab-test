"""
ab_testing.py
=============
Reusable helpers for analysing a binary-metric A/B test (e.g. retention,
conversion, click-through), extracted from the Cookie Cats gate-placement
project.

Convention
----------
The **control** group is always passed first, so a **positive** difference
means the control variant performed better.

Every function is dependency-light (NumPy + SciPy only) and reproduces the
project's published numbers exactly.

Quick start
-----------
>>> from ab_testing import check_srm, mde_two_prop, ab_test_binary
>>> check_srm([44700, 45489])
{'chi2': 6.902..., 'p': 0.0086..., 'passed': True}
>>> ab_test_binary(8502, 44700, 8279, 45489)['prob_ctrl_better']
0.9992
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chisquare, norm

__all__ = ["check_srm", "mde_two_prop", "ab_test_binary"]


def check_srm(counts, expected_ratio=None, threshold: float = 0.0005) -> dict:
    """Sample Ratio Mismatch (SRM) validity check.

    Confirms the observed group sizes match the intended split. A failure
    signals an assignment/logging bug that would invalidate the experiment.

    Parameters
    ----------
    counts : sequence of int
        Observed group sizes, e.g. ``[n_control, n_treatment]``.
    expected_ratio : sequence of float, optional
        Intended split (defaults to an equal split across groups).
    threshold : float
        Significance bar. Use a strict ``0.0005`` (not ``0.05``): SRM runs on
        every experiment, so a loose bar would flag healthy tests constantly.

    Returns
    -------
    dict with ``chi2``, ``p`` and ``passed`` (``True`` when ``p > threshold``).
    """
    counts = np.asarray(counts, dtype=float)
    if expected_ratio is None:
        expected_ratio = np.ones_like(counts) / len(counts)
    expected = counts.sum() * np.asarray(expected_ratio, dtype=float)
    chi2, p = chisquare(f_obs=counts, f_exp=expected)
    return {"chi2": float(chi2), "p": float(p), "passed": bool(p > threshold)}


def mde_two_prop(p_base: float, n: int, alpha: float = 0.05,
                 power: float = 0.80) -> dict:
    """Minimum Detectable Effect for a two-proportion test at fixed n.

    Answers "what is the smallest true difference this sample could reliably
    detect?" — the right question when sample size is already fixed.

    Parameters
    ----------
    p_base : float
        Baseline proportion (e.g. the control group's rate).
    n : int
        Per-group sample size (use the smaller arm to be conservative).
    alpha, power : float
        Significance level and desired power (defaults: 0.05, 0.80).

    Returns
    -------
    dict with ``mde_abs`` (absolute) and ``mde_rel`` (relative to ``p_base``).
    """
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    se = np.sqrt(2 * p_base * (1 - p_base) / n)
    mde = (z_alpha + z_power) * se
    return {"mde_abs": float(mde), "mde_rel": float(mde / p_base)}


def ab_test_binary(s_ctrl: int, n_ctrl: int, s_treat: int, n_treat: int,
                   alpha: float = 0.05, n_draws: int = 200_000,
                   seed: int = 42) -> dict:
    """Full frequentist + Bayesian A/B test for a binary metric.

    Effect is defined as ``control - treatment`` (positive => control better).

    Parameters
    ----------
    s_ctrl, n_ctrl : int
        Successes and total for the control group.
    s_treat, n_treat : int
        Successes and total for the treatment group.
    alpha : float
        1 - confidence level for the interval (default 0.05 => 95%).
    n_draws : int
        Monte-Carlo draws for the Bayesian posterior comparison.
    seed : int
        Seed for reproducible sampling.

    Returns
    -------
    dict with:
        diff             point estimate of the difference
        z, p_value       pooled two-proportion z-test
        ci95             unpooled Wald confidence interval (tuple)
        prob_ctrl_better Bayesian P(control > treatment)
        credible95       Bayesian 95% credible interval (tuple)

    Notes
    -----
    The z-**test** uses a **pooled** standard error (estimated under the null
    of no difference), while the confidence **interval** uses an **unpooled**
    SE (estimating the actual difference). Same data, two SEs, two questions.
    """
    p_c, p_t = s_ctrl / n_ctrl, s_treat / n_treat
    diff = p_c - p_t

    # Frequentist: pooled two-proportion z-test
    p_pool = (s_ctrl + s_treat) / (n_ctrl + n_treat)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_ctrl + 1 / n_treat))
    z = diff / se_pool
    p_value = 2 * (1 - norm.cdf(abs(z)))

    # 95% Wald confidence interval (unpooled SE)
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_ctrl + p_t * (1 - p_t) / n_treat)
    z_crit = norm.ppf(1 - alpha / 2)
    ci = (diff - z_crit * se_unpooled, diff + z_crit * se_unpooled)

    # Bayesian: flat Beta(1, 1) prior -> Beta(1+successes, 1+failures) posterior
    rng = np.random.default_rng(seed)
    post_ctrl = rng.beta(1 + s_ctrl, 1 + (n_ctrl - s_ctrl), n_draws)
    post_treat = rng.beta(1 + s_treat, 1 + (n_treat - s_treat), n_draws)
    bdiff = post_ctrl - post_treat

    return {
        "diff": float(diff),
        "z": float(z),
        "p_value": float(p_value),
        "ci95": (float(ci[0]), float(ci[1])),
        "prob_ctrl_better": float((bdiff > 0).mean()),
        "credible95": tuple(float(x) for x in np.percentile(bdiff, [2.5, 97.5])),
    }


if __name__ == "__main__":
    # Reproduces the Cookie Cats project's published numbers.
    print("SRM  :", check_srm([44700, 45489]))
    print("MDE  :", mde_two_prop(0.1902, 44700))
    r = ab_test_binary(8502, 44700, 8279, 45489)
    print("AB   : diff={diff:.4f}  z={z:.4f}  p={p_value:.4f}".format(**r))
    print("       CI95={ci95}  P(ctrl better)={prob_ctrl_better:.4f}".format(**r))
    print("       credible95={credible95}".format(**r))
