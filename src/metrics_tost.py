"""
Pre-specified multi-axis metrics, paired patient-level bootstrap, and TOST equivalence testing.
Locked margins (defined prior to test-set inspection):
  AUROC: +/- 0.005 | AUPRC: +/- 0.005 | Brier: +/- 0.005 | ECE: +/- 0.005 | NLL: +/- 0.010 | Slope: +/- 0.005
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression

TOST_MARGINS: Dict[str, float] = {
    "auroc": 0.005,
    "auprc": 0.005,
    "brier": 0.005,
    "ece": 0.005,
    "nll": 0.010,
    "degradation_slope": 0.005,
}

def compute_ece_equal_mass(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error with equal-mass (quantile) bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(y_prob, quantiles)
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob > edges[i]) & (y_prob <= edges[i + 1])
        cnt = np.sum(mask)
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
    return float(ece)

def compute_calibration_slope_intercept(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Logistic calibration slope and intercept on predicted logits."""
    y_true = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logits, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])

def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute the full multi-axis clinical trustworthiness metric suite."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    slope, intercept = compute_calibration_slope_intercept(y_true, y_prob)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "nll": float(log_loss(y_true, y_prob)),
        "ece": compute_ece_equal_mass(y_true, y_prob, n_bins=15),
        "cal_slope": slope,
        "cal_intercept": intercept,
    }

def paired_patient_bootstrap_tost(
    y_true: np.ndarray,
    prob_base: np.ndarray,
    prob_int: np.ndarray,
    patient_ids: np.ndarray,
    metric_name: str = "auroc",
    n_boot: int = 1000,
    seed: int = 42,
    margin: float | None = None,
) -> Dict[str, float | str]:
    """
    Paired patient-level bootstrap for Delta = metric(intervened) - metric(base).
    Evaluates TOST practical equivalence at alpha=0.05 (90% CI strictly inside [-margin, +margin]).
    """
    if margin is None:
        margin = TOST_MARGINS[metric_name]

    y_true = np.asarray(y_true, dtype=int)
    prob_base = np.asarray(prob_base, dtype=float)
    prob_int = np.asarray(prob_int, dtype=float)
    patient_ids = np.asarray(patient_ids)

    # Group indices by patient for cluster/patient-level resampling
    unique_pids, inv = np.unique(patient_ids, return_inverse=True)
    pid_to_idx = [np.where(inv == k)[0] for k in range(len(unique_pids))]

    base_val = compute_all_metrics(y_true, prob_base)[metric_name]
    int_val = compute_all_metrics(y_true, prob_int)[metric_name]
    point_diff = int_val - base_val

    rng = np.random.default_rng(seed)
    diffs = []
    n_p = len(unique_pids)
    for _ in range(n_boot):
        sampled_p = rng.integers(0, n_p, size=n_p)
        idx = np.concatenate([pid_to_idx[p] for p in sampled_p])
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        m_base = compute_all_metrics(yb, prob_base[idx])[metric_name]
        m_int = compute_all_metrics(yb, prob_int[idx])[metric_name]
        diffs.append(m_int - m_base)

    diffs = np.asarray(diffs, dtype=float)
    ci90_lo, ci90_hi = np.percentile(diffs, [5.0, 95.0])
    ci95_lo, ci95_hi = np.percentile(diffs, [2.5, 97.5])

    higher_is_better = metric_name in {"auroc", "auprc"}
    if ci90_lo > -margin and ci90_hi < margin:
        verdict = "EQUIVALENT"
    elif (ci95_hi < 0 and higher_is_better) or (ci95_lo > 0 and not higher_is_better):
        verdict = "DEGRADED"
    elif (ci95_lo > 0 and higher_is_better) or (ci95_hi < 0 and not higher_is_better):
        verdict = "IMPROVED"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "metric": metric_name,
        "base": float(base_val),
        "intervened": float(int_val),
        "delta": float(point_diff),
        "ci90_lo": float(ci90_lo),
        "ci90_hi": float(ci90_hi),
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "margin": float(margin),
        "tost_verdict": verdict,
    }
