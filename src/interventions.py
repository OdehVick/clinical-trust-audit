"""
Unified post-training mechanism intervention operators and explanation faithfulness utilities.
Supports:
  1. Clamping (zero, uniform 1/M, training-set mean, one)
  2. Cross-patient permutation (100 draws per seed)
  3. Corruption degradation slope estimation
  4. Progressive Deletion / Insertion faithfulness curves (AUDIC)
"""
from __future__ import annotations
from typing import Callable, Dict, List
import numpy as np
import torch

def clamp_trust_signal(
    signal: torch.Tensor,
    mode: str,
    train_mean: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """
    Replace a learned trust/gate/variance signal at test time with a pre-specified constant.
    mode in {'zero', 'uniform', 'mean', 'one'}.
    """
    if mode == "zero":
        return torch.zeros_like(signal)
    if mode == "one":
        return torch.ones_like(signal)
    if mode == "uniform":
        if signal.ndim >= 2:
            return torch.full_like(signal, 1.0 / float(signal.shape[-1]))
        return torch.ones_like(signal)
    if mode == "mean":
        assert train_mean is not None, "train_mean must be provided for mode='mean'"
        if isinstance(train_mean, torch.Tensor):
            return train_mean.to(signal.device, dtype=signal.dtype).expand_as(signal)
        return torch.full_like(signal, float(train_mean))
    raise ValueError(f"Unknown clamp mode: {mode}")

def permute_trust_signal(signal: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Randomly permute trust/gate/variance signal along batch (patient) dimension."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    perm = torch.randperm(signal.shape[0], generator=g).to(signal.device)
    return signal[perm]

def compute_degradation_slope(severities: np.ndarray, metric_values: np.ndarray) -> float:
    """Ordinary least squares slope of metric vs. corruption severity."""
    x = np.asarray(severities, dtype=float)
    y = np.asarray(metric_values, dtype=float)
    slope, _ = np.polyfit(x, y, deg=1)
    return float(slope)

def compute_deletion_insertion_audic(
    predict_prob_fn: Callable[[np.ndarray], np.ndarray],
    x_inputs: np.ndarray,
    attributions: np.ndarray,
    baseline_value: float | np.ndarray = 0.0,
    steps: int = 10,
) -> Dict[str, float | List[float]]:
    """
    Progressive deletion (mask highest-attributed features first) and insertion
    (reveal highest-attributed features first) from 0% to 100%.
    Works on tabular (N, D) or flattened patches/channels.
    Returns Area Under Deletion Curve (lower = more faithful),
    Area Under Insertion Curve (higher = more faithful), and step curves.
    """
    N, D = x_inputs.shape
    fracs = np.linspace(0.0, 1.0, steps + 1)
    order = np.argsort(-np.abs(attributions), axis=1)  # descending importance
    base = np.broadcast_to(baseline_value, x_inputs.shape).copy()

    del_scores, ins_scores = [], []
    for f in fracs:
        k = int(round(f * D))
        x_del = x_inputs.copy()
        x_ins = base.copy()
        if k > 0:
            rows = np.arange(N)[:, None]
            top_idx = order[:, :k]
            x_del[rows, top_idx] = base[rows, top_idx]
            x_ins[rows, top_idx] = x_inputs[rows, top_idx]
        del_scores.append(float(np.mean(predict_prob_fn(x_del))))
        ins_scores.append(float(np.mean(predict_prob_fn(x_ins))))

    audc = float(np.trapz(del_scores, fracs))
    auic = float(np.trapz(ins_scores, fracs))
    return {
        "fractions": fracs.tolist(),
        "deletion_curve": del_scores,
        "insertion_curve": ins_scores,
        "audc": audc,
        "auic": auic,
    }
