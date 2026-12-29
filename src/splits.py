"""
Deterministic patient-level SHA-256 hashing splits for Paper B.
Guarantees zero patient overlap across train/val/test and reproducibility across all 4 audits.
"""
from __future__ import annotations
import hashlib
from typing import Iterable, Tuple
import numpy as np
import pandas as pd

SEEDS = [11, 22, 33, 44, 55]

def hash_patient_to_unit(patient_id: str | int, salt: str = "paper_b_v1") -> float:
    """Map a patient identifier deterministically to [0, 1) via SHA-256."""
    digest = hashlib.sha256(f"{salt}:{patient_id}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return val / float(1 << 64)

def assign_patient_splits(
    patient_ids: Iterable[str | int],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    salt: str = "paper_b_v1",
) -> np.ndarray:
    """
    Assign each record to 'train', 'val', or 'test' strictly by patient_id hash.
    The test set (1 - train_frac - val_frac) must remain untouched until final audit.
    """
    assert 0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0
    assert train_frac + val_frac < 1.0
    splits = []
    t_cut = train_frac
    v_cut = train_frac + val_frac
    for pid in patient_ids:
        u = hash_patient_to_unit(pid, salt=salt)
        if u < t_cut:
            splits.append("train")
        elif u < v_cut:
            splits.append("val")
        else:
            splits.append("test")
    return np.array(splits, dtype=object)

def verify_no_patient_leakage(df: pd.DataFrame, patient_col: str, split_col: str = "split") -> Tuple[int, int, int]:
    """Assert zero patient overlap between train, val, and test partitions."""
    train_p = set(df.loc[df[split_col] == "train", patient_col])
    val_p = set(df.loc[df[split_col] == "val", patient_col])
    test_p = set(df.loc[df[split_col] == "test", patient_col])
    assert len(train_p & val_p) == 0, "Patient leakage between train and val!"
    assert len(train_p & test_p) == 0, "Patient leakage between train and test!"
    assert len(val_p & test_p) == 0, "Patient leakage between val and test!"
    return len(train_p), len(val_p), len(test_p)
