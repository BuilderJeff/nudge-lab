"""Blocked randomization within strata, with an audit log.

Units are sorted by id inside each stratum and assigned in permuted blocks. Each
stratum draws from its own random stream, seeded from the global seed and a hash of
the stratum label. Adding or removing units in one stratum therefore never changes the
assignments in another, which makes the log easy to check by hand.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ._version import __version__


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stratum_key(values: Sequence[Any]) -> str:
    return "|".join(str(v) for v in values)


def _block_sequence(n: int, n_arms: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Arm indices for n units, built from shuffled blocks with equal arm counts."""
    per_arm = block_size // n_arms
    base = np.repeat(np.arange(n_arms), per_arm)
    n_blocks = -(-n // block_size)
    seq = np.concatenate([rng.permutation(base) for _ in range(n_blocks)])
    return seq[:n]


def _assignment_digest(ids: pd.Series, arms: pd.Series) -> str:
    pairs = sorted(f"{i}\t{a}" for i, a in zip(ids.astype(str), arms.astype(str)))
    return _sha256("\n".join(pairs))


def assign_blocked(
    units: pd.DataFrame,
    seed: int,
    arms: Sequence[str] = ("control", "treatment"),
    strata_cols: Sequence[str] = (),
    block_size: int = 4,
    id_col: str = "student_id",
    arm_col: str = "arm",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign units to arms with permuted blocks inside each stratum.

    Returns a copy of ``units`` with an ``arm_col`` column, plus an audit log that
    records the seed, the design and a hash of the assignment. Within any stratum the
    arm counts differ by at most ``block_size / len(arms)``.
    """
    arms = tuple(arms)
    n_arms = len(arms)
    if n_arms < 2 or len(set(arms)) != n_arms:
        raise ValueError("arms must be two or more distinct names")
    if block_size % n_arms != 0:
        raise ValueError(f"block_size {block_size} must be a multiple of the number of arms {n_arms}")
    if units[id_col].duplicated().any():
        raise ValueError(f"{id_col} contains duplicates")
    if arm_col in units.columns:
        raise ValueError(f"{arm_col!r} already exists in the input")
    strata_cols = tuple(strata_cols)
    for col in strata_cols:
        if col not in units.columns:
            raise ValueError(f"stratum column {col!r} not found")
        if units[col].isna().any():
            raise ValueError(f"stratum column {col!r} has missing values")

    out = units.sort_values(id_col, kind="stable").reset_index(drop=True)
    arm_idx = np.zeros(len(out), dtype=int)
    strata_log: list[dict[str, Any]] = []

    groups = out.groupby(list(strata_cols), sort=True).indices if strata_cols else {(): np.arange(len(out))}
    for label, rows in groups.items():
        label_tuple = label if isinstance(label, tuple) else (label,)
        if not strata_cols:
            label_tuple = ()
        key = _stratum_key(label_tuple)
        stream = [int(seed), int(_sha256(key)[:12], 16)]
        rng = np.random.default_rng(stream)
        arm_idx[rows] = _block_sequence(len(rows), n_arms, block_size, rng)
        counts = {a: int((arm_idx[rows] == k).sum()) for k, a in enumerate(arms)}
        strata_log.append(
            {
                "stratum": dict(zip(strata_cols, (str(v) for v in label_tuple))),
                "n": int(len(rows)),
                "counts": counts,
            }
        )

    out[arm_col] = pd.Categorical([arms[k] for k in arm_idx], categories=list(arms))
    audit = {
        "tool": "nudge-lab",
        "version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(seed),
        "arms": list(arms),
        "scheme": "permuted blocks within strata",
        "block_size": int(block_size),
        "strata_cols": list(strata_cols),
        "n_units": int(len(out)),
        "unit_ids_sha256": _sha256("\n".join(sorted(out[id_col].astype(str)))),
        "strata": strata_log,
        "assignment_sha256": _assignment_digest(out[id_col], out[arm_col]),
    }
    return out, audit


def verify_audit(
    assigned: pd.DataFrame,
    audit: dict[str, Any],
    id_col: str = "student_id",
    arm_col: str = "arm",
) -> bool:
    """Check that an assignment table matches the hash stored in its audit log."""
    return _assignment_digest(assigned[id_col], assigned[arm_col]) == audit["assignment_sha256"]


def write_audit_log(audit: dict[str, Any], path: str | Path) -> None:
    """Write the audit log as indented JSON."""
    Path(path).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def balance_table(
    df: pd.DataFrame,
    covariates: Sequence[str],
    control: str,
    treatment: str,
    arm_col: str = "arm",
) -> pd.DataFrame:
    """Standardized mean differences between arms for baseline covariates.

    Categorical covariates get one row per level. Values near zero mean the arms look
    alike on that covariate. A common rule of thumb flags absolute values above 0.1.
    """
    is_t = df[arm_col] == treatment
    is_c = df[arm_col] == control
    rows = []
    for col in covariates:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            indicators = {col: s.astype(float)}
        else:
            indicators = {f"{col}={lvl}": (s == lvl).astype(float) for lvl in sorted(s.unique(), key=str)}
        for name, x in indicators.items():
            m1, m0 = x[is_t].mean(), x[is_c].mean()
            pooled = np.sqrt((x[is_t].var(ddof=1) + x[is_c].var(ddof=1)) / 2)
            smd = 0.0 if pooled == 0 else (m1 - m0) / pooled
            rows.append({"covariate": name, "mean_control": m0, "mean_treatment": m1, "smd": smd})
    return pd.DataFrame(rows)
