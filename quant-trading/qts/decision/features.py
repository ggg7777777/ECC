"""Feature assembly: one matrix from all engines, with de-duplication.

* Continuous columns are standardised with training-set statistics and
  clipped to ±5 (robust to news spikes).
* Categorical columns (regime, vol_state, session) are one-hot encoded.
* Near-constant columns are dropped.
* Redundancy control: greedy correlation pruning — a column whose |ρ| with
  an already-kept column exceeds ``corr_drop`` on the training set is
  dropped, so two encodings of the same information (e.g. ``bias`` and
  ``structure``, or two distance measures) do not enter the model twice.
All statistics are fitted on the training slice only (no leakage).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qts.core.types import FeatureBlock

CATEGORY_SIZES = {"regime": 8, "vol_state": 3, "session": 6}
# raw columns kept out of the model (identifiers / display-only)
EXCLUDE = {"hour_utc"}


@dataclass
class FeatureSet:
    blocks: dict[str, FeatureBlock]
    raw: np.ndarray            # (n, m) raw numeric matrix incl. one-hot
    names: list[str]

    def context(self, t: int) -> dict[str, float]:
        """Raw decision-time values for logging and pattern discovery."""
        out: dict[str, float] = {}
        for blk in self.blocks.values():
            for k, v in blk.columns.items():
                out[f"{blk.engine}.{k}"] = float(v[t])
        return out


def build_feature_set(blocks: list[FeatureBlock]) -> FeatureSet:
    cols, names = [], []
    for blk in blocks:
        for k, v in blk.columns.items():
            if k in EXCLUDE:
                continue
            if k in blk.categorical:
                size = CATEGORY_SIZES.get(k, int(np.nanmax(v)) + 1)
                codes = np.clip(np.nan_to_num(v).astype(int), 0, size - 1)
                for c in range(size):
                    cols.append((codes == c).astype(float))
                    names.append(f"{blk.engine}.{k}={c}")
            else:
                cols.append(np.nan_to_num(np.asarray(v, float), nan=0.0, posinf=0.0, neginf=0.0))
                names.append(f"{blk.engine}.{k}")
    return FeatureSet({b.engine: b for b in blocks}, np.column_stack(cols), names)


@dataclass
class FeatureTransform:
    keep: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    dropped_corr: list[tuple[str, str, float]] = field(default_factory=list)

    def fit(self, X: np.ndarray, names: list[str], corr_drop: float) -> "FeatureTransform":
        std = X.std(axis=0)
        order = np.nonzero(std > 1e-9)[0]  # original engine order: stable and interpretable
        C = np.corrcoef(X[:, order], rowvar=False) if len(order) > 1 else np.ones((1, 1))
        kept_pos: list[int] = []
        self.dropped_corr = []
        for i in range(len(order)):
            clash = [j for j in kept_pos if abs(C[i, j]) > corr_drop]
            if clash:
                j = clash[0]
                self.dropped_corr.append((names[order[i]], names[order[j]], float(C[i, j])))
                continue
            kept_pos.append(i)
        self.keep = order[kept_pos].astype(int)
        self.mean = X[:, self.keep].mean(axis=0)
        self.std = X[:, self.keep].std(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X[..., self.keep] - self.mean) / self.std, -5, 5)
