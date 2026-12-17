"""Strategy version registry with rollback.

Statuses: candidate -> approved | rejected ; approved -> active ; active -> retired.
Only one version is active. Activation of a version validated on synthetic
data is refused unless ``research_only=True`` (it can then drive research
backtests, never paper/live trading). Every status change carries a reason.
"""
from __future__ import annotations

import time

from qts.core.config import StrategyParams
from qts.storage.db import TradeStore


class RegistryError(RuntimeError):
    pass


class StrategyRegistry:
    def __init__(self, store: TradeStore) -> None:
        self.store = store

    def register(self, params: StrategyParams, parent: str | None, status: str, validation: dict | None,
                 reason: str) -> str:
        vid = params.version_id()
        self.store.save_version(vid, parent, status, int(time.time() * 1000), params.to_dict(), validation, reason)
        return vid

    def get(self, version_id: str) -> dict:
        for v in self.store.versions():
            if v["version_id"] == version_id:
                return v
        raise RegistryError(f"unknown version {version_id}")

    def params(self, version_id: str) -> StrategyParams:
        return StrategyParams.from_dict(self.get(version_id)["params"])

    def active(self) -> dict | None:
        act = [v for v in self.store.versions() if v["status"] in ("active", "active_research")]
        return act[-1] if act else None

    def activate(self, version_id: str, reason: str, research_only: bool = False) -> None:
        v = self.get(version_id)
        synthetic = bool(v["validation"] and v["validation"].get("synthetic"))
        if synthetic and not research_only:
            raise RegistryError("version validated on synthetic data cannot be activated for trading")
        if v["status"] not in ("approved", "retired", "active", "active_research") and not research_only:
            raise RegistryError(f"version {version_id} has status {v['status']}; only approved versions can go live")
        cur = self.active()
        if cur and cur["version_id"] != version_id:
            self.store.set_status(cur["version_id"], "retired", f"replaced by {version_id}: {reason}")
        self.store.set_status(version_id, "active_research" if research_only else "active", reason)

    def rollback(self, version_id: str, reason: str) -> None:
        """Re-activate any earlier version (e.g. after live degradation)."""
        v = self.get(version_id)
        research = bool(v["validation"] and v["validation"].get("synthetic"))
        self.activate(version_id, f"ROLLBACK: {reason}", research_only=research)

    def history(self) -> list[dict]:
        return [{k: v[k] for k in ("version_id", "parent_id", "status", "created_ts", "reason")}
                for v in self.store.versions()]
