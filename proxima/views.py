"""Materialized bridge-function views (paper Section VII).

Nuisance and bridge functions depend only on ``(strategy, role-assignment,
modality-provenance)`` and a content hash of the underlying relation -- not on
the particular contrast. A new estimand that shares a proxy assignment (a
different dose contrast in the same cohort, or a subgroup query) reuses the
materialized bridge and pays only the final aggregation.

This is an **efficiency-only** layer: by design it never changes an answer,
only its cost (paper Section VIII-E ablation: removing it leaves every validity
metric bit-for-bit identical and costs only a slowdown). View invalidation
follows provenance: an update to a source modality dirties exactly the views
whose key references it.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from .bridge import OutcomeBridge, fit_outcome_bridge


def _content_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        h.update(a.shape.__repr__().encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


@dataclass
class ViewKey:
    strategy: str
    roles: Tuple[Tuple[str, Tuple[str, ...]], ...]   # sorted role assignment
    provenance: Tuple[str, ...]                       # source modalities referenced
    content_hash: str

    def __hash__(self):
        return hash((self.strategy, self.roles, self.provenance, self.content_hash))


@dataclass
class ViewStore:
    """In-memory store of materialized bridge/nuisance views with
    provenance-keyed invalidation and reuse accounting."""

    _store: Dict[ViewKey, OutcomeBridge] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    solves: int = 0

    def _key(self, data, strategy: str, roles: Dict[str, Tuple[str, ...]],
             provenance: Iterable[str]) -> ViewKey:
        roles_t = tuple(sorted((r, tuple(v)) for r, v in roles.items()))
        ch = _content_hash(data.Z, data.W, data.A, data.X, data.Y)
        return ViewKey(strategy, roles_t, tuple(sorted(provenance)), ch)

    def get_or_fit(
        self, data, strategy: str, roles: Dict[str, Tuple[str, ...]],
        provenance: Iterable[str], *, degree: int = 1
    ) -> Tuple[OutcomeBridge, bool]:
        """Return (bridge, was_cache_hit). Fits and materializes on miss."""
        key = self._key(data, strategy, roles, provenance)
        if key in self._store:
            self.hits += 1
            return self._store[key], True
        self.misses += 1
        self.solves += 1
        bridge = fit_outcome_bridge(data, degree=degree)
        self._store[key] = bridge
        return bridge, False

    def invalidate_modality(self, modality: str) -> int:
        """Dirty exactly the views whose provenance references ``modality``.
        Returns the number of views invalidated."""
        to_drop = [k for k in self._store if modality in k.provenance]
        for k in to_drop:
            del self._store[k]
        return len(to_drop)

    @property
    def n_views(self) -> int:
        return len(self._store)

    def reset_counters(self):
        self.hits = self.misses = self.solves = 0
