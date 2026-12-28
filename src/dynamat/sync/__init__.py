"""
In-app git synchronization for the syncable user-data tree.

Role
----
Exposes :class:`SyncManager` — the Qt-free, fail-soft git-orchestration
core that keeps the local ``dynamat-data`` tree in step with the Gitea
hub (pull on launch, commit + push on save/exit) without exposing git to
the user.  See :mod:`dynamat.sync.manager` for the full contract and
:mod:`dynamat.config` for the repository-root / export-control boundary
it operates within.

Related Modules
---------------
- :mod:`dynamat.sync.manager` — :class:`SyncManager` and the full contract
- :mod:`dynamat.sync.reconcile` — specimen-ID reconciliation, the rename
  engine for specimens and calibration runs, and the search for the
  records that name a renamed ID (:func:`find_referrers`)
- :mod:`dynamat.sync.specimen_ids` — the specimen-ID allocator (next
  free ``DYNML-{code}-{NNNN}``)
- :mod:`dynamat.config` — the repository-root / export-control boundary
- :mod:`dynamat.gui.sync_ui` — the status indicator and background driver
"""

from __future__ import annotations

from .manager import SyncManager, SyncReport, SyncStatus
from .reconcile import (
    BundleComparison,
    Verdict,
    classify,
    find_referrers,
    referrer_roots,
    rename_calibration_run,
    rename_specimen,
    rewrite_referrers,
    union_into,
)
from .specimen_ids import (
    format_specimen_id,
    next_free_specimen_id,
    next_specimen_sequence,
)

__all__ = [
    "SyncManager",
    "SyncReport",
    "SyncStatus",
    "BundleComparison",
    "Verdict",
    "classify",
    "find_referrers",
    "referrer_roots",
    "rename_calibration_run",
    "rename_specimen",
    "rewrite_referrers",
    "union_into",
    "format_specimen_id",
    "next_free_specimen_id",
    "next_specimen_sequence",
]
