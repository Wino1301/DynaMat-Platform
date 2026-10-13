"""
Compatibility alias: ``condition_evaluator`` moved to :mod:`dynamat.ontology.rules.condition_evaluator`.

The Qt-free rule engines live in the ontology layer so the save gate
and the headless save service import them without reaching into the
GUI package.  This module exists only so imports written against the
old path keep working; import from the canonical location instead::

    from dynamat.ontology.rules import condition_evaluator

The alias replaces itself in :data:`sys.modules` with the canonical
module, so both paths name one module object: a ``monkeypatch`` through
either path reaches the code that runs, and private names resolve too.

Related Modules
---------------
- :mod:`dynamat.ontology.rules.condition_evaluator` -- the module itself
"""

from __future__ import annotations

import sys

from dynamat.ontology.rules import condition_evaluator as _canonical

sys.modules[__name__] = _canonical
