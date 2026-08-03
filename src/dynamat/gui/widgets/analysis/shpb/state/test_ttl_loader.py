"""
Compatibility re-export — :class:`TestTTLLoader` moved to the ``mechanical`` layer.

The SHPB TTL→params parser now lives in
:mod:`dynamat.mechanical.shpb.io.ttl_loader` so the wizard's re-analysis path
and a headless regenerator share **one** implementation.  The parser never
imported Qt, so the move was a relocation, not a rewrite.

This module exists only so imports written against the old path keep working.
Import from the canonical location instead::

    from dynamat.mechanical.shpb.io import TestTTLLoader

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` — the parser itself, plus the
  :class:`SHPBStateLike` protocol describing the fields it populates
"""

from ......mechanical.shpb.io.ttl_loader import SHPBStateLike, TestTTLLoader

__all__ = ["TestTTLLoader", "SHPBStateLike"]
