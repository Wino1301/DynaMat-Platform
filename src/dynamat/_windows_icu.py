"""
Let pip's PyQt6 load inside a conda environment on Windows.

Role
----
The ``PyQt6-Qt6`` wheels from Qt 6.12 on link ``Qt6Core.dll`` against the
ICU library that ships with Windows, ``System32\\icuuc.dll``.  A conda
environment usually holds a second ``icuuc.dll`` in ``Library\\bin``
(conda-forge's ICU, pulled in by matplotlib's harfbuzz and by MKL's
libxml2), and conda's Python searches that folder before ``System32``.  Qt
then gets conda's ICU, whose functions carry a version suffix
(``ucnv_open_79`` for ``ucnv_open``), and every PyQt6 import fails with
"DLL load failed while importing QtCore: The specified procedure could not
be found".

:func:`prefer_system_icu` loads Windows' ``icuuc.dll`` first.  Windows
resolves a later request for a DLL by its base name to the module already
loaded, so Qt gets the copy it was built against.  Conda's own libraries
are unaffected: they import ICU by its versioned name (``icuuc79.dll``),
never ``icuuc.dll``.

:mod:`dynamat.cli` and :mod:`dynamat.gui` call it on import, ahead of
every PyQt6 import the platform makes.  Not the package init: that runs
before the launch-time code update, and :mod:`dynamat.__main__` keeps
everything but the updater off that path so a bad update can still repair
itself.  A process that imports PyQt6 before either module (a notebook
running ``%matplotlib qt`` first, pytest-qt) is not covered.

Related Modules
---------------
- :mod:`dynamat.cli` -- calls it before the GUI probe and ``--info``;
  reports a PyQt6 that still does not load
- :mod:`dynamat.gui` -- calls it before any GUI module imports PyQt6
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

#: The ICU library Qt6Core imports, by the base name Windows matches
#: already-loaded modules on.
_ICU_DLL = "icuuc.dll"


def prefer_system_icu() -> bool:
    """
    Load Windows' ICU before a conda environment's copy can shadow it.

    Does nothing off Windows, when Windows has no ICU of its own (before
    Windows 10 1903), or when no environment folder holds an
    ``icuuc.dll`` to shadow it.

    Returns
    -------
    bool
        True when this call loaded Windows' ICU.
    """
    if sys.platform != "win32":
        return False
    shadowed = any(
        Path(prefix, "Library", "bin", _ICU_DLL).exists()
        for prefix in {sys.prefix, sys.base_prefix}
    )
    system_icu = Path(
        os.environ.get("SystemRoot", r"C:\Windows"), "System32", _ICU_DLL,
    )
    if not shadowed or not system_icu.exists():
        return False

    import ctypes

    try:
        ctypes.WinDLL(str(system_icu))
    except OSError as exc:
        logger.debug("Could not load %s ahead of Qt: %s", system_icu, exc)
        return False
    return True
