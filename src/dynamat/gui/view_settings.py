"""
Persisted View-menu preferences: window geometry and UI scale.

Role
----
Backs the ``View`` menu with a small ``QSettings``-based store so the
window mode (windowed / maximized / full screen), its size and position,
and the UI scale factor survive a restart.

The scale is applied through Qt's ``QT_SCALE_FACTOR`` environment
variable rather than by resizing fonts.  That is the same lever Windows
pulls automatically from the system DPI setting — it scales fonts,
paddings, icons and widget metrics together, so the layout stays
proportional.  X11 sessions frequently report a flat 96 DPI regardless
of the panel's real pixel density, which is why the same build reads
comfortably on Windows and too small on Linux.  Because Qt samples the
variable once, when ``QApplication`` is constructed, a scale change only
takes effect on the next launch (see :func:`apply_ui_scale_env`).

The factor multiplies the system's own display scaling rather than
replacing it, which is what the presets below 1.0 are for: a laptop
panel at 150 % Windows scaling leaves Qt about 1280x750 logical px, too
little for the analysis wizards, and 75 % here (1.125 overall) gives
DynaMat back about 1700x1000 without changing Windows for every other
application.  The scale is one value for every screen, so a docked
external monitor gets the same factor.

An explicit ``QT_SCALE_FACTOR`` already present in the environment always
wins — a user who scales the whole desktop session from their shell
profile should not have the app second-guess them.

Settings live in the platform's standard location
(``~/.config/UTEP Dynamic Materials Laboratory/DynaMat Platform.conf`` on
Linux).  Setting ``DYNAMAT_SETTINGS_PATH`` redirects them to an INI file
at that path instead, which is how the test suite keeps a run from
touching the developer's real preferences.

Related Modules
---------------
- :mod:`dynamat.gui.app` — applies the scale before ``QApplication`` is
  constructed and re-execs the process on an in-app restart
- :mod:`dynamat.gui.main_window` — owns the ``View`` menu and saves the
  geometry on close
"""

from __future__ import annotations

import logging
import os
from typing import MutableMapping

from PyQt6.QtCore import QByteArray, QSettings

logger = logging.getLogger(__name__)

# True once this process exported QT_SCALE_FACTOR itself (as opposed to
# inheriting one).  Only consulted by :func:`child_environment`, which has
# to strip our own value before re-exec so the replacement process reads
# the *new* saved scale instead of inheriting the old one.
_managed_scale_env = False

# Application identity.  Shared with DynaMatApp so the QSettings written
# here and the ones Qt would derive from the application object resolve
# to the same file.
ORGANIZATION_NAME = "UTEP Dynamic Materials Laboratory"
ORGANIZATION_DOMAIN = "dynamat.utep.edu"
APPLICATION_NAME = "DynaMat Platform"

_GEOMETRY_KEY = "view/geometry"
_SCALE_KEY = "view/ui_scale"

_SETTINGS_PATH_ENV = "DYNAMAT_SETTINGS_PATH"
_SCALE_ENV = "QT_SCALE_FACTOR"

#: Scale factors offered in the View ▸ UI Scale submenu.  Those below 1.0
#: shrink the app under a high system scaling (a laptop panel at 150 %).
UI_SCALE_CHOICES = (0.75, 0.85, 0.9, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
DEFAULT_UI_SCALE = 1.0

# Below ~0.75 the fixed pixel paddings in ``resources/styles.qss`` start
# clipping their labels; above 3.0 a 1080p panel cannot hold the window's
# minimum size.  Both ends are guard rails, not preferences.
MIN_UI_SCALE = 0.75
MAX_UI_SCALE = 3.0

# Floating-point scales come back from QSettings as strings; compare with
# a tolerance rather than ``==`` when deciding "is this the default".
_SCALE_EPS = 1e-6


def settings() -> QSettings:
    """
    Open the application's settings store.

    Returns
    -------
    QSettings
        An INI-format store at ``DYNAMAT_SETTINGS_PATH`` when that
        variable is set, otherwise the platform-native store keyed by
        :data:`ORGANIZATION_NAME` / :data:`APPLICATION_NAME`.

    Notes
    -----
    Safe to call before ``QApplication`` exists — the organisation and
    application names are passed explicitly rather than read off the
    application object.
    """
    override = os.environ.get(_SETTINGS_PATH_ENV)
    if override:
        return QSettings(override, QSettings.Format.IniFormat)
    return QSettings(ORGANIZATION_NAME, APPLICATION_NAME)


def clamp_ui_scale(scale: float) -> float:
    """
    Clamp ``scale`` into the supported range.

    Parameters
    ----------
    scale : float
        Requested scale factor.

    Returns
    -------
    float
        ``scale`` bounded by :data:`MIN_UI_SCALE` / :data:`MAX_UI_SCALE`
        and rounded to four decimals so round-tripping through the
        settings file is stable.
    """
    return round(min(max(float(scale), MIN_UI_SCALE), MAX_UI_SCALE), 4)


def load_ui_scale() -> float:
    """
    Read the saved UI scale factor.

    Returns
    -------
    float
        The stored scale, or :data:`DEFAULT_UI_SCALE` when nothing is
        stored or the stored value is unreadable.
    """
    raw = settings().value(_SCALE_KEY, DEFAULT_UI_SCALE)
    try:
        return clamp_ui_scale(float(raw))
    except (TypeError, ValueError):
        logger.warning("Ignoring unreadable %s setting: %r", _SCALE_KEY, raw)
        return DEFAULT_UI_SCALE


def save_ui_scale(scale: float) -> float:
    """
    Persist a UI scale factor.

    Parameters
    ----------
    scale : float
        Requested scale factor; clamped before writing.

    Returns
    -------
    float
        The value actually written.
    """
    value = clamp_ui_scale(scale)
    store = settings()
    store.setValue(_SCALE_KEY, value)
    store.sync()
    logger.info("UI scale saved: %g (applies on next launch)", value)
    return value


def apply_ui_scale_env(
    environ: MutableMapping[str, str] | None = None,
) -> float | None:
    """
    Export the saved UI scale as ``QT_SCALE_FACTOR``.

    Must run *before* ``QApplication`` is constructed — Qt reads the
    variable once, during application setup, and ignores later changes.

    Parameters
    ----------
    environ : MutableMapping[str, str], optional
        Environment to mutate; defaults to :data:`os.environ`.

    Returns
    -------
    float or None
        The scale that was exported, or ``None`` when nothing was set —
        either the saved scale is 1.0 (Qt's own DPI detection is left
        alone) or ``QT_SCALE_FACTOR`` was already set externally.
    """
    global _managed_scale_env

    env = os.environ if environ is None else environ

    if env.get(_SCALE_ENV):
        logger.info(
            "%s already set to %r in the environment; leaving the saved "
            "UI scale unapplied.", _SCALE_ENV, env[_SCALE_ENV],
        )
        return None

    scale = load_ui_scale()
    if abs(scale - DEFAULT_UI_SCALE) < _SCALE_EPS:
        return None

    env[_SCALE_ENV] = f"{scale:g}"
    _managed_scale_env = True
    logger.info("Applied saved UI scale %g via %s", scale, _SCALE_ENV)
    return scale


def child_environment(
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """
    Build the environment for a relaunched DynaMat process.

    A re-exec inherits the parent's environment, which would hand the
    child the *old* ``QT_SCALE_FACTOR`` this process exported and defeat
    the restart entirely — :func:`apply_ui_scale_env` treats a
    pre-existing value as a user override and leaves it alone.  Strip it
    so the child re-reads the saved scale.  A value that was already in
    the environment when this process started is a genuine user override
    and is passed through untouched.

    Parameters
    ----------
    environ : MutableMapping[str, str], optional
        Environment to copy; defaults to :data:`os.environ`.

    Returns
    -------
    dict[str, str]
        A copy suitable for ``os.execve``.
    """
    env = dict(os.environ if environ is None else environ)
    if _managed_scale_env:
        env.pop(_SCALE_ENV, None)
    return env


def load_geometry() -> QByteArray | None:
    """
    Read the saved main-window geometry blob.

    Returns
    -------
    QByteArray or None
        The opaque payload previously produced by
        ``QMainWindow.saveGeometry``, or ``None`` when nothing usable is
        stored.  Feed it to ``restoreGeometry``, which also restores the
        maximized / full-screen state.
    """
    value = settings().value(_GEOMETRY_KEY)
    if isinstance(value, QByteArray) and not value.isEmpty():
        return value
    return None


def save_geometry(geometry: QByteArray) -> None:
    """
    Persist a main-window geometry blob.

    Parameters
    ----------
    geometry : QByteArray
        The payload from ``QMainWindow.saveGeometry``.
    """
    store = settings()
    store.setValue(_GEOMETRY_KEY, geometry)
    store.sync()
