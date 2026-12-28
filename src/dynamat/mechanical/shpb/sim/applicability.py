"""
Check an SHPB simulation's boundary signal against its card's ranges.

Role
----
The deck is driven by the specimen's deformation velocity
(:mod:`.ic`: the processed file's ``deformation_velocity`` on the loading
face, the back face fixed); its card was trained on strain rate.  So the
strain rate the deck imposes is worked out from that signal
(:func:`kinematic_history`): the specimen's length ``L(t) = L0 - int v dt``,
its true strain ``ln(L0 / L)`` and its true strain rate ``v / L``.  A
constant velocity set by hand gives its rate the same way.  With the T* of
the same processed file, read as the calibration loader reads it, they are
checked against the card's ranges by the Shot Predictor's rule
(:func:`~dynamat.mechanical.shpb.planning.shot.history_warnings`: the
loader's loading window while the specimen flows, the tolerance of
:mod:`dynamat.models.calibration.io.applicability`).  The result only
warns: it is a readiness warning in the FEA Batch Runner and a ``$``
comment at the head of the deck.

Ontology Terms
--------------
- ``dyn:hasResponseEndIndex`` — the response end the signal is cut at, as
  :func:`~.ic.read_incident_velocity` cuts it.
- ``dyn:hasMeltingPoint`` — the material's, for T*, with the loader's
  room temperature (``CalibrationExperimentLoader.DEFAULT_T_ROOM``).

Related Modules
---------------
- :mod:`.ic` — the boundary signal itself.
- :mod:`.resolver` — runs the check with the active card's ranges.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` — the window
  and T* the card's ranges were measured in.

Public API
----------
- :func:`kinematic_history`
- :func:`boundary_warnings`
- :func:`deck_comment`
"""
from __future__ import annotations

import logging
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .ic import IC_COLUMNS

if TYPE_CHECKING:
    from dynamat.models.calibration.io.applicability import ApplicabilityRanges
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

#: The processed file's time and deformation-velocity columns, the deck's curve.
_TIME_COLUMN, _VELOCITY_COLUMN = IC_COLUMNS
#: Specimen stress in the processed file: it only places the loading
#: window, as it does for the calibration loader.
_STRESS_COLUMN = "true_stress_1w"
#: Units of the processed file's time column and of a specimen's height.
_TIME_UNIT, _HEIGHT_UNIT = "unit:MilliSEC", "unit:MilliM"
#: Text width of a deck comment line: with its ``$`` and a space it fills
#: the 80 characters of a keyword file's line.
_COMMENT_WIDTH = 78


def kinematic_history(
    time_s: np.ndarray, velocity: np.ndarray, height: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    True strain and true strain rate a compression velocity imposes on a specimen.

    The back face is fixed, so the specimen shortens by the integral of the
    velocity: ``L(t) = L0 - int |v| dt``, strain ``ln(L0 / L)``, rate
    ``|v| / L``.

    Parameters
    ----------
    time_s : numpy.ndarray
        Seconds, increasing.
    velocity : numpy.ndarray
        Compression velocity, m/s (its sign is the deck's business).
    height : float
        Original height ``L0``, m.

    Returns
    -------
    tuple of numpy.ndarray
        ``(strain, strain_rate)``, the rate in 1/s; ``NaN`` from where the
        specimen would have no length left.
    """
    time_s = np.asarray(time_s, dtype=np.float64)
    speed = np.abs(np.asarray(velocity, dtype=np.float64))
    length = height - cumulative_trapezoid(speed, time_s, initial=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = length > 0.0
        strain = np.where(valid, np.log(height / length), np.nan)
        rate = np.where(valid, speed / length, np.nan)
    return strain, rate


def boundary_warnings(
    om: "OntologyManager",
    ranges: "ApplicabilityRanges | None",
    processed_csv: str | Path,
    height_mm: float | None,
    material_uri: str,
) -> tuple[str, ...]:
    """
    Where the boundary signal of a simulation leaves its card's ranges.

    Parameters
    ----------
    om : OntologyManager
        Units and the material's melting point.
    ranges : ApplicabilityRanges or None
        The active card's ranges; ``None`` or empty checks nothing.
    processed_csv : str or Path
        The processed file the deck's velocity curve is read from.
    height_mm : float or None
        The specimen's original height; ``None`` checks nothing (the rate
        cannot be worked out).
    material_uri : str
        The specimen's material, for T* (its melting point; without one T*
        is left unchecked).

    Returns
    -------
    tuple of str
        Sentences for the user, one per quantity out of range; empty when
        in range or when the file cannot be read (logged).
    """
    if not ranges or height_mm is None:
        return ()
    import pandas as pd

    from dynamat.mechanical.shpb.io import response_end as RE
    from dynamat.mechanical.shpb.planning.catalog import read_si
    from dynamat.mechanical.shpb.planning.shot import history_warnings
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationExperimentLoader as Loader,
    )

    path = Path(processed_csv)
    columns = (_TIME_COLUMN, _VELOCITY_COLUMN, _STRESS_COLUMN, Loader.ATR_COL)
    try:
        frame = pd.read_csv(path, usecols=lambda name: name in columns)
        frame = RE.cut_frame(frame, RE.response_end_for_processed(path))
        frame = frame.dropna(subset=[_TIME_COLUMN, _VELOCITY_COLUMN, _STRESS_COLUMN])
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Could not check %s against the card's ranges: %s", path.name, exc)
        return ()
    if frame.empty:
        return ()

    convert = om.domain_queries.convert_value_to_si
    time_s = frame[_TIME_COLUMN].to_numpy(dtype=np.float64) * convert(1.0, _TIME_UNIT)
    strain, rate = kinematic_history(
        time_s, frame[_VELOCITY_COLUMN].to_numpy(dtype=np.float64),
        convert(height_mm, _HEIGHT_UNIT))

    tstar = None
    if Loader.ATR_COL in frame:
        melting_point = read_si(om, material_uri, "hasMeltingPoint")["hasMeltingPoint"]
        if melting_point is None:
            logger.debug("T* of %s left unchecked: %s has no melting point",
                         path.name, material_uri)
        else:
            tstar = Loader.homologous_temperature_rise(
                frame[Loader.ATR_COL].to_numpy(dtype=np.float64),
                melting_point, Loader.DEFAULT_T_ROOM)
    return history_warnings(
        ranges, time_s, frame[_STRESS_COLUMN].to_numpy(dtype=np.float64), strain, rate, tstar)


def deck_comment(
    card_name: str | None,
    card_uri: str | None,
    ranges: "ApplicabilityRanges | None",
    warnings: tuple[str, ...] = (),
) -> str | None:
    """
    The deck's comment header: which card it holds, its ranges, and where it leaves them.

    Parameters
    ----------
    card_name, card_uri : str or None
        The active card's run name and URI.
    ranges : ApplicabilityRanges or None
        The ranges it applies over.
    warnings : tuple of str
        :func:`boundary_warnings` for this deck's signal.

    Returns
    -------
    str or None
        Lines for ``Deck.comment_header`` (the deck puts a ``$`` before
        each), none past 80 characters with it but a long URI; ``None``
        without a card.
    """
    if not (card_name or card_uri):
        return None

    def wrapped(text: str, indent: str = "") -> list[str]:
        return textwrap.wrap(text, _COMMENT_WIDTH, initial_indent=indent,
                             subsequent_indent=indent + "  ", break_on_hyphens=False)

    lines = wrapped(f"Material card: {card_name or card_uri}")
    if card_name and card_uri:
        lines.append(f"  {card_uri}")  # a URI is not broken
    lines += wrapped(
        f"Trained over: {ranges.describe()}" if ranges
        else "Trained over: the card states no applicability ranges")
    if warnings:
        lines.append("Outside the card's ranges:")
        for warning in warnings:
            lines += wrapped(warning, "  ")
    elif ranges:
        lines.append("The loading signal stays within them.")
    return "\n".join(f" {line}" for line in lines)
