"""
Run mathematical calculations declared on form constraints.

Role
----
Backs ``gui:calculationFunction`` operations on
:class:`gui:Constraint` instances.  Holds a registry of named
calculation functions plus a parallel registry of uncertainty
propagation rules; consumed exclusively by
:class:`DependencyManager` via :meth:`calculate` and
:meth:`calculate_with_uncertainty`.

The engine works in SI throughout — the
:class:`DomainQueries` unit-resolution façade (called from
:meth:`DependencyManager._resolve_calculation_inputs`) converts every
input from its property's storage unit before dispatch, and converts
each result back to the target property's display unit on the way
out.

Ontology Terms
--------------
- ``gui:calculationFunction`` — string literal selecting the
  registered calculation by name.
- ``gui:calculationInputs`` — flat URI or nested-tuple inputs whose
  resolved values land in the kwargs dict received here.
- ``gui:calculationTarget`` — target property URI (resolved by the
  caller; this engine never sees the URI).
- ``qudt:standardUncertainty`` — read by
  :class:`DependencyManager` from
  :class:`QuantityValueWidget` inputs, and by :class:`RuleEvaluator`
  from a stored record's flat and nested measurement inputs, and
  forwarded to :meth:`calculate_with_uncertainty`.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` — live-form
  consumer.
- :mod:`dynamat.gui.dependencies.rule_evaluator` — record-level
  consumer behind the save gate's rule-conformance check; it compares
  a stored derived value and its ``qudt:standardUncertainty`` against
  :meth:`calculate_with_uncertainty`.
- :mod:`dynamat.gui.dependencies.constraint_manager` — parses
  ``gui:calculationFunction`` / ``gui:calculationInputs`` /
  ``gui:calculationTarget`` from TTL.
- :mod:`dynamat.mechanical.shpb.core.pulse_characteristics` — the
  five pulse-formula calc methods delegate to
  :class:`PulseCharacteristics` so the engine and the analysis
  pipeline share one formula source.

Notes
-----
- **Single kwarg-naming convention.**  Every calc method uses
  :func:`_extract_kwarg` with semantic patterns (e.g.,
  ``'Diameter'``, ``'StrikerLength'``).  The helper strips
  underscores before substring-matching, so a single pattern matches
  both shapes the upstream :class:`DependencyManager` produces:
  camelCase URI local names from flat ``gui:calculationInputs``
  entries (``hasOriginalDiameter``) and snake_case param names from
  nested-tuple entries (``striker_length``).  This keeps every calc
  method indifferent to the input shape declared in TTL.
- **Errors swallowed by :meth:`calculate`.**  Both ``calculate`` and
  ``calculate_with_uncertainty`` log and return ``None`` rather than
  raising — the upstream
  :meth:`DependencyManager._action_calculate` already wraps the call
  in its own try/except and forwards failures to the bounded
  ``_recent_errors`` buffer.  Calc methods themselves still ``raise
  ValueError`` on missing or non-positive inputs so failures surface
  with context.
- **Uncertainty propagation is first-order and complete.**  Every
  registered propagator folds in the uncertainty of every input the
  formula uses that carries one; an input without one contributes
  zero.  The five pulse propagators delegate to
  :class:`PulseCharacteristics` (one formula source for values and
  uncertainties, shared with the SHPB equipment page).  Whether an
  input *arrives* with its uncertainty is the caller's business:
  :class:`RuleEvaluator` forwards flat and nested inputs' uncertainties,
  :class:`DependencyManager` forwards flat (widget) inputs only.
"""

from __future__ import annotations

import logging
import math

from dynamat.mechanical.shpb.core import PulseCharacteristics

from ._kwarg_helpers import _extract_kwarg

# Placeholder fed to PulseCharacteristics fields a given calculation does
# not exercise (each pulse formula reads only its required subset).
_PULSE_DUMMY = 1.0


class CalculationEngine:
    """
    Registry of calculation + uncertainty-propagation functions.

    Keyed by the ``gui:calculationFunction`` string literal declared on
    each constraint.  Both registries are populated once in
    :meth:`__init__` and never mutated — adding a new calculation
    requires editing this class plus the constraint TTL that invokes
    it.

    Attributes
    ----------
    logger : logging.Logger
        Module logger; calculation failures land here as ``error`` with
        the function name and kwargs in the message.
    calculation_functions : dict[str, Callable]
        Function-name → bound calc method.  Surfaced by
        :meth:`get_available_calculations` and used by
        :meth:`calculate` for dispatch.
    _uncertainty_propagation : dict[str, Callable]
        Subset of ``calculation_functions`` that have a registered
        uncertainty propagator.  Functions absent from this dict
        return ``(result, None)`` from
        :meth:`calculate_with_uncertainty` (today only the two k-file
        mesh-count estimates, which are exact counts).
    _pulse_attributes : dict[str, str]
        Pulse function name → :class:`PulseCharacteristicsResult`
        attribute; routes the shared :meth:`_unc_pulse` propagator.
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

        # Registry of calculation functions
        self.calculation_functions = {
            # Area calculations
            'circular_area_from_diameter': self._calc_circular_area_from_diameter,
            'rectangular_area': self._calc_rectangular_area,
            'square_area': self._calc_square_area,

            # Pulse characteristics (SI inputs → SI outputs)
            'pulse_duration': self._calc_pulse_duration,
            'pulse_length': self._calc_pulse_length,
            'pulse_speed': self._calc_pulse_speed,
            'pulse_strain_amplitude': self._calc_pulse_strain_amplitude,
            'pulse_stress_amplitude': self._calc_pulse_stress_amplitude,

            # FEA-mesh bbox-upper-bound estimates (SI lengths in metres
            # → dimensionless integer counts).  Pre-run sanity checks
            # for the k-file output path; the realised counts land on
            # each saved bundle's dyn:FEAMeshDescriptor post-Run.
            'estimate_kfile_element_count': self._calc_estimate_kfile_element_count,
            'estimate_kfile_node_count': self._calc_estimate_kfile_node_count,
        }

        # Uncertainty propagation rules (function_name -> propagation method).
        # The five pulse formulas share one propagator that delegates to
        # PulseCharacteristics, the same formula source as their values.
        self._uncertainty_propagation = {
            'circular_area_from_diameter': self._unc_circular_area,
            'rectangular_area': self._unc_rectangular_area,
            'square_area': self._unc_square_area,
            'pulse_duration': self._unc_pulse,
            'pulse_length': self._unc_pulse,
            'pulse_speed': self._unc_pulse,
            'pulse_strain_amplitude': self._unc_pulse,
            'pulse_stress_amplitude': self._unc_pulse,
        }
        # Pulse function -> the PulseCharacteristicsResult attribute it reads.
        self._pulse_attributes = {
            'pulse_duration': 'pulse_duration',
            'pulse_length': 'pulse_length',
            'pulse_speed': 'pulse_speed',
            'pulse_strain_amplitude': 'pulse_strain_amplitude',
            'pulse_stress_amplitude': 'pulse_stress_amplitude',
        }

    def calculate(self, function_name: str, **kwargs) -> float | None:
        """
        Dispatch to a registered calculation and return the result.

        Parameters
        ----------
        function_name : str
            Key into :attr:`calculation_functions`.
        **kwargs
            Forwarded verbatim to the calc method.  See module Notes
            for the kwarg-naming convention.

        Returns
        -------
        float or None
            Calculation result, or ``None`` when the function is
            unknown or the call raised (the exception is logged).
        """
        try:
            if function_name not in self.calculation_functions:
                self.logger.error(f"Unknown calculation function: {function_name}")
                return None

            calc_func = self.calculation_functions[function_name]
            result = calc_func(**kwargs)

            self.logger.debug(f"Calculation {function_name} with {kwargs} = {result}")
            return result

        except Exception as e:
            self.logger.error(f"Calculation failed for {function_name}: {e}")
            return None

    def get_available_calculations(self) -> list[str]:
        """Return every registered calculation function name."""
        return list(self.calculation_functions.keys())

    def calculate_with_uncertainty(
        self, function_name: str,
        input_values: dict[str, float],
        input_uncertainties: dict[str, float],
    ) -> tuple[float | None, float | None]:
        """
        Calculate a value and propagate absolute uncertainty.

        Uses the same calc method as :meth:`calculate` for the value,
        then delegates to a registered propagation function for the
        absolute uncertainty via standard error propagation.

        Parameters
        ----------
        function_name : str
            Registered calculation function name.
        input_values : dict[str, float]
            Param-name → value (same shape :meth:`calculate`
            consumes).
        input_uncertainties : dict[str, float]
            Param-name → absolute uncertainty (keys aligned with
            *input_values*; missing or zero entries are dropped at
            the propagator).

        Returns
        -------
        tuple[float or None, float or None]
            ``(result, absolute_uncertainty)`` — uncertainty is
            ``None`` when no input uncertainties were supplied, when
            none of the supplied ones feeds the formula, or when
            *function_name* has no registered propagator.
        """
        result = self.calculate(function_name, **input_values)
        if result is None:
            return None, None

        if not input_uncertainties:
            return result, None

        prop_fn = self._uncertainty_propagation.get(function_name)
        if prop_fn is None:
            return result, None

        try:
            if function_name in self._pulse_attributes:
                abs_unc = prop_fn(
                    self._pulse_attributes[function_name],
                    input_values, input_uncertainties,
                )
            else:
                abs_unc = prop_fn(result, input_values, input_uncertainties)
            return result, abs_unc
        except Exception as e:
            self.logger.warning(f"Uncertainty propagation failed for {function_name}: {e}")
            return result, None

    # ============================================================================
    # UNCERTAINTY PROPAGATION (return absolute uncertainty)
    # ============================================================================
    # Each propagator's truthy-then-nonzero guards reject missing keys,
    # zero uncertainty, and zero divisor in one expression — division by
    # zero is impossible mathematically, not just inconvenient.

    def _unc_circular_area(self, result: float, values: dict[str, float],
                           uncertainties: dict[str, float]) -> float | None:
        """``A = π(d/2)² ⇒ δA = |A| · 2 · (δd / |d|)``."""
        d = _extract_kwarg(values, 'Diameter')
        d_unc = _extract_kwarg(uncertainties, 'Diameter')
        if d and d_unc and d_unc > 0:
            return abs(result) * 2.0 * (d_unc / abs(d))
        return None

    def _unc_rectangular_area(self, result: float, values: dict[str, float],
                              uncertainties: dict[str, float]) -> float | None:
        """``A = w·t ⇒ δA = |A| · √((δw/w)² + (δt/t)²)``."""
        w = _extract_kwarg(values, 'Width')
        w_unc = _extract_kwarg(uncertainties, 'Width')
        t = _extract_kwarg(values, 'Thickness')
        t_unc = _extract_kwarg(uncertainties, 'Thickness')

        rel_sq = 0.0
        if w and w_unc and w_unc > 0:
            rel_sq += (w_unc / abs(w)) ** 2
        if t and t_unc and t_unc > 0:
            rel_sq += (t_unc / abs(t)) ** 2

        if rel_sq == 0:
            return None
        return abs(result) * math.sqrt(rel_sq)

    def _unc_square_area(self, result: float, values: dict[str, float],
                         uncertainties: dict[str, float]) -> float | None:
        """``A = s² ⇒ δA = |A| · 2 · (δs / |s|)``."""
        s = _extract_kwarg(values, 'Length')
        s_unc = _extract_kwarg(uncertainties, 'Length')
        if s and s_unc and s_unc > 0:
            return abs(result) * 2.0 * (s_unc / abs(s))
        return None

    def _unc_pulse(self, attribute: str, values: dict[str, float],
                   uncertainties: dict[str, float]) -> float | None:
        """Propagate every pulse input's uncertainty through PulseCharacteristics.

        All five pulse formulas (``T = 2L/C``, ``λ = 2L``, ``C``,
        ``ε = V/2C``, ``σ = ρCV/2``) take their uncertainty from
        :meth:`PulseCharacteristics.calculate`, the formula source
        their values already come from: first-order, uncorrelated,
        relative uncertainties summed in quadrature.  Each input that
        carries an uncertainty contributes: the striker length and the
        bar wave speed and density reach a rule as nested inputs (read
        off the bar and material individuals), the striker velocity as
        a flat one.  An input with no uncertainty contributes nothing
        (absent counts as zero), and an input the formula does not use
        never reaches it.

        Parameters
        ----------
        attribute : str
            :class:`PulseCharacteristicsResult` attribute the rule
            computes (``'pulse_duration'``, ...); its ``_unc`` twin is
            returned.
        values : dict[str, float]
            The rule's SI input values (kwarg-pattern matched, see the
            module Notes).
        uncertainties : dict[str, float]
            SI absolute uncertainties keyed like *values*.

        Returns
        -------
        float or None
            Absolute SI uncertainty of the result, or ``None`` when no
            input the formula uses carries one.
        """
        def _unc(*patterns: str) -> float:
            u = _extract_kwarg(uncertainties, *patterns)
            return float(u) if u and u > 0 else 0.0

        striker_length = _extract_kwarg(values, 'StrikerLength')
        bar_wave_speed = _extract_kwarg(values, 'WaveSpeed')
        bar_density = _extract_kwarg(values, 'Density')
        striker_velocity = _extract_kwarg(values, 'StrikerVelocity', 'Velocity')
        result = PulseCharacteristics(
            striker_length=striker_length if striker_length is not None else _PULSE_DUMMY,
            bar_wave_speed=bar_wave_speed if bar_wave_speed is not None else _PULSE_DUMMY,
            bar_density=bar_density if bar_density is not None else _PULSE_DUMMY,
            striker_length_unc=_unc('StrikerLength'),
            bar_wave_speed_unc=_unc('WaveSpeed'),
            bar_density_unc=_unc('Density'),
        ).calculate(
            striker_velocity=striker_velocity if striker_velocity is not None else _PULSE_DUMMY,
            sampling_interval=_PULSE_DUMMY,
            striker_velocity_unc=_unc('StrikerVelocity', 'Velocity'),
        )
        abs_unc = getattr(result, f"{attribute}_unc")
        return abs_unc if abs_unc else None

    # ============================================================================
    # AREA CALCULATIONS
    # ============================================================================

    def _calc_circular_area_from_diameter(self, **kwargs) -> float:
        """``A = π · (d/2)²``.  Reads any kwarg whose key contains ``'Diameter'``."""
        diameter = _extract_kwarg(kwargs, 'Diameter')
        if diameter is None:
            raise ValueError("No diameter value provided in inputs")
        if diameter <= 0:
            raise ValueError("Diameter must be positive")
        radius = diameter / 2.0
        return math.pi * radius * radius

    def _calc_rectangular_area(self, **kwargs) -> float:
        """``A = width · thickness`` (``Length`` accepted as fallback for thickness)."""
        width = _extract_kwarg(kwargs, 'Width')
        thickness = _extract_kwarg(kwargs, 'Thickness')
        if thickness is None:
            thickness = _extract_kwarg(kwargs, 'Length')

        if width is None or thickness is None:
            raise ValueError(
                "Need both width and thickness (or length) values for "
                "rectangular area calculation"
            )
        if width <= 0 or thickness <= 0:
            raise ValueError("Width and thickness must be positive")
        return width * thickness

    def _calc_square_area(self, **kwargs) -> float:
        """``A = side²``.  Reads any kwarg whose key contains ``'Length'``."""
        side = _extract_kwarg(kwargs, 'Length')
        if side is None:
            raise ValueError("No side/length value provided in inputs")
        if side <= 0:
            raise ValueError("Side length must be positive")
        return side * side

    # ============================================================================
    # PULSE CHARACTERISTICS (SI in → SI out)
    # ============================================================================
    # These methods delegate to PulseCharacteristics for consistent formulas.

    def _compute_pulse(
        self, *,
        striker_length: float | None = None,
        bar_wave_speed: float | None = None,
        bar_density: float | None = None,
        striker_velocity: float | None = None,
    ) -> PulseCharacteristics:
        """Build a :class:`PulseCharacteristics` and run ``.calculate()``.

        Each public ``_calc_pulse_*`` method extracts the subset of
        inputs its formula needs and asks for one attribute on the
        returned result.  Fields not exercised by a given formula
        receive ``_PULSE_DUMMY``.

        Notes
        -----
        The placeholder pattern depends on
        :class:`PulseCharacteristics` accepting ``1.0`` across every
        parameter without raising.  If upstream validation tightens
        (e.g., enforces physical bounds on density), unrelated pulse
        calls would start failing on dummy values they do not even
        consume.  Keep this contract in mind when editing
        :class:`PulseCharacteristics`; a regression test that runs
        each ``_calc_pulse_*`` with realistic inputs for its required
        fields would catch breakage early.
        """
        return PulseCharacteristics(
            striker_length=striker_length if striker_length is not None else _PULSE_DUMMY,
            bar_wave_speed=bar_wave_speed if bar_wave_speed is not None else _PULSE_DUMMY,
            bar_density=bar_density if bar_density is not None else _PULSE_DUMMY,
        ).calculate(
            striker_velocity=striker_velocity if striker_velocity is not None else _PULSE_DUMMY,
            sampling_interval=_PULSE_DUMMY,
        )

    def _calc_pulse_duration(self, **kwargs) -> float:
        """Pulse duration ``T = 2L / C`` (SI: m, m/s → s)."""
        striker_length = _extract_kwarg(kwargs, 'StrikerLength')
        bar_wave_speed = _extract_kwarg(kwargs, 'WaveSpeed')
        if striker_length is None or bar_wave_speed is None:
            raise ValueError("striker length and bar wave speed required")
        return self._compute_pulse(
            striker_length=striker_length, bar_wave_speed=bar_wave_speed,
        ).pulse_duration

    def _calc_pulse_length(self, **kwargs) -> float:
        """Pulse spatial length ``= 2L`` (SI: m → m)."""
        striker_length = _extract_kwarg(kwargs, 'StrikerLength')
        if striker_length is None:
            raise ValueError("striker length required")
        return self._compute_pulse(striker_length=striker_length).pulse_length

    def _calc_pulse_speed(self, **kwargs) -> float:
        """Pulse speed = bar wave speed C (SI: m/s → m/s)."""
        bar_wave_speed = _extract_kwarg(kwargs, 'WaveSpeed')
        if bar_wave_speed is None:
            raise ValueError("bar wave speed required")
        return self._compute_pulse(bar_wave_speed=bar_wave_speed).pulse_speed

    def _calc_pulse_strain_amplitude(self, **kwargs) -> float:
        """Strain amplitude ``= V / (2C)`` (SI: m/s, m/s → unitless)."""
        bar_wave_speed = _extract_kwarg(kwargs, 'WaveSpeed')
        striker_velocity = _extract_kwarg(kwargs, 'StrikerVelocity', 'Velocity')
        if bar_wave_speed is None or striker_velocity is None:
            raise ValueError("bar wave speed and striker velocity required")
        return self._compute_pulse(
            bar_wave_speed=bar_wave_speed, striker_velocity=striker_velocity,
        ).pulse_strain_amplitude

    def _calc_pulse_stress_amplitude(self, **kwargs) -> float:
        """Stress amplitude ``= ρCV/2`` (SI: kg/m³, m/s, m/s → Pa)."""
        bar_wave_speed = _extract_kwarg(kwargs, 'WaveSpeed')
        bar_density = _extract_kwarg(kwargs, 'Density')
        striker_velocity = _extract_kwarg(kwargs, 'StrikerVelocity', 'Velocity')
        if None in (bar_wave_speed, bar_density, striker_velocity):
            raise ValueError(
                "bar wave speed, bar density, and striker velocity required"
            )
        return self._compute_pulse(
            bar_wave_speed=bar_wave_speed,
            bar_density=bar_density,
            striker_velocity=striker_velocity,
        ).pulse_stress_amplitude

    # ------------------------------------------------------------------
    # FEA-mesh bbox-upper-bound estimates
    # ------------------------------------------------------------------

    @staticmethod
    def _bbox_voxel_dims(**kwargs) -> tuple[int, int, int] | None:
        """Resolve (nx, ny, nz) voxel-count per axis from the kwargs.

        Reads SizeX/Y/Z + VoxelSize via fuzzy kwarg matching (all in
        SI metres after the dependency-manager pre-resolution), then
        rounds each to a positive int.  Returns ``None`` when any
        input is missing or non-positive — the calc engine logs and
        skips on ``None`` return.
        """
        size_x = _extract_kwarg(kwargs, 'SizeX')
        size_y = _extract_kwarg(kwargs, 'SizeY')
        size_z = _extract_kwarg(kwargs, 'SizeZ')
        voxel = _extract_kwarg(kwargs, 'VoxelSize')
        if not all(v and v > 0 for v in (size_x, size_y, size_z, voxel)):
            return None
        # Round up so the estimate is a true upper bound on the count
        # the writer would emit.
        nx = math.ceil(size_x / voxel)
        ny = math.ceil(size_y / voxel)
        nz = math.ceil(size_z / voxel)
        return nx, ny, nz

    def _calc_estimate_kfile_element_count(self, **kwargs) -> float | None:
        """Bbox upper bound on k-file element count = ``nx * ny * nz``.

        One hex element per non-void voxel; a fully filled bbox is the
        upper bound on the realised count.  For a lattice topology the
        actual is typically 30-50% of this (strut) or ~50% (TPMS).
        """
        dims = self._bbox_voxel_dims(**kwargs)
        if dims is None:
            return None
        nx, ny, nz = dims
        return float(nx * ny * nz)

    def _calc_estimate_kfile_node_count(self, **kwargs) -> float | None:
        """Bbox upper bound on k-file node count = ``(nx+1)*(ny+1)*(nz+1)``.

        For a conforming hex mesh of a fully filled bbox, the corner
        lattice has one more node than elements along each axis.  Real
        meshes with voids have fewer nodes; this is a strict upper
        bound.
        """
        dims = self._bbox_voxel_dims(**kwargs)
        if dims is None:
            return None
        nx, ny, nz = dims
        return float((nx + 1) * (ny + 1) * (nz + 1))
