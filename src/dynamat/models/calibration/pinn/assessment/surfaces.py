"""SurfaceGenerator: constitutive surface CSVs for post-processing visualization.

Role
----
Writes four CSV families under ``output_dir/surfaces/`` that span the
trained NN and JC surfaces in the data bounding box (out-of-
distribution synthetic grids):

- ``sigma_vs_eps.csv`` — σ vs ε at fixed reference T* across N rate
  slices (vectorized meshgrid forward pass).  Slices land on a 500 /s
  lattice by default (:func:`binned_rates`) — the same one the MAT_224
  export sweeps, so the tab and the deliverable name the same rates.
- ``sigma_vs_edot.csv`` — σ vs ε̇ at fixed reference T* across N
  strain slices (vectorized meshgrid forward pass).
- ``residual_surface.csv`` — 2D grid of ``σ̂_NN − σ_JC`` at T*=0
  (vectorized meshgrid).
- ``sensitivity.csv`` — ∂σ/∂ε, ∂σ/∂ε̇, ∂σ/∂T* via vectorized
  autograd at fixed (ε̇_geomean, T*_mean) along the strain axis.
- ``surface_domain.json`` — sidecar naming the checkpoint stage these
  CSVs describe and three spans per axis: the network's input ``box``,
  the campaign's ``support``, and their ``supported`` intersection.
  Without it a reader holding only the CSVs cannot say which slices
  were extrapolated, and a run reopened without its dataset would lose
  the distinction silently.

Every σ-valued surface method (``sigma_vs_eps``, ``sigma_vs_edot``,
``residual_surface``) applies the optional elastic cap
``σ = min(E·max(ε, 0), σ_model)`` when an ``elastic_modulus`` was
provided to the constructor.  The cap keeps surface CSVs from
displaying NN over-predictions in the sub-elastic regime.
:meth:`generate_sensitivity` deliberately skips the cap — the cap is
a ``min()`` operator on σ, not on ∂σ.

Per-test in-distribution trajectory predictions were previously
emitted here as ``trajectory_predictions.csv`` and read by Page 8
(Surfaces) of the calibration wizard, but that emission was a
near-replica of :meth:`ModelAssessor._write_residual_csv` (the
``assessment/residuals/<test_id>_residual.csv`` per-test files).
Consolidated 2026-05-18 — Page 8 dropped, Page 6 (Residual Overlay)
remains the sole per-test observed/NN/JC viewer.

Ontology Terms
--------------
None directly — outputs are CSV artifacts referenced as
:class:`dyn:AnalysisFile` instances by downstream RDF writers.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.network` — :class:`SeparableNetwork`.
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` — :class:`ParameterLayer`.
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor` — companion
  per-test fit-quality + JC adequacy assessor.
- :mod:`dynamat.models.calibration.pinn.assessment.uncertainty` — companion
  Hessian-SE assessor.

Public API
----------
- :class:`SurfaceGenerator`
- :class:`EnsembleSurfaceGenerator`
- :func:`binned_rates`
"""

import csv
import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .._elastic import elastic_cap, elastic_cap_array

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.core.parameter_layer import ParameterLayer
    from dynamat.models.calibration.pinn.core.network import SeparableNetwork

logger = logging.getLogger(__name__)


#: Lower clamp on the strain axis used by every grid-building method.
#: ``pow(0, n)`` for non-integer ``n`` is undefined; clamping at a
#: tiny positive value keeps the JC layer's strain-hardening term
#: finite at the bottom of the grid.
_EPS_LOWER_FLOOR: float = 1e-4

#: Rate-slice quantum for ``sigma_vs_eps.csv``, in /s.  The same bin
#: width the MAT_224 export sweeps on, so the surface tab and the
#: tabulated deliverable show the same rates instead of the log-spaced
#: 218 / 471 / 1018 / … the grid used to produce.
_DEFAULT_RATE_STEP: float = 500.0

#: Sidecar filename recording what the CSVs in this folder describe.
_DOMAIN_FILENAME: str = "surface_domain.json"


def binned_rates(
    lo: float, hi: float, step: float = _DEFAULT_RATE_STEP,
) -> list[float]:
    """Rate slices on a ``step`` /s lattice covering ``[lo, hi]``.

    Rounds the low edge **down** and the high edge **up** to the
    lattice, then walks it inclusively — the rule the MAT_224 sweep
    already uses (``forward_predictions_page._on_compute``), lifted
    here so the σ-vs-ε tab and the tabulated deliverable agree on
    which rates exist.

    The rounding is what puts the first and last slice outside the
    data: on the SS316 campaign the sustained span ``[980.5, 3077.0]``
    /s becomes ``500 … 3500`` /s, so both end slices are
    extrapolations and the caller is expected to mark them.

    Parameters
    ----------
    lo, hi : float
        Span to cover, in /s.
    step : float, default 500.0
        Lattice spacing.  Must be positive.

    Returns
    -------
    list[float]
        Ascending rates, floored at ``step`` so the lattice never
        reaches zero (the rate axis is log-scaled).

    Raises
    ------
    ValueError
        If ``step`` is not positive.
    """
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    step = float(step)
    rate_lo = max(math.floor(lo / step) * step, step)
    rate_hi = max(math.ceil(hi / step) * step, rate_lo)
    n = int(round((rate_hi - rate_lo) / step)) + 1
    return [rate_lo + i * step for i in range(n)]


class SurfaceGenerator:
    """Generate constitutive surface CSV files for post-processing.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network in eval mode.
    parameter_layer : ParameterLayer
        Trained JC layer in eval mode.
    output_dir : pathlib.Path or str
        Root output directory; surfaces land under
        ``output_dir/surfaces/``.
    device : str, default "cpu"
        Torch device identifier.
    elastic_modulus : float or None, default None
        Specimen elastic modulus in MPa.  When provided, every output
        surface caps σ at ``E·max(ε, 0)``.
    support : dict[str, tuple[float, float]] or None, default None
        Conditions the campaign actually held, keyed ``"eps"`` /
        ``"rate"`` / ``"tstar"`` — normally
        :meth:`CalibrationDataset.data_support`.  Recorded in the
        sidecar so a consumer can mark the extrapolated part of each
        surface.  ``None`` records the network box alone.
    stage, epoch : str or int or None, default None
        Which checkpoint these surfaces describe.  Recorded so a
        reader can tell a ``best_clean`` folder from a ``final`` one
        without reloading the network.

    Attributes
    ----------
    output_dir : Path
        Resolved ``surfaces/`` subdirectory; created on construction.
    E_mpa : float or None
        Stored elastic modulus.
    support : dict or None
        As passed.
    stage, epoch : str or int or None
        As passed.

    Notes
    -----
    The four grid-based surface generators (``sigma_vs_eps``,
    ``sigma_vs_edot``, ``residual_surface``, ``sensitivity``) build
    flat meshgrid tensors and issue a single forward / backward pass
    — no Python loops over grid points.  ``trajectory_predictions``
    is per-test (driven by the dataset's actual time series) so it
    iterates tests but vectorises within each.

    The sensitivity surface uses pointwise autograd: because both
    :class:`SeparableNetwork` and :class:`ParameterLayer` are
    elementwise-in-batch (no cross-sample coupling), ``grad(sum(σ),
    [eps, edot, Tstar])`` yields the per-point partials in a single
    backward pass per surface — O(2) backward passes total regardless
    of grid size.

    Every generator routes its σ evaluations through four overridable
    hooks — :meth:`_nn_surface`, :meth:`_model_surface`,
    :meth:`_nn_partials`, :meth:`_model_partials` (plus
    :meth:`_normalization_box` for the sidecar) — so a subclass can
    swap *what* is evaluated while grid construction, elastic capping,
    CSV schemas, and the sidecar stay identical.
    :class:`EnsembleSurfaceGenerator` is the one subclass: same files,
    ensemble semantics.
    """

    def __init__(
        self,
        network: "SeparableNetwork",
        parameter_layer: "ParameterLayer",
        output_dir: Path | str,
        device: str = "cpu",
        elastic_modulus: float | None = None,
        support: dict[str, tuple[float, float]] | None = None,
        stage: str | None = None,
        epoch: int | None = None,
    ) -> None:
        self.network = network
        self.parameter_layer = parameter_layer
        self.output_dir = Path(output_dir) / "surfaces"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.E_mpa = elastic_modulus  # MPa or None
        self.support = support
        self.stage = stage
        self.epoch = epoch
        # Analytic-surface column base name keyed on the resolved model
        # (sigma_jc / sigma_za) — the model-aware layer carries it.  The
        # SeriesType sibling (dyn:JCPredictedStress / dyn:ZAPredictedStress)
        # maps it back to a legend/unit in the visualisation layer.
        model = getattr(parameter_layer, "model", None)
        self.stress_col = getattr(model, "stress_column", "sigma_jc")

    # ------------------------------------------------------------------
    # σ-evaluation hooks (overridden by EnsembleSurfaceGenerator)
    # ------------------------------------------------------------------

    def _nn_surface(
        self, eps_flat: torch.Tensor, edot_flat: torch.Tensor,
        Ts_flat: torch.Tensor,
    ) -> np.ndarray:
        """NN σ over flat grid tensors, as a flat numpy array (MPa)."""
        return self.network(eps_flat, edot_flat, Ts_flat).cpu().numpy()

    def _model_surface(
        self, eps_flat: torch.Tensor, edot_flat: torch.Tensor,
        Ts_flat: torch.Tensor,
    ) -> np.ndarray:
        """Analytic-model σ over flat grid tensors, flat numpy (MPa)."""
        return self.parameter_layer(eps_flat, edot_flat, Ts_flat).cpu().numpy()

    def _normalization_box(self):
        """The input box the sidecar records — the network's own."""
        return self.network.get_normalization()

    def _nn_partials(
        self, eps_np: np.ndarray, edot_mid: float, Tstar_mid: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """NN (∂σ/∂ε, ∂σ/∂ε̇, ∂σ/∂T*) along the strain axis."""
        return self._autograd_partials(self.network, eps_np, edot_mid, Tstar_mid)

    def _model_partials(
        self, eps_np: np.ndarray, edot_mid: float, Tstar_mid: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Analytic-model partials along the strain axis."""
        return self._autograd_partials(
            self.parameter_layer, eps_np, edot_mid, Tstar_mid,
        )

    def _autograd_partials(
        self, fn, eps_np: np.ndarray, edot_mid: float, Tstar_mid: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-point partials of ``fn(ε, ε̇, T*)`` via one backward pass.

        ``fn`` must be elementwise-in-batch (no cross-sample coupling)
        so ``grad(σ.sum(), leaves)`` recovers per-point derivatives —
        the property both :class:`SeparableNetwork` and
        :class:`ParameterLayer` were verified to hold at module-design
        time.
        """
        n_pts = len(eps_np)
        eps_t = torch.tensor(eps_np, dtype=torch.float32, device=self.device,
                             requires_grad=True)
        edot_t = torch.full((n_pts,), float(edot_mid), dtype=torch.float32,
                            device=self.device, requires_grad=True)
        Ts_t = torch.full((n_pts,), float(Tstar_mid), dtype=torch.float32,
                          device=self.device, requires_grad=True)
        sigma = fn(eps_t, edot_t, Ts_t)
        grads = torch.autograd.grad(sigma.sum(), [eps_t, edot_t, Ts_t],
                                    create_graph=False)
        return tuple(g.detach().cpu().numpy() for g in grads)

    def generate_all(
        self,
        eps_range: tuple[float, float] = (0.0, 0.5),
        edot_range: tuple[float, float] = (500.0, 5000.0),
        Tstar_range: tuple[float, float] = (0.0, 0.3),
        Tstar_ref: float | None = None,
        rate_step: float | None = _DEFAULT_RATE_STEP,
    ) -> None:
        """Generate all four OOD surface CSVs plus the domain sidecar.

        Parameters
        ----------
        eps_range, edot_range, Tstar_range : tuple[float, float]
            Bounding box for the surfaces.
        Tstar_ref : float or None, default None
            Reference T* for the σ-vs-ε and σ-vs-ε̇ slices.  Defaults
            to the midpoint of ``Tstar_range``.
        rate_step : float or None, default 500.0
            Lattice spacing for the σ-vs-ε rate slices (see
            :func:`binned_rates`).  ``None`` restores the historical
            log-spaced slices, which land on rates like 218 / 471 /
            1018 that match neither the data nor the MAT_224 export.
        """
        if Tstar_ref is None:
            Tstar_ref = (Tstar_range[0] + Tstar_range[1]) / 2
        logger.info(f"Elastic modulus for surfaces: {self.E_mpa} MPa")
        # Bin over the *support* span, not the grid range.  The grid
        # deliberately overshoots the data so the tab can show the
        # extrapolated shoulders; binning over it would add slices at
        # rates nothing supports and no export tabulates.  Binning over
        # the support reproduces the MAT_224 lattice exactly — the
        # rounding still pushes the first and last slice outside, which
        # is the honest picture and is what the sidecar marks.
        bin_span = (self.support or {}).get("rate", edot_range)
        rates = (
            binned_rates(bin_span[0], bin_span[1], rate_step)
            if rate_step else None
        )
        self.generate_sigma_vs_eps(
            eps_range, edot_range, Tstar_ref=Tstar_ref, rates=rates,
        )
        self.generate_sigma_vs_edot(eps_range, edot_range, Tstar_ref=Tstar_ref)
        self.generate_residual_surface(
            eps_range, edot_range, Tstar_ref=Tstar_ref,
        )
        self.generate_sensitivity(
            eps_range, edot_range, Tstar_range, Tstar_ref=Tstar_ref,
        )
        self.write_domain(
            eps_range, edot_range, Tstar_range, Tstar_ref=Tstar_ref,
            rate_step=rate_step,
        )

    def write_domain(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        Tstar_range: tuple[float, float],
        Tstar_ref: float | None = None,
        rate_step: float | None = _DEFAULT_RATE_STEP,
    ) -> Path:
        """Write ``surfaces/surface_domain.json`` beside the CSVs.

        Makes the folder self-describing.  A surface CSV on its own
        cannot say which of its rate slices the campaign supported —
        the reader would need the dataset, and a run reopened without
        one would silently lose the distinction.  Three spans are
        recorded:

        ``box``
            The network's own input box, via
            :meth:`SeparableNetwork.get_normalization`.  Outside it the
            branches are evaluated off their ``[0, 1]`` axes and the
            model is extrapolating in the strict sense.
        ``support``
            Conditions the campaign held
            (:meth:`CalibrationDataset.data_support`), when the caller
            supplied them.
        ``supported``
            The intersection — the span a slice must lie in to be
            drawn as trustworthy.  Consumers mark against this one.

        Returns
        -------
        pathlib.Path
            The written sidecar.
        """
        payload: dict = {
            "stage": self.stage,
            "epoch": self.epoch,
            "tstar_ref": None if Tstar_ref is None else float(Tstar_ref),
            "rate_step": None if rate_step is None else float(rate_step),
            "grid": {
                "eps": [float(eps_range[0]), float(eps_range[1])],
                "rate": [float(edot_range[0]), float(edot_range[1])],
                "tstar": [float(Tstar_range[0]), float(Tstar_range[1])],
            },
        }

        box: dict[str, list[float]] = {}
        try:
            eps_box, rate_box, ts_box = self._normalization_box()
            box = {
                "eps": [float(eps_box[0]), float(eps_box[1])],
                "rate": [float(rate_box[0]), float(rate_box[1])],
                "tstar": [float(ts_box[0]), float(ts_box[1])],
            }
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            # A network whose normalization was never set cannot report
            # a box; the support span alone still drives the marking.
            logger.debug("No normalization box for the surface sidecar: %s", e)
        payload["box"] = box or None

        support = {
            k: [float(v[0]), float(v[1])]
            for k, v in (self.support or {}).items()
        }
        payload["support"] = support or None

        supported: dict[str, list[float]] = {}
        for axis in ("eps", "rate", "tstar"):
            spans = [s[axis] for s in (box, support) if axis in s]
            if spans:
                supported[axis] = [
                    max(s[0] for s in spans), min(s[1] for s in spans),
                ]
        payload["supported"] = supported or None

        path = self.output_dir / _DOMAIN_FILENAME
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info(
            "Surface domain sidecar: stage=%s supported=%s",
            self.stage, supported or "(none)",
        )
        return path

    @torch.no_grad()
    def generate_sigma_vs_eps(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        n_eps: int = 200,
        n_rates: int = 5,
        Tstar_ref: float = 0.0,
        rates: list[float] | None = None,
    ) -> None:
        """Write ``sigma_vs_eps.csv`` — σ vs ε at fixed rates and reference T*.

        Builds an ``n_eps × n_rates`` meshgrid with ε linear; computes
        both NN and JC surfaces in a single forward pass; applies the
        elastic cap if configured.

        Parameters
        ----------
        rates : list of float, optional
            Explicit rate slices, normally :func:`binned_rates` output
            so the tab shows the same 500 /s lattice the MAT_224
            export tabulates.  ``None`` falls back to ``n_rates``
            log-spaced slices across ``edot_range`` — the historical
            behaviour, which produces rates like 218 / 471 / 1018 that
            correspond to nothing the user can act on.
        """
        eps_np = np.linspace(eps_range[0] + _EPS_LOWER_FLOOR, eps_range[1], n_eps)
        if rates is not None:
            rates = np.asarray(sorted(rates), dtype=float)
        else:
            rates = np.logspace(
                np.log10(max(edot_range[0], 1.0)),
                np.log10(edot_range[1]), n_rates,
            )
        n_rates = len(rates)

        # Vectorized: build (n_eps * n_rates,) flat tensors
        eps_grid, rate_grid = np.meshgrid(eps_np, rates, indexing="ij")
        eps_flat = torch.tensor(eps_grid.ravel(), dtype=torch.float32, device=self.device)
        rate_flat = torch.tensor(rate_grid.ravel(), dtype=torch.float32, device=self.device)
        Ts_flat = torch.full_like(eps_flat, Tstar_ref)

        sigma_nn_all = self._nn_surface(eps_flat, rate_flat, Ts_flat).reshape(n_eps, n_rates)
        sigma_model_all = self._model_surface(eps_flat, rate_flat, Ts_flat).reshape(n_eps, n_rates)

        # Apply elastic cap via the shared helper.
        sigma_nn_all = elastic_cap_array(sigma_nn_all, eps_grid, self.E_mpa)
        sigma_model_all = elastic_cap_array(sigma_model_all, eps_grid, self.E_mpa)

        path = self.output_dir / "sigma_vs_eps.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["strain"] + [f"sigma_nn_{r:.0f}" for r in rates] + [f"{self.stress_col}_{r:.0f}" for r in rates]
            writer.writerow(header)
            for i, e in enumerate(eps_np):
                row = [e] + sigma_nn_all[i].tolist() + sigma_model_all[i].tolist()
                writer.writerow(row)

    @torch.no_grad()
    def generate_sigma_vs_edot(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        n_strains: int = 5,
        n_edot: int = 50,
        Tstar_ref: float = 0.0,
    ) -> None:
        """Write ``sigma_vs_edot.csv`` — σ vs ε̇ at fixed strains and reference T*.

        Mirrors :meth:`generate_sigma_vs_eps` with ε and ε̇ axes
        swapped: ε̇ log-spaced as the outer axis, ε linear inner.
        Applies the elastic cap if configured.
        """
        strains = np.linspace(eps_range[0] + _EPS_LOWER_FLOOR, eps_range[1], n_strains)
        edots = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_edot)

        # Vectorized: build (n_edot * n_strains,) flat tensors
        edot_grid, strain_grid = np.meshgrid(edots, strains, indexing="ij")
        edot_flat = torch.tensor(edot_grid.ravel(), dtype=torch.float32, device=self.device)
        strain_flat = torch.tensor(strain_grid.ravel(), dtype=torch.float32, device=self.device)
        Ts_flat = torch.full_like(edot_flat, Tstar_ref)

        sigma_nn_all = self._nn_surface(strain_flat, edot_flat, Ts_flat).reshape(n_edot, n_strains)
        sigma_model_all = self._model_surface(strain_flat, edot_flat, Ts_flat).reshape(n_edot, n_strains)

        # Elastic cap via the shared helper.  Broadcast is along
        # the rate axis — the cap is ε-only, identical across the
        # n_edot rows.
        sigma_nn_all = elastic_cap_array(sigma_nn_all, strain_grid, self.E_mpa)
        sigma_model_all = elastic_cap_array(sigma_model_all, strain_grid, self.E_mpa)

        path = self.output_dir / "sigma_vs_edot.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["strain_rate"] + [f"sigma_nn_eps{e:.2f}" for e in strains] + [f"{self.stress_col}_eps{e:.2f}" for e in strains]
            writer.writerow(header)
            for i, ed in enumerate(edots):
                row = [ed] + sigma_nn_all[i].tolist() + sigma_model_all[i].tolist()
                writer.writerow(row)

    @torch.no_grad()
    def generate_residual_surface(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        n_eps: int = 50,
        n_edot: int = 50,
        Tstar_ref: float | None = None,
    ) -> None:
        """Write ``residual_surface.csv`` — 2D grid of ``σ̂_NN − σ_JC``.

        Diagnostic for where the NN and JC surfaces disagree —
        regions of large residual signal either NN over/underfit or
        JC model-form limitations.  T* is held constant at
        ``Tstar_ref`` across the grid (``None`` keeps the historical
        T*=0 cold slice), so a caller that slices the σ tabs at the
        data's reference temperature gets a residual map at the same
        condition rather than a silently different one.  Both
        surfaces are elastic-capped before the residual is taken so
        the diagnostic reflects post-yield behaviour only.
        """
        eps_np = np.linspace(eps_range[0] + _EPS_LOWER_FLOOR, eps_range[1], n_eps)
        edots = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_edot)

        # Vectorized: build (n_eps * n_edot,) flat tensors
        eps_grid, edot_grid = np.meshgrid(eps_np, edots, indexing="ij")
        eps_flat = torch.tensor(eps_grid.ravel(), dtype=torch.float32, device=self.device)
        edot_flat = torch.tensor(edot_grid.ravel(), dtype=torch.float32, device=self.device)
        Ts_flat = (
            torch.zeros_like(eps_flat) if Tstar_ref is None
            else torch.full_like(eps_flat, float(Tstar_ref))
        )

        sigma_nn_flat = self._nn_surface(eps_flat, edot_flat, Ts_flat)
        sigma_model_flat = self._model_surface(eps_flat, edot_flat, Ts_flat)

        # Elastic cap on both surfaces before the residual (shared
        # helper).  Without this, the residual at low ε would track
        # ``E·ε − σ_JC`` (a purely elastic over-prediction artefact);
        # capping gives a genuine post-yield NN-vs-JC disagreement
        # signal.
        sigma_nn_flat = elastic_cap_array(sigma_nn_flat, eps_grid.ravel(), self.E_mpa)
        sigma_model_flat = elastic_cap_array(sigma_model_flat, eps_grid.ravel(), self.E_mpa)

        path = self.output_dir / "residual_surface.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["strain", "strain_rate", "sigma_nn", self.stress_col, "residual"])
            for k in range(len(eps_flat)):
                s_nn, s_model = float(sigma_nn_flat[k]), float(sigma_model_flat[k])
                writer.writerow([
                    float(eps_grid.ravel()[k]),
                    float(edot_grid.ravel()[k]),
                    s_nn, s_model, s_nn - s_model,
                ])

    def generate_sensitivity(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        Tstar_range: tuple[float, float],
        n_pts: int = 100,
        Tstar_ref: float | None = None,
    ) -> None:
        """Write ``sensitivity.csv`` — ∂σ/∂ε, ∂σ/∂ε̇, ∂σ/∂T* along the strain axis.

        Vectorized via pointwise autograd: builds a single
        ``(n_pts,)`` leaf tensor for each input axis, computes σ for
        every grid point in one forward pass, then takes
        ``grad(σ.sum(), [eps, edot, Tstar])`` to recover the
        per-point partials in one backward pass per surface.

        Pointwise correctness relies on both :class:`SeparableNetwork`
        and :class:`ParameterLayer` being elementwise-in-batch (no
        cross-sample coupling).  Verified at module-design time —
        neither model touches batch statistics or attention.

        Parameters
        ----------
        eps_range, edot_range, Tstar_range : tuple[float, float]
            Bounding box; ε varies along the output axis, ε̇ held at
            the geometric mean of its range, T* held at ``Tstar_ref``
            when given, else the arithmetic mean of ``Tstar_range``.
        n_pts : int, default 100
            Number of strain samples along the output axis.
        Tstar_ref : float or None, default None
            Constant T* for the sweep — the same reference the σ
            slices are drawn at, so all four CSVs describe one
            temperature.  ``None`` keeps the historical range
            midpoint.
        """
        eps_np = np.linspace(eps_range[0] + _EPS_LOWER_FLOOR, eps_range[1], n_pts)
        edot_mid = np.sqrt(edot_range[0] * edot_range[1]) if edot_range[0] > 0 else edot_range[1] / 2
        Tstar_mid = (
            float(Tstar_ref) if Tstar_ref is not None
            else (Tstar_range[0] + Tstar_range[1]) / 2
        )

        # One backward pass per surface via the shared hook helper —
        # grad(σ.sum(), [eps, edot, Tstar]) yields per-point partials
        # because both evaluators are elementwise across the batch dim.
        grads_nn_np = self._nn_partials(eps_np, edot_mid, Tstar_mid)
        grads_jc_np = self._model_partials(eps_np, edot_mid, Tstar_mid)

        path = self.output_dir / "sensitivity.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "strain", "dsigma_deps_nn", "dsigma_dedot_nn", "dsigma_dTstar_nn",
                "dsigma_deps_jc", "dsigma_dedot_jc", "dsigma_dTstar_jc",
            ])
            for i in range(n_pts):
                writer.writerow([
                    eps_np[i],
                    float(grads_nn_np[0][i]), float(grads_nn_np[1][i]), float(grads_nn_np[2][i]),
                    float(grads_jc_np[0][i]), float(grads_jc_np[1][i]), float(grads_jc_np[2][i]),
                ])


class EnsembleSurfaceGenerator(SurfaceGenerator):
    """Ensemble surfaces: pointwise-median NN vs the consensus model.

    Writes the same four CSVs + sidecar as :class:`SurfaceGenerator`,
    with the σ evaluations swapped for ensemble semantics:

    - ``sigma_nn_*`` columns are the **per-grid-point median across the
      member networks** — the same aggregation
      :func:`.._aggregation.surface_uncertainty_grid` and the
      :class:`..ensemble.predictor.EnsemblePredictor` sweeps use.  No
      single member's network is ever taken as "the" ensemble NN.
    - ``sigma_jc_*`` / ``sigma_za_*`` columns evaluate the constitutive
      model **at the consensus parameter vector** (``model.stress_np``,
      no NN) — the exact vector the ensemble card reports, matching
      :func:`.._aggregation.assess_consensus` semantics.
    - ``residual`` is therefore *median-NN − consensus-model*.
    - ``sensitivity.csv``'s NN partials are the per-point median of the
      member sensitivities (the derivative of a pointwise median is not
      defined where members cross; the median of derivatives is the
      honest per-point summary).  Model partials come from
      ``model.stress_torch`` autograd at the consensus vector.
    - The sidecar's ``box`` is the **intersection** of the member
      boxes, and an ``ensemble_size`` key names the member count so a
      reader can tell these CSVs from single-network ones.

    The elastic cap is applied by the base class after the hooks; for
    the NN median that is equivalent to capping each member first —
    ``min`` with a constant is monotone, so it commutes with the
    median.

    Parameters
    ----------
    networks : sequence of SeparableNetwork
        The member networks to aggregate — normally the ensemble's
        stage-matched (aggregated) subset, in member order.  Each is
        switched to eval mode.
    consensus_params : dict[str, float]
        The ensemble card's consensus parameter vector.
    model : ConstitutiveModel
        Resolved constitutive model supplying ``stress_np`` /
        ``stress_torch`` and the analytic column name.
    output_dir : pathlib.Path or str
        As on the base class; surfaces land under
        ``output_dir/surfaces/``.
    ctx : ModelContext or None, default None
        Evaluation context for the analytic backends.  ``None`` uses
        each backend's default — sufficient for Johnson-Cook only;
        Zerilli-Armstrong callers must pass one carrying ``T_melt``.
    device, elastic_modulus, support, stage, epoch
        As on the base class.

    Raises
    ------
    ValueError
        When ``networks`` is empty.
    """

    def __init__(
        self,
        networks,
        consensus_params: dict[str, float],
        model,
        output_dir: Path | str,
        ctx=None,
        device: str = "cpu",
        elastic_modulus: float | None = None,
        support: dict[str, tuple[float, float]] | None = None,
        stage: str | None = None,
        epoch: int | None = None,
    ) -> None:
        if not networks:
            raise ValueError(
                "EnsembleSurfaceGenerator needs at least one member network"
            )
        super().__init__(
            network=None, parameter_layer=None, output_dir=output_dir,
            device=device, elastic_modulus=elastic_modulus,
            support=support, stage=stage, epoch=epoch,
        )
        self.networks = list(networks)
        for net in self.networks:
            net.eval()
        self.consensus_params = dict(consensus_params)
        self.model = model
        self.ctx = ctx
        self.stress_col = getattr(model, "stress_column", "sigma_jc")

    def write_domain(self, *args, **kwargs) -> Path:
        """Base sidecar plus the ``ensemble_size`` marker.

        See Also
        --------
        SurfaceGenerator.write_domain
        """
        path = super().write_domain(*args, **kwargs)
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        payload["ensemble_size"] = len(self.networks)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    def _nn_surface(
        self, eps_flat: torch.Tensor, edot_flat: torch.Tensor,
        Ts_flat: torch.Tensor,
    ) -> np.ndarray:
        """Per-point median of the member networks' σ.

        See Also
        --------
        SurfaceGenerator._nn_surface
        """
        stack = np.stack([
            net(eps_flat, edot_flat, Ts_flat).cpu().numpy()
            for net in self.networks
        ])
        return np.median(stack, axis=0)

    def _model_surface(
        self, eps_flat: torch.Tensor, edot_flat: torch.Tensor,
        Ts_flat: torch.Tensor,
    ) -> np.ndarray:
        """Constitutive model at the consensus vector, no NN.

        See Also
        --------
        SurfaceGenerator._model_surface
        """
        args = (
            self.consensus_params,
            eps_flat.cpu().numpy(),
            edot_flat.cpu().numpy(),
            Ts_flat.cpu().numpy(),
        )
        if self.ctx is not None:
            return np.asarray(self.model.stress_np(*args, self.ctx))
        return np.asarray(self.model.stress_np(*args))

    def _normalization_box(self):
        """Intersection of the member boxes.

        See Also
        --------
        SurfaceGenerator._normalization_box
        """
        boxes = [net.get_normalization() for net in self.networks]
        return tuple(
            (max(b[axis][0] for b in boxes), min(b[axis][1] for b in boxes))
            for axis in range(3)
        )

    def _nn_partials(
        self, eps_np: np.ndarray, edot_mid: float, Tstar_mid: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-point median of the member sensitivities.

        See Also
        --------
        SurfaceGenerator._nn_partials
        """
        parts = [
            self._autograd_partials(net, eps_np, edot_mid, Tstar_mid)
            for net in self.networks
        ]
        return tuple(
            np.median(np.stack([p[axis] for p in parts]), axis=0)
            for axis in range(3)
        )

    def _model_partials(
        self, eps_np: np.ndarray, edot_mid: float, Tstar_mid: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Autograd partials of the consensus-vector analytic surface.

        See Also
        --------
        SurfaceGenerator._model_partials
        """
        def consensus_stress(eps_t, edot_t, Ts_t):
            args = (self.consensus_params, eps_t, edot_t, Ts_t)
            if self.ctx is not None:
                return self.model.stress_torch(*args, self.ctx)
            return self.model.stress_torch(*args)

        return self._autograd_partials(
            consensus_stress, eps_np, edot_mid, Tstar_mid,
        )

