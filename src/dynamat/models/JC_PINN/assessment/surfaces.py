"""SurfaceGenerator: constitutive surface CSVs for post-processing visualization.

Role
----
Writes four CSV families under ``output_dir/surfaces/`` that span the
trained NN and JC surfaces in the data bounding box:

- ``sigma_vs_eps.csv`` — σ vs ε at fixed reference T* across N rate
  slices (vectorized meshgrid forward pass).
- ``sigma_vs_edot.csv`` — σ vs ε̇ at fixed reference T* across N
  strain slices (vectorized meshgrid forward pass).
- ``residual_surface.csv`` — 2D grid of ``σ̂_NN − σ_JC`` at T*=0
  (vectorized meshgrid).
- ``sensitivity.csv`` — ∂σ/∂ε, ∂σ/∂ε̇, ∂σ/∂T* via vectorized
  autograd at fixed (ε̇_geomean, T*_mean) along the strain axis.
- ``trajectory_predictions.csv`` (when ``tests`` provided) — per-test
  NN and JC predictions along each test's actual time series.

Every σ-valued surface method (``sigma_vs_eps``, ``sigma_vs_edot``,
``residual_surface``, ``trajectory_predictions``) applies the
optional elastic cap ``σ = min(E·max(ε, 0), σ_model)`` when an
``elastic_modulus`` was provided to the constructor.  The cap keeps
surface CSVs from displaying NN over-predictions in the sub-elastic
regime.  :meth:`generate_sensitivity` deliberately skips the cap —
the cap is a ``min()`` operator on σ, not on ∂σ.

Ontology Terms
--------------
None directly — outputs are CSV artifacts referenced as
:class:`dyn:AnalysisFile` instances by downstream RDF writers.

Related Modules
---------------
- :mod:`dynamat.models.JC_PINN.core.network` — :class:`SeparableNetwork`.
- :mod:`dynamat.models.JC_PINN.core.jc_layer` — :class:`JCParameterLayer`.
- :mod:`dynamat.models.JC_PINN.assessment.model_assessor` — companion
  per-test fit-quality + JC adequacy assessor.
- :mod:`dynamat.models.JC_PINN.assessment.uncertainty` — companion
  Hessian-SE assessor.

Public API
----------
- :class:`SurfaceGenerator`
"""

import csv
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from dynamat.models.JC_PINN.core.jc_layer import JCParameterLayer
    from dynamat.models.JC_PINN.core.network import SeparableNetwork

logger = logging.getLogger(__name__)


#: Lower clamp on the strain axis used by every grid-building method.
#: ``pow(0, n)`` for non-integer ``n`` is undefined; clamping at a
#: tiny positive value keeps the JC layer's strain-hardening term
#: finite at the bottom of the grid.
_EPS_LOWER_FLOOR: float = 1e-4


class SurfaceGenerator:
    """Generate constitutive surface CSV files for post-processing.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network in eval mode.
    jc_layer : JCParameterLayer
        Trained JC layer in eval mode.
    output_dir : pathlib.Path or str
        Root output directory; surfaces land under
        ``output_dir/surfaces/``.
    device : str, default "cpu"
        Torch device identifier.
    elastic_modulus : float or None, default None
        Specimen elastic modulus in MPa.  When provided, every output
        surface caps σ at ``E·max(ε, 0)``.

    Attributes
    ----------
    output_dir : Path
        Resolved ``surfaces/`` subdirectory; created on construction.
    E_mpa : float or None
        Stored elastic modulus.

    Notes
    -----
    The four grid-based surface generators (``sigma_vs_eps``,
    ``sigma_vs_edot``, ``residual_surface``, ``sensitivity``) build
    flat meshgrid tensors and issue a single forward / backward pass
    — no Python loops over grid points.  ``trajectory_predictions``
    is per-test (driven by the dataset's actual time series) so it
    iterates tests but vectorises within each.

    The sensitivity surface uses pointwise autograd: because both
    :class:`SeparableNetwork` and :class:`JCParameterLayer` are
    elementwise-in-batch (no cross-sample coupling), ``grad(sum(σ),
    [eps, edot, Tstar])`` yields the per-point partials in a single
    backward pass per surface — O(2) backward passes total regardless
    of grid size.
    """

    def __init__(
        self,
        network: "SeparableNetwork",
        jc_layer: "JCParameterLayer",
        output_dir: Path | str,
        device: str = "cpu",
        elastic_modulus: float | None = None,
    ) -> None:
        self.network = network
        self.jc_layer = jc_layer
        self.output_dir = Path(output_dir) / "surfaces"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.E_mpa = elastic_modulus  # MPa or None

    def generate_all(
        self,
        eps_range: tuple[float, float] = (0.0, 0.5),
        edot_range: tuple[float, float] = (500.0, 5000.0),
        Tstar_range: tuple[float, float] = (0.0, 0.3),
        Tstar_ref: float | None = None,
        tests: list | None = None,
    ) -> None:
        """Generate all surface CSVs in one call.

        Parameters
        ----------
        eps_range, edot_range, Tstar_range : tuple[float, float]
            Bounding box for the surfaces.
        Tstar_ref : float or None, default None
            Reference T* for the σ-vs-ε and σ-vs-ε̇ slices.  Defaults
            to the midpoint of ``Tstar_range``.
        tests : list or None, default None
            Optional list of TestData objects from
            :class:`CalibrationDataset.tests`.  When provided, also
            writes ``trajectory_predictions.csv`` with per-test NN +
            JC predictions along each test's actual (ε, ε̇, T*) time
            series.
        """
        if Tstar_ref is None:
            Tstar_ref = (Tstar_range[0] + Tstar_range[1]) / 2
        logger.info(f"Elastic modulus for surfaces: {self.E_mpa} MPa")
        self.generate_sigma_vs_eps(eps_range, edot_range, Tstar_ref=Tstar_ref)
        self.generate_sigma_vs_edot(eps_range, edot_range, Tstar_ref=Tstar_ref)
        self.generate_residual_surface(eps_range, edot_range)
        self.generate_sensitivity(eps_range, edot_range, Tstar_range)
        if tests is not None:
            self.generate_trajectory_predictions(tests)

    def _elastic_cap(self, eps: float, sigma_model: float) -> float:
        """Apply elastic cap: ``σ = min(E·max(ε, 0), σ_model)``."""
        if self.E_mpa is not None:
            return min(self.E_mpa * max(eps, 0.0), sigma_model)
        return sigma_model

    @torch.no_grad()
    def generate_sigma_vs_eps(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        n_eps: int = 200,
        n_rates: int = 5,
        Tstar_ref: float = 0.0,
    ) -> None:
        """Write ``sigma_vs_eps.csv`` — σ vs ε at fixed rates and reference T*.

        Builds an ``n_eps × n_rates`` meshgrid with ε linear and ε̇
        log-spaced; computes both NN and JC surfaces in a single
        forward pass; applies the elastic cap if configured.
        """
        eps_np = np.linspace(eps_range[0] + _EPS_LOWER_FLOOR, eps_range[1], n_eps)
        rates = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_rates)

        # Vectorized: build (n_eps * n_rates,) flat tensors
        eps_grid, rate_grid = np.meshgrid(eps_np, rates, indexing="ij")
        eps_flat = torch.tensor(eps_grid.ravel(), dtype=torch.float32, device=self.device)
        rate_flat = torch.tensor(rate_grid.ravel(), dtype=torch.float32, device=self.device)
        Ts_flat = torch.full_like(eps_flat, Tstar_ref)

        sigma_nn_all = self.network(eps_flat, rate_flat, Ts_flat).cpu().numpy().reshape(n_eps, n_rates)
        sigma_jc_all = self.jc_layer(eps_flat, rate_flat, Ts_flat).cpu().numpy().reshape(n_eps, n_rates)

        # Apply elastic cap
        if self.E_mpa is not None:
            elastic_limit = self.E_mpa * np.maximum(eps_grid, 0.0)
            sigma_nn_all = np.minimum(elastic_limit, sigma_nn_all)
            sigma_jc_all = np.minimum(elastic_limit, sigma_jc_all)

        path = self.output_dir / "sigma_vs_eps.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["strain"] + [f"sigma_nn_{r:.0f}" for r in rates] + [f"sigma_jc_{r:.0f}" for r in rates]
            writer.writerow(header)
            for i, e in enumerate(eps_np):
                row = [e] + sigma_nn_all[i].tolist() + sigma_jc_all[i].tolist()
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

        sigma_nn_all = self.network(strain_flat, edot_flat, Ts_flat).cpu().numpy().reshape(n_edot, n_strains)
        sigma_jc_all = self.jc_layer(strain_flat, edot_flat, Ts_flat).cpu().numpy().reshape(n_edot, n_strains)

        # Elastic cap (broadcast across the rate axis — limit is
        # ε-only, identical across the n_edot rows).
        if self.E_mpa is not None:
            elastic_limit = self.E_mpa * np.maximum(strain_grid, 0.0)
            sigma_nn_all = np.minimum(elastic_limit, sigma_nn_all)
            sigma_jc_all = np.minimum(elastic_limit, sigma_jc_all)

        path = self.output_dir / "sigma_vs_edot.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["strain_rate"] + [f"sigma_nn_eps{e:.2f}" for e in strains] + [f"sigma_jc_eps{e:.2f}" for e in strains]
            writer.writerow(header)
            for i, ed in enumerate(edots):
                row = [ed] + sigma_nn_all[i].tolist() + sigma_jc_all[i].tolist()
                writer.writerow(row)

    @torch.no_grad()
    def generate_residual_surface(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        n_eps: int = 50,
        n_edot: int = 50,
    ) -> None:
        """Write ``residual_surface.csv`` — 2D grid of ``σ̂_NN − σ_JC`` at T*=0.

        Diagnostic for where the NN and JC surfaces disagree —
        regions of large residual signal either NN over/underfit or
        JC model-form limitations.  T* is fixed at 0 (cold regime)
        rather than swept; both surfaces are elastic-capped before
        the residual is taken so the diagnostic reflects post-yield
        behaviour only.
        """
        eps_np = np.linspace(eps_range[0] + _EPS_LOWER_FLOOR, eps_range[1], n_eps)
        edots = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_edot)

        # Vectorized: build (n_eps * n_edot,) flat tensors
        eps_grid, edot_grid = np.meshgrid(eps_np, edots, indexing="ij")
        eps_flat = torch.tensor(eps_grid.ravel(), dtype=torch.float32, device=self.device)
        edot_flat = torch.tensor(edot_grid.ravel(), dtype=torch.float32, device=self.device)
        Ts_flat = torch.zeros_like(eps_flat)

        sigma_nn_flat = self.network(eps_flat, edot_flat, Ts_flat).cpu().numpy()
        sigma_jc_flat = self.jc_layer(eps_flat, edot_flat, Ts_flat).cpu().numpy()

        # Elastic cap on both surfaces before the residual.  Without
        # this, the residual at low ε would track ``E·ε − σ_JC`` (a
        # purely elastic over-prediction artefact); capping gives a
        # genuine post-yield NN-vs-JC disagreement signal.
        if self.E_mpa is not None:
            elastic_limit = self.E_mpa * np.maximum(eps_grid.ravel(), 0.0)
            sigma_nn_flat = np.minimum(elastic_limit, sigma_nn_flat)
            sigma_jc_flat = np.minimum(elastic_limit, sigma_jc_flat)

        path = self.output_dir / "residual_surface.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["strain", "strain_rate", "sigma_nn", "sigma_jc", "residual"])
            for k in range(len(eps_flat)):
                s_nn, s_jc = float(sigma_nn_flat[k]), float(sigma_jc_flat[k])
                writer.writerow([
                    float(eps_grid.ravel()[k]),
                    float(edot_grid.ravel()[k]),
                    s_nn, s_jc, s_nn - s_jc,
                ])

    def generate_sensitivity(
        self,
        eps_range: tuple[float, float],
        edot_range: tuple[float, float],
        Tstar_range: tuple[float, float],
        n_pts: int = 100,
    ) -> None:
        """Write ``sensitivity.csv`` — ∂σ/∂ε, ∂σ/∂ε̇, ∂σ/∂T* along the strain axis.

        Vectorized via pointwise autograd: builds a single
        ``(n_pts,)`` leaf tensor for each input axis, computes σ for
        every grid point in one forward pass, then takes
        ``grad(σ.sum(), [eps, edot, Tstar])`` to recover the
        per-point partials in one backward pass per surface.

        Pointwise correctness relies on both :class:`SeparableNetwork`
        and :class:`JCParameterLayer` being elementwise-in-batch (no
        cross-sample coupling).  Verified at module-design time —
        neither model touches batch statistics or attention.

        Parameters
        ----------
        eps_range, edot_range, Tstar_range : tuple[float, float]
            Bounding box; ε varies along the output axis, ε̇ held at
            the geometric mean of its range, T* held at the
            arithmetic mean.
        n_pts : int, default 100
            Number of strain samples along the output axis.
        """
        eps_np = np.linspace(eps_range[0] + _EPS_LOWER_FLOOR, eps_range[1], n_pts)
        edot_mid = np.sqrt(edot_range[0] * edot_range[1]) if edot_range[0] > 0 else edot_range[1] / 2
        Tstar_mid = (Tstar_range[0] + Tstar_range[1]) / 2

        # NN sensitivities — single forward + single backward pass for the
        # full grid.  grad(σ.sum(), [eps, edot, Tstar]) yields per-point
        # partials because both networks are elementwise across the batch dim.
        eps_t = torch.tensor(eps_np, dtype=torch.float32, device=self.device,
                             requires_grad=True)
        edot_t = torch.full((n_pts,), float(edot_mid), dtype=torch.float32,
                            device=self.device, requires_grad=True)
        Ts_t = torch.full((n_pts,), float(Tstar_mid), dtype=torch.float32,
                          device=self.device, requires_grad=True)
        s_nn = self.network(eps_t, edot_t, Ts_t)
        grads_nn = torch.autograd.grad(s_nn.sum(), [eps_t, edot_t, Ts_t],
                                       create_graph=False)
        grads_nn_np = [g.detach().cpu().numpy() for g in grads_nn]

        # JC sensitivities — fresh leaves on the same grid.
        eps_t2 = torch.tensor(eps_np, dtype=torch.float32, device=self.device,
                              requires_grad=True)
        edot_t2 = torch.full((n_pts,), float(edot_mid), dtype=torch.float32,
                             device=self.device, requires_grad=True)
        Ts_t2 = torch.full((n_pts,), float(Tstar_mid), dtype=torch.float32,
                           device=self.device, requires_grad=True)
        s_jc = self.jc_layer(eps_t2, edot_t2, Ts_t2)
        grads_jc = torch.autograd.grad(s_jc.sum(), [eps_t2, edot_t2, Ts_t2],
                                       create_graph=False)
        grads_jc_np = [g.detach().cpu().numpy() for g in grads_jc]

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

    @torch.no_grad()
    def generate_trajectory_predictions(self, tests: list) -> None:
        """Write ``trajectory_predictions.csv`` — NN+JC along each test's actual trajectory.

        Captures NN and JC predictions evaluated at every sample of
        every test's actual ``(ε, ε̇, T*)`` time series.  Useful for
        comparing model predictions against observations on the
        physical trajectories the network was trained on.

        Parameters
        ----------
        tests : list
            List of TestData objects (typically from
            :attr:`CalibrationDataset.tests`).
        """
        path = self.output_dir / "trajectory_predictions.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "test_id", "strain", "strain_rate", "T_star",
                "stress_obs", "sigma_nn", "sigma_jc", "w_point",
            ])

            for test in tests:
                eps_t = torch.tensor(test.strain, dtype=torch.float32, device=self.device)
                edot_t = torch.tensor(test.strain_rate, dtype=torch.float32, device=self.device)
                Ts_t = torch.tensor(test.T_star, dtype=torch.float32, device=self.device)

                sigma_nn_raw = self.network(eps_t, edot_t, Ts_t).cpu().numpy()
                sigma_jc_raw = self.jc_layer(eps_t, edot_t, Ts_t).cpu().numpy()

                for j in range(len(test.strain)):
                    e = test.strain[j]
                    writer.writerow([
                        test.test_id, e, test.strain_rate[j],
                        test.T_star[j], test.stress[j],
                        self._elastic_cap(e, float(sigma_nn_raw[j])),
                        self._elastic_cap(e, float(sigma_jc_raw[j])),
                        test.w_point[j],
                    ])

        logger.info(f"Trajectory predictions: {len(tests)} tests → {path}")
