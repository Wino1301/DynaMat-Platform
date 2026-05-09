"""SurfaceGenerator: constitutive surface CSVs for visualization."""

import csv
import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


class SurfaceGenerator:
    """Generate constitutive surface CSV files for post-processing.

    Outputs:
        - sigma_vs_eps.csv: 200 pts × N rates at T*=0
        - sigma_vs_edot.csv: 5 strains × 50 log-spaced rates
        - residual_surface.csv: 2D grid of (σ̂ − σ_JC)
        - sensitivity.csv: ∂σ/∂ε, ∂σ/∂ε̇, ∂σ/∂T* via autograd (NN) and analytical (JC)

    Args:
        network: Trained SeparableNetwork.
        jc_layer: Trained JCParameterLayer.
        output_dir: Path for writing CSV outputs.
        device: Torch device.
    """

    def __init__(self, network, jc_layer, output_dir, device="cpu",
                 elastic_modulus=None):
        self.network = network
        self.jc_layer = jc_layer
        self.output_dir = Path(output_dir) / "surfaces"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.E_mpa = elastic_modulus  # MPa or None

    def generate_all(
        self,
        eps_range=(0.0, 0.5),
        edot_range=(500.0, 5000.0),
        Tstar_range=(0.0, 0.3),
        Tstar_ref=None,
        tests=None,
    ):
        """Generate all surface CSVs.

        Args:
            Tstar_ref: Reference T* for surface slices. If None, uses
                       midpoint of Tstar_range.
            tests: List of TestData objects for trajectory predictions.
        """
        if Tstar_ref is None:
            Tstar_ref = (Tstar_range[0] + Tstar_range[1]) / 2
        logger.info(f"Elastic modulus for surfaces: {self.E_mpa} MPa")
        self.generate_sigma_vs_eps(eps_range, edot_range, Tstar_ref=Tstar_ref)
        self.generate_sigma_vs_edot(eps_range, edot_range, Tstar_ref=Tstar_ref)
        self.generate_residual_surface(eps_range, edot_range, Tstar_range)
        self.generate_sensitivity(eps_range, edot_range, Tstar_range)
        if tests is not None:
            self.generate_trajectory_predictions(tests)

    def _elastic_cap(self, eps: float, sigma_model: float) -> float:
        """Apply elastic cap: σ = min(E·ε, σ_model)."""
        if self.E_mpa is not None:
            return min(self.E_mpa * max(eps, 0.0), sigma_model)
        return sigma_model

    @torch.no_grad()
    def generate_sigma_vs_eps(self, eps_range, edot_range, n_eps=200, n_rates=5,
                               Tstar_ref=0.0):
        """σ vs ε curves at fixed rates and reference T*."""
        eps_np = np.linspace(eps_range[0] + 1e-4, eps_range[1], n_eps)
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
    def generate_sigma_vs_edot(self, eps_range, edot_range, n_strains=5, n_edot=50,
                                Tstar_ref=0.0):
        """σ vs ε̇ curves at fixed strains and reference T*."""
        strains = np.linspace(eps_range[0] + 0.01, eps_range[1], n_strains)
        edots = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_edot)

        # Vectorized: build (n_edot * n_strains,) flat tensors
        edot_grid, strain_grid = np.meshgrid(edots, strains, indexing="ij")
        edot_flat = torch.tensor(edot_grid.ravel(), dtype=torch.float32, device=self.device)
        strain_flat = torch.tensor(strain_grid.ravel(), dtype=torch.float32, device=self.device)
        Ts_flat = torch.full_like(edot_flat, Tstar_ref)

        sigma_nn_all = self.network(strain_flat, edot_flat, Ts_flat).cpu().numpy().reshape(n_edot, n_strains)
        sigma_jc_all = self.jc_layer(strain_flat, edot_flat, Ts_flat).cpu().numpy().reshape(n_edot, n_strains)

        path = self.output_dir / "sigma_vs_edot.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["strain_rate"] + [f"sigma_nn_eps{e:.2f}" for e in strains] + [f"sigma_jc_eps{e:.2f}" for e in strains]
            writer.writerow(header)
            for i, ed in enumerate(edots):
                row = [ed] + sigma_nn_all[i].tolist() + sigma_jc_all[i].tolist()
                writer.writerow(row)

    @torch.no_grad()
    def generate_residual_surface(self, eps_range, edot_range, Tstar_range,
                                   n_eps=50, n_edot=50):
        """2D grid of (σ̂ − σ_JC) at T*=0."""
        eps_np = np.linspace(eps_range[0] + 1e-4, eps_range[1], n_eps)
        edots = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_edot)

        # Vectorized: build (n_eps * n_edot,) flat tensors
        eps_grid, edot_grid = np.meshgrid(eps_np, edots, indexing="ij")
        eps_flat = torch.tensor(eps_grid.ravel(), dtype=torch.float32, device=self.device)
        edot_flat = torch.tensor(edot_grid.ravel(), dtype=torch.float32, device=self.device)
        Ts_flat = torch.zeros_like(eps_flat)

        sigma_nn_flat = self.network(eps_flat, edot_flat, Ts_flat).cpu().numpy()
        sigma_jc_flat = self.jc_layer(eps_flat, edot_flat, Ts_flat).cpu().numpy()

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

    def generate_sensitivity(self, eps_range, edot_range, Tstar_range, n_pts=100):
        """Sensitivity: ∂σ/∂ε, ∂σ/∂ε̇, ∂σ/∂T* via autograd."""
        eps_np = np.linspace(eps_range[0] + 1e-4, eps_range[1], n_pts)
        edot_mid = np.sqrt(edot_range[0] * edot_range[1]) if edot_range[0] > 0 else edot_range[1] / 2
        Tstar_mid = (Tstar_range[0] + Tstar_range[1]) / 2

        path = self.output_dir / "sensitivity.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "strain", "dsigma_deps_nn", "dsigma_dedot_nn", "dsigma_dTstar_nn",
                "dsigma_deps_jc", "dsigma_dedot_jc", "dsigma_dTstar_jc",
            ])

            for e in eps_np:
                eps_t = torch.tensor([e], dtype=torch.float32, device=self.device, requires_grad=True)
                edot_t = torch.tensor([edot_mid], dtype=torch.float32, device=self.device, requires_grad=True)
                Ts_t = torch.tensor([Tstar_mid], dtype=torch.float32, device=self.device, requires_grad=True)

                # NN sensitivities
                s_nn = self.network(eps_t, edot_t, Ts_t)
                grads_nn = torch.autograd.grad(s_nn, [eps_t, edot_t, Ts_t],
                                                create_graph=False)

                # JC sensitivities
                eps_t2 = eps_t.detach().requires_grad_(True)
                edot_t2 = edot_t.detach().requires_grad_(True)
                Ts_t2 = Ts_t.detach().requires_grad_(True)
                s_jc = self.jc_layer(eps_t2, edot_t2, Ts_t2)
                grads_jc = torch.autograd.grad(s_jc, [eps_t2, edot_t2, Ts_t2],
                                                create_graph=False)

                writer.writerow([
                    e,
                    grads_nn[0].item(), grads_nn[1].item(), grads_nn[2].item(),
                    grads_jc[0].item(), grads_jc[1].item(), grads_jc[2].item(),
                ])

    @torch.no_grad()
    def generate_trajectory_predictions(self, tests):
        """Evaluate NN and JC along each test's actual (ε, ε̇, T*) trajectory.

        Args:
            tests: List of TestData objects from CalibrationDataset.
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
