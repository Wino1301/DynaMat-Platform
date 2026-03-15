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
        network: Trained JCPINNNetwork.
        jc_layer: Trained JCParameterLayer.
        output_dir: Path for writing CSV outputs.
        device: Torch device.
    """

    def __init__(self, network, jc_layer, output_dir, device="cpu"):
        self.network = network
        self.jc_layer = jc_layer
        self.output_dir = Path(output_dir) / "surfaces"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)

    def generate_all(
        self,
        eps_range=(0.0, 0.5),
        edot_range=(500.0, 5000.0),
        Tstar_range=(0.0, 0.3),
    ):
        """Generate all surface CSVs."""
        self.generate_sigma_vs_eps(eps_range, edot_range)
        self.generate_sigma_vs_edot(eps_range, edot_range)
        self.generate_residual_surface(eps_range, edot_range, Tstar_range)
        self.generate_sensitivity(eps_range, edot_range, Tstar_range)

    @torch.no_grad()
    def generate_sigma_vs_eps(self, eps_range, edot_range, n_eps=200, n_rates=5):
        """σ vs ε curves at fixed rates, T*=0."""
        eps_np = np.linspace(eps_range[0] + 1e-4, eps_range[1], n_eps)
        rates = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_rates)

        path = self.output_dir / "sigma_vs_eps.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["strain"] + [f"sigma_nn_{r:.0f}" for r in rates] + [f"sigma_jc_{r:.0f}" for r in rates]
            writer.writerow(header)

            for i, e in enumerate(eps_np):
                row = [e]
                for r in rates:
                    eps_t = torch.tensor([e], dtype=torch.float32, device=self.device)
                    edot_t = torch.tensor([r], dtype=torch.float32, device=self.device)
                    Ts_t = torch.zeros(1, dtype=torch.float32, device=self.device)
                    row.append(self.network(eps_t, edot_t, Ts_t).item())
                for r in rates:
                    eps_t = torch.tensor([e], dtype=torch.float32, device=self.device)
                    edot_t = torch.tensor([r], dtype=torch.float32, device=self.device)
                    Ts_t = torch.zeros(1, dtype=torch.float32, device=self.device)
                    row.append(self.jc_layer(eps_t, edot_t, Ts_t).item())
                writer.writerow(row)

    @torch.no_grad()
    def generate_sigma_vs_edot(self, eps_range, edot_range, n_strains=5, n_edot=50):
        """σ vs ε̇ curves at fixed strains, T*=0."""
        strains = np.linspace(eps_range[0] + 0.01, eps_range[1], n_strains)
        edots = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_edot)

        path = self.output_dir / "sigma_vs_edot.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["strain_rate"] + [f"sigma_nn_eps{e:.2f}" for e in strains] + [f"sigma_jc_eps{e:.2f}" for e in strains]
            writer.writerow(header)

            for ed in edots:
                row = [ed]
                for e in strains:
                    eps_t = torch.tensor([e], dtype=torch.float32, device=self.device)
                    edot_t = torch.tensor([ed], dtype=torch.float32, device=self.device)
                    Ts_t = torch.zeros(1, dtype=torch.float32, device=self.device)
                    row.append(self.network(eps_t, edot_t, Ts_t).item())
                for e in strains:
                    eps_t = torch.tensor([e], dtype=torch.float32, device=self.device)
                    edot_t = torch.tensor([ed], dtype=torch.float32, device=self.device)
                    Ts_t = torch.zeros(1, dtype=torch.float32, device=self.device)
                    row.append(self.jc_layer(eps_t, edot_t, Ts_t).item())
                writer.writerow(row)

    @torch.no_grad()
    def generate_residual_surface(self, eps_range, edot_range, Tstar_range,
                                   n_eps=50, n_edot=50):
        """2D grid of (σ̂ − σ_JC) at T*=0."""
        eps_np = np.linspace(eps_range[0] + 1e-4, eps_range[1], n_eps)
        edots = np.logspace(np.log10(max(edot_range[0], 1.0)), np.log10(edot_range[1]), n_edot)

        path = self.output_dir / "residual_surface.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["strain", "strain_rate", "sigma_nn", "sigma_jc", "residual"])

            for e in eps_np:
                for ed in edots:
                    eps_t = torch.tensor([e], dtype=torch.float32, device=self.device)
                    edot_t = torch.tensor([ed], dtype=torch.float32, device=self.device)
                    Ts_t = torch.zeros(1, dtype=torch.float32, device=self.device)
                    s_nn = self.network(eps_t, edot_t, Ts_t).item()
                    s_jc = self.jc_layer(eps_t, edot_t, Ts_t).item()
                    writer.writerow([e, ed, s_nn, s_jc, s_nn - s_jc])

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
