"""Wireframe visualization of the PINN architecture with a Johnson-Cook head.

Renders a line-only schematic of the separable-backbone SeparableNetwork
together with the parallel ParameterLayer, as defined in
``src/dynamat/models/calibration/pinn/core/network.py`` and
``parameter_layer.py``.

The schematic draws the Johnson-Cook head specifically; the layer itself
is model-agnostic since the rename and also backs Zerilli-Armstrong.

Usage:
    python tools/visualize_jc_pinn_architecture.py
    python tools/visualize_jc_pinn_architecture.py --output fig.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


# ---------------------------------------------------------------------------
# Default architecture (matches TrainingConfig defaults)
# ---------------------------------------------------------------------------

BRANCH_DIMS: Tuple[int, ...] = (32, 32)
COUPLING_DIMS: Tuple[int, ...] = (16, 16)
ACTIVATION: str = "tanh"
OUT_ACTIVATION: str = "softplus"


# Wireframe style: monochrome, thin lines, no fills.
LINE_COLOR = "#1a1a1a"
ACCENT_COLOR = "#666666"
DASH_COLOR = "#888888"
FILL = "none"


# ---------------------------------------------------------------------------
# Drawing primitives — wireframe only (no fills)
# ---------------------------------------------------------------------------

def _draw_box(ax, x, y, label, *,
              width=1.6, height=0.5, fontsize=9, fontweight="normal",
              lw=1.0, ls="-"):
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=lw, linestyle=ls,
        facecolor="none", edgecolor=LINE_COLOR, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight,
            color=LINE_COLOR, zorder=4)
    return (x, y, width, height)


def _draw_line(ax, p1, p2, *, lw=0.9, ls="-", alpha=1.0,
               color=LINE_COLOR, zorder=1):
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
            color=color, linewidth=lw, linestyle=ls,
            alpha=alpha, zorder=zorder, solid_capstyle="round")


def _draw_group(ax, x, y, w, h, label=None, *, ls="--"):
    rect = Rectangle((x, y), w, h, linewidth=0.9, linestyle=ls,
                     facecolor="none", edgecolor=ACCENT_COLOR, zorder=0)
    ax.add_patch(rect)
    if label:
        ax.text(x + 0.15, y + h - 0.22, label,
                ha="left", va="top", fontsize=9, style="italic",
                color=ACCENT_COLOR)


def _branch_column(ax, x_center: float, y_top: float, y_bot: float,
                   hidden_dims: Sequence[int],
                   *, title: str, in_label: str, out_label: str,
                   activation: str, out_activation: str | None):
    """Render a vertical column showing Linear/Act layers for one sub-network."""
    layers: List[Tuple[str, str]] = [("input", in_label)]
    for h in hidden_dims:
        layers.append(("linear", f"Linear → {h}"))
        layers.append(("act", activation.capitalize()))
    layers.append(("linear", "Linear → 1"))
    if out_activation:
        layers.append(("out_act", out_activation.capitalize()))
    layers.append(("output", out_label))

    n = len(layers)
    ys = [y_top - i * (y_top - y_bot) / max(n - 1, 1) for i in range(n)]
    placed = []
    for (kind, label), y in zip(layers, ys):
        fw = "bold" if kind in ("input", "output") else "normal"
        lw = 1.4 if kind in ("input", "output") else 1.0
        ls = "-" if kind != "act" else "-"
        node = _draw_box(ax, x_center, y, label,
                         width=1.9, height=0.42, fontsize=8.5,
                         fontweight=fw, lw=lw, ls=ls)
        placed.append(node)

    # Connect sequentially
    for a, b in zip(placed[:-1], placed[1:]):
        _draw_line(ax, (a[0], a[1] - a[3] / 2), (b[0], b[1] + b[3] / 2),
                   lw=0.9)

    # Column title
    ax.text(x_center, y_top + 0.55, title,
            ha="center", va="bottom", fontsize=10.5, fontweight="bold",
            color=LINE_COLOR)
    return placed


# ---------------------------------------------------------------------------
# Main drawing
# ---------------------------------------------------------------------------

def draw(branch_dims=BRANCH_DIMS, coupling_dims=COUPLING_DIMS,
         activation=ACTIVATION, out_activation=OUT_ACTIVATION,
         save_path: Path | None = None, show: bool = True):
    # The canvas has to hold three stacks side by side -- backbone
    # (0.9-11.1), coupling delta, and the JC head -- and the axes use
    # aspect="equal", so widening xlim without widening figsize would
    # shrink everything vertically instead of spreading it out.
    fig, ax = plt.subplots(figsize=(18, 11))
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-0.5, 13)
    ax.set_aspect("equal")
    ax.axis("off")

    # ------------------ Inputs ------------------
    y_in = 12.0
    in_eps   = _draw_box(ax, 2.0,  y_in, r"$\varepsilon$",
                         width=1.2, height=0.5, fontsize=11, fontweight="bold", lw=1.4)
    in_edot  = _draw_box(ax, 6.0,  y_in, r"$\dot\varepsilon$",
                         width=1.2, height=0.5, fontsize=11, fontweight="bold", lw=1.4)
    in_Tstar = _draw_box(ax, 10.0, y_in, r"$T^*$",
                         width=1.2, height=0.5, fontsize=11, fontweight="bold", lw=1.4)
    in_jc    = _draw_box(ax, 17.2, y_in, r"$(\varepsilon,\dot\varepsilon,T^*)$",
                         width=2.2, height=0.5, fontsize=10, fontweight="bold", lw=1.4)

    # Normalization row
    y_norm = 11.45
    norm_nn = _draw_box(ax, 6.0, y_norm,
                        r"Input normalization: $\log\dot\varepsilon$, scale to [0,1]",
                        width=9.2, height=0.48, fontsize=9)
    for src in (in_eps, in_edot, in_Tstar):
        _draw_line(ax, (src[0], src[1] - src[3] / 2),
                       (src[0], norm_nn[1] + norm_nn[3] / 2), lw=0.9)

    # ------------------ Group boxes ------------------
    _draw_group(ax, 0.9, 3.9, 10.2, 7.05,
                label="Separable neural backbone")
    # Disjoint x spans: 11.5-14.7 and 15.1-19.7.  These two groups used
    # to be 11.9-15.1 and 12.8-16.2, which overlapped across 2.3 units
    # and drew the whole coupling stack on top of the JC stack.
    _draw_group(ax, 11.5, 3.9, 3.2, 7.05,
                label="Coupling δ")
    _draw_group(ax, 15.1, 0.4, 4.6, 10.6,
                label="JC physics layer")

    # ------------------ Three branch columns ------------------
    y_top_branch = 10.35
    y_bot_branch = 4.5
    b_eps = _branch_column(ax, 2.0, y_top_branch, y_bot_branch, branch_dims,
                           title=r"$f_\varepsilon(\varepsilon)$",
                           in_label=r"$\tilde\varepsilon$",
                           out_label=r"$f_\varepsilon$",
                           activation=activation, out_activation=out_activation)
    b_edot = _branch_column(ax, 6.0, y_top_branch, y_bot_branch, branch_dims,
                            title=r"$f_{\dot\varepsilon}(\dot\varepsilon)$",
                            in_label=r"$\widetilde{\log\dot\varepsilon}$",
                            out_label=r"$f_{\dot\varepsilon}$",
                            activation=activation, out_activation=out_activation)
    b_Tstar = _branch_column(ax, 10.0, y_top_branch, y_bot_branch, branch_dims,
                             title=r"$f_T(T^*)$",
                             in_label=r"$\tilde T^*$",
                             out_label=r"$f_T$",
                             activation=activation, out_activation=out_activation)

    # Connect norm → branch inputs
    for col_in in (b_eps[0], b_edot[0], b_Tstar[0]):
        _draw_line(ax, (col_in[0], norm_nn[1] - norm_nn[3] / 2),
                       (col_in[0], col_in[1] + col_in[3] / 2), lw=0.9)

    # ------------------ Coupling network column ------------------
    coup_x = 13.1
    coup_layers: List[Tuple[str, str]] = [
        ("input", r"$(\tilde\varepsilon,\widetilde{\log\dot\varepsilon},\tilde T^*)$")
    ]
    for h in coupling_dims:
        coup_layers.append(("linear", f"Linear → {h}"))
        coup_layers.append(("act", activation.capitalize()))
    coup_layers.append(("linear", "Linear → 1"))
    coup_layers.append(("output", r"$\delta$"))

    n = len(coup_layers)
    ys = [y_top_branch - i * (y_top_branch - y_bot_branch) / max(n - 1, 1) for i in range(n)]
    coup_nodes = []
    for (kind, label), y in zip(coup_layers, ys):
        fw = "bold" if kind in ("input", "output") else "normal"
        lw = 1.4 if kind in ("input", "output") else 1.0
        node = _draw_box(ax, coup_x, y, label,
                         width=2.6, height=0.42, fontsize=8.5,
                         fontweight=fw, lw=lw)
        coup_nodes.append(node)
    for a, b in zip(coup_nodes[:-1], coup_nodes[1:]):
        _draw_line(ax, (a[0], a[1] - a[3] / 2), (b[0], b[1] + b[3] / 2), lw=0.9)
    ax.text(coup_x, y_top_branch + 0.55, r"$\delta(\varepsilon,\dot\varepsilon,T^*)$",
            ha="center", va="bottom", fontsize=10.5, fontweight="bold",
            color=LINE_COLOR)

    # Norm → coupling input
    _draw_line(ax, (norm_nn[0] + norm_nn[2] / 2, norm_nn[1]),
                   (coup_x - coup_nodes[0][2] / 2, coup_nodes[0][1]), lw=0.9)

    # ------------------ Multiplicative combine & sum ------------------
    y_mul = 3.6
    mul_node = _draw_box(ax, 6.0, y_mul,
                         r"$\otimes$   backbone = $f_\varepsilon \cdot f_{\dot\varepsilon} \cdot f_T$",
                         width=7.4, height=0.55, fontsize=10, fontweight="bold", lw=1.2)
    for b_last in (b_eps[-1], b_edot[-1], b_Tstar[-1]):
        _draw_line(ax, (b_last[0], b_last[1] - b_last[3] / 2),
                       (b_last[0], mul_node[1] + mul_node[3] / 2), lw=0.9)

    y_sum = 2.7
    sum_node = _draw_box(ax, 8.5, y_sum,
                         r"$\oplus$   backbone + $\delta$",
                         width=4.0, height=0.5, fontsize=10, fontweight="bold", lw=1.2)
    _draw_line(ax, (mul_node[0] + mul_node[2] / 2, mul_node[1]),
                   (sum_node[0] - sum_node[2] / 2, sum_node[1]), lw=0.9)
    coup_out = coup_nodes[-1]
    # δ routed to + node
    _draw_line(ax, (coup_out[0], coup_out[1] - coup_out[3] / 2),
                   (coup_out[0], sum_node[1]), lw=0.9)
    _draw_line(ax, (coup_out[0], sum_node[1]),
                   (sum_node[0] + sum_node[2] / 2, sum_node[1]), lw=0.9)

    # Output activation + final σ̂
    y_outact = 1.8
    outact_node = _draw_box(ax, 8.5, y_outact,
                            f"Output activation: {out_activation.capitalize()}",
                            width=4.4, height=0.48, fontsize=9.5, lw=1.0)
    _draw_line(ax, (sum_node[0], sum_node[1] - sum_node[3] / 2),
                   (outact_node[0], outact_node[1] + outact_node[3] / 2), lw=0.9)

    y_sigma = 0.8
    sigma_nn = _draw_box(ax, 8.5, y_sigma,
                         r"$\hat\sigma_{\mathrm{NN}}$  (MPa)",
                         width=3.0, height=0.55, fontsize=11, fontweight="bold", lw=1.6)
    _draw_line(ax, (outact_node[0], outact_node[1] - outact_node[3] / 2),
                   (sigma_nn[0], sigma_nn[1] + sigma_nn[3] / 2), lw=1.2)

    # ------------------ JC physics branch ------------------
    jc_x = 17.4
    jc_raw = _draw_box(ax, jc_x, 10.2,
                       r"Raw $\delta \in \mathbb{R}^5$  (trainable)",
                       width=3.6, height=0.5, fontsize=9, lw=1.0)
    jc_sig = _draw_box(ax, jc_x, 9.1,
                       r"$\theta = \theta_{\min}+(\theta_{\max}-\theta_{\min})\,\sigma(\delta)$",
                       width=4.0, height=0.55, fontsize=9, lw=1.0)
    jc_params = _draw_box(ax, jc_x, 7.9,
                          r"$A,\ B,\ n,\ C,\ m$",
                          width=3.0, height=0.5, fontsize=10, fontweight="bold", lw=1.0)
    jc_eq = _draw_box(ax, jc_x, 5.4,
                      ("Johnson–Cook equation\n"
                       r"$(A+B\varepsilon^n)$" "\n"
                       r"$\times(1+C\ln(\dot\varepsilon/\dot\varepsilon_0))$"
                       "\n"
                       r"$\times(1-T^{*\,m})$"),
                      width=4.2, height=1.8, fontsize=9, lw=1.0)
    sigma_jc = _draw_box(ax, jc_x, 2.7,
                         r"$\sigma_{\mathrm{JC}}$  (MPa)",
                         width=3.0, height=0.55, fontsize=11, fontweight="bold", lw=1.6)

    _draw_line(ax, (in_jc[0], in_jc[1] - in_jc[3] / 2),
                   (jc_raw[0], jc_raw[1] + jc_raw[3] / 2), lw=0.9, ls=":")
    _draw_line(ax, (jc_raw[0], jc_raw[1] - jc_raw[3] / 2),
                   (jc_sig[0], jc_sig[1] + jc_sig[3] / 2), lw=0.9)
    _draw_line(ax, (jc_sig[0], jc_sig[1] - jc_sig[3] / 2),
                   (jc_params[0], jc_params[1] + jc_params[3] / 2), lw=0.9)
    _draw_line(ax, (jc_params[0], jc_params[1] - jc_params[3] / 2),
                   (jc_eq[0], jc_eq[1] + jc_eq[3] / 2), lw=0.9)

    # (ε, ε̇, T*) raw inputs also feed JC equation — dotted side path
    _draw_line(ax, (in_jc[0] + in_jc[2] / 2, in_jc[1]),
                   (20.0, in_jc[1]), lw=0.8, ls=":", color=DASH_COLOR)
    _draw_line(ax, (20.0, in_jc[1]), (20.0, jc_eq[1]), lw=0.8, ls=":", color=DASH_COLOR)
    _draw_line(ax, (20.0, jc_eq[1]), (jc_eq[0] + jc_eq[2] / 2, jc_eq[1]),
               lw=0.8, ls=":", color=DASH_COLOR)

    _draw_line(ax, (jc_eq[0], jc_eq[1] - jc_eq[3] / 2),
                   (sigma_jc[0], sigma_jc[1] + sigma_jc[3] / 2), lw=0.9)

    # ------------------ Physics coupling loss (NN ↔ JC) ------------------
    phys_node = _draw_box(ax, 11.5, 0.8,
                          r"Physics loss:  $\|\hat\sigma_{\mathrm{NN}} - \sigma_{\mathrm{JC}}\|$",
                          width=4.8, height=0.55, fontsize=9.5, fontweight="bold",
                          lw=1.0, ls="--")
    _draw_line(ax, (sigma_nn[0] + sigma_nn[2] / 2, sigma_nn[1]),
                   (phys_node[0] - phys_node[2] / 2, phys_node[1]),
               lw=1.0, ls="--", color=ACCENT_COLOR)
    _draw_line(ax, (sigma_jc[0] - sigma_jc[2] / 2, sigma_jc[1]),
                   (phys_node[0], phys_node[1] + phys_node[3] / 2),
               lw=1.0, ls="--", color=ACCENT_COLOR)

    # ------------------ Title ------------------
    ax.text(8.0, 12.85,
            "JC-PINN Architecture  —  Separable NN backbone + Johnson–Cook physics layer",
            ha="center", va="center", fontsize=13.5, fontweight="bold",
            color=LINE_COLOR)
    ax.text(8.0, 12.48,
            # \big / \! are LaTeX-only macros that matplotlib's mathtext
            # parser rejects outside usetex -- \left( ... \right) is the
            # portable spelling for auto-sized delimiters.
            r"$\hat\sigma = \mathrm{softplus}\left(f_\varepsilon(\varepsilon)\cdot f_{\dot\varepsilon}(\dot\varepsilon)\cdot f_T(T^*) + \delta(\varepsilon,\dot\varepsilon,T^*)\right)$",
            ha="center", va="center", fontsize=11, color=LINE_COLOR)

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=180, bbox_inches="tight",
                    facecolor="white")
        print(f"Saved: {save_path}")
    if show:
        plt.show()
    return fig


def _parse_dims(s: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x.strip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branch-dims", type=_parse_dims, default=BRANCH_DIMS,
                   help="Hidden widths for each 1D branch (comma-separated).")
    p.add_argument("--coupling-dims", type=_parse_dims, default=COUPLING_DIMS,
                   help="Hidden widths for the coupling network (comma-separated).")
    p.add_argument("--activation", default=ACTIVATION,
                   help="Hidden activation name.")
    p.add_argument("--out-activation", default=OUT_ACTIVATION,
                   help="Output activation name.")
    p.add_argument("--output", type=Path, default=None,
                   help="Path to save PNG. If omitted, only shows the figure.")
    p.add_argument("--no-show", action="store_true",
                   help="Do not call plt.show() (useful for headless runs).")
    args = p.parse_args()

    draw(branch_dims=args.branch_dims,
         coupling_dims=args.coupling_dims,
         activation=args.activation,
         out_activation=args.out_activation,
         save_path=args.output,
         show=not args.no_show)


if __name__ == "__main__":
    main()
