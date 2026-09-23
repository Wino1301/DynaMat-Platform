"""Shared publication figure theme for the JC-PINN notebooks.

The look is distilled from the aggregate SHPB response figure in
``Aggregate_Calibration_Response.ipynb``: the ``tableau-colorblind10``
palette on a whitesmoke canvas with white axes, 30/26/24 pt typography,
and a line-weight hierarchy that encodes epistemic status —

- individual runs: thin, gray, translucent context (:data:`RUNS_KW`),
- model overlays: intermediate weight (:data:`MODEL_KW`),
- experimental median: heaviest stroke (:data:`MEDIAN_KW`), continued
  dashed and band-less past the gating mask (:data:`EXTRAP_KW`).

Figures export at two physical print widths (:data:`SIZES_MM`), and the
line weights are picked **per size** — a uniform scale-down left the
half-width variant illegible — so every keyword pack is keyed by size
name.  The rcParams live in ``dynamat_figures.mplstyle`` next to this
module; the layered curve encoding cannot be expressed as rcParams, so it
lives here.

Usage, from a notebook whose working directory is this one::

    import figstyle

    def draw(size):
        fig, ax = plt.subplots()
        ax.plot(x, y, **figstyle.RUNS_KW[size], label="Individual experiments")
        ax.plot(g, med, color="tab:red", **figstyle.MEDIAN_KW[size], label="median")
        fig.tight_layout()
        return fig

    figstyle.save_fig(draw, "notebook-title-figure-title", out_dir)
    plt.show()
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt

STYLE_PATH = Path(__file__).with_name("dynamat_figures.mplstyle")

# Print widths.  A standard one-column A4 document: 210 mm page minus 25 mm
# margins each side leaves a 160 mm text block; "half" is a half-width float.
A4_TEXT_WIDTH_MM = 160.0
# The one sanctioned departure from the landscape canvas: 3D axes need a
# square frame or the projection collapses under the theme typography.
FIGSIZE_SQUARE = (10.0, 10.0)
SIZES_MM = {"full": A4_TEXT_WIDTH_MM, "half": A4_TEXT_WIDTH_MM / 2}
PNG_PPI = 600  # raster print resolution at the target width (line-art grade)
_MM_PER_IN = 25.4

# Layered curve encoding, keyed by export size.  The weights were calibrated
# by eye against the printed sizes (2026-08-19, three rounds — landing on
# half = full + 0.5); extrapolated and model weights interpolate the same
# hierarchy: runs < model < median, with the extrapolated continuation
# dashed and slightly lighter than its median.
RUNS_KW = {
    "full": {"color": "0.6", "lw": 2.5, "alpha": 0.5},
    "half": {"color": "0.6", "lw": 3.0, "alpha": 0.5},
}
MEDIAN_KW = {
    "full": {"lw": 3.0},
    "half": {"lw": 3.5},
}
EXTRAP_KW = {
    "full": {"lw": 2.5, "ls": "--", "alpha": 0.7},
    "half": {"lw": 3.0, "ls": "--", "alpha": 0.7},
}
MODEL_KW = {
    "full": {"lw": 2.75},
    "half": {"lw": 3.25},
}
BAND_ALPHA = 0.25  # fill_between alpha for a ±1σ band, same color as its median


def context():
    """Style context applying the publication theme without leaking rcParams."""
    return plt.style.context(str(STYLE_PATH))


def save_fig(draw, stem, out_dir, sizes=("full", "half")):
    """Export ``draw(size)`` as ``<out_dir>/<stem>-<size>.svg`` + ``.png``.

    Stem convention: ``<notebook title>-<figure title>``.  *draw* is called
    once per size inside :func:`context` and must return the finished figure,
    styled with this module's per-size keyword packs.  Each figure is drawn
    at the theme's canvas size and scaled uniformly to the target width from
    :data:`SIZES_MM`: the SVG (text kept as text) gets its declared
    width/height rewritten to the target millimetres, and the PNG is
    rasterized with enough pixels to print at :data:`PNG_PPI` at that width
    and carries :data:`PNG_PPI` in its ``pHYs`` metadata.
    No ``bbox_inches='tight'`` — the declared sizes stay exact.

    The figures are left open so a trailing ``plt.show()`` displays every
    size variant for inspection.
    """
    out_dir = Path(out_dir)
    for size in sizes:
        with context():
            fig = draw(size)
        fig_w, fig_h = fig.get_size_inches()
        width_mm = SIZES_MM[size]
        width_in = width_mm / _MM_PER_IN
        with plt.rc_context({"svg.fonttype": "none", "savefig.facecolor": "whitesmoke"}):
            png_path = out_dir / f"{stem}-{size}.png"
            # The rasterization dpi scales the canvas to the target width; the
            # pil_kwargs dpi is what lands in the PNG pHYs chunk, so the file
            # is labelled at the print resolution rather than the canvas one.
            fig.savefig(png_path, dpi=PNG_PPI * width_in / fig_w,
                        pil_kwargs={"dpi": (PNG_PPI, PNG_PPI)})
            svg_path = out_dir / f"{stem}-{size}.svg"
            fig.savefig(svg_path)
        _resize_svg(svg_path, width_mm, width_mm * fig_h / fig_w)
        print(f"saved {png_path}")
        print(f"saved {svg_path}")


def _resize_svg(path, width_mm, height_mm):
    """Rewrite an SVG root's declared size; the viewBox keeps the drawing."""
    svg = path.read_text(encoding="utf-8")
    svg = re.sub(r'width="[^"]+"', f'width="{width_mm:g}mm"', svg, count=1)
    svg = re.sub(r'height="[^"]+"', f'height="{height_mm:g}mm"', svg, count=1)
    path.write_text(svg, encoding="utf-8")
