"""Plot full-range probability-density histograms of localization errors."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.ticker import ScalarFormatter
import numpy as np


def plot_error_pdf(errors_by_method, scene_label, snr_db, output_stem):
    """Save one method's error histogram as a vector PDF and a 600-dpi PNG.

    ``errors_by_method`` contains exactly one of Vanilla, Contextual, LRMC,
    or Homotopy and its nonempty 1-D array of errors in metres. All samples must be
    finite and nonnegative; none are filtered. Bins are selected by NumPy's
    auto rule (Freedman--Diaconis and Sturges) over that method's full error range.
    Constant positive samples use the Sturges bin count over the same range.
    An all-zero data set uses one unit-width bin starting at zero.

    ``output_stem`` is a path without the PDF/PNG extension. The return value
    maps ``"pdf"`` and ``"png"`` to the saved pathlib.Path objects.
    """
    colors = {
        "Vanilla": "#0072B2",
        "Contextual": "#E69F00",
        "LRMC": "#009E73",
        "Homotopy": "#D55E00",
    }
    if len(errors_by_method) != 1:
        raise ValueError("Plot exactly one method per histogram")

    name, values = next(iter(errors_by_method.items()))
    if name not in colors:
        raise ValueError(f"Unknown method label: {name}")
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} errors must be a nonempty 1-D array")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{name} errors must be finite and nonnegative")
    snr_db = float(snr_db)
    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite")

    maximum = float(np.max(values))
    upper = maximum if maximum > 0 else 1.0
    edges = np.histogram_bin_edges(values, bins="auto", range=(0.0, upper))
    if maximum > 0 and np.ptp(values) == 0:
        bin_count = int(np.ceil(np.log2(values.size) + 1))
        edges = np.linspace(0.0, upper, bin_count + 1)
    widths = np.diff(edges)
    density = np.histogram(values, bins=edges)[0] / (values.size * widths)
    stem = Path(output_stem)
    outputs = {suffix: Path(f"{stem}.{suffix}") for suffix in ("pdf", "png")}
    stem.parent.mkdir(parents=True, exist_ok=True)

    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "font.size": 9,
        "mathtext.fontset": "stix",
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.use14corefonts": False,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.5, 2.65))
        fig.subplots_adjust(left=0.23, bottom=0.22, right=0.98, top=0.80)
        try:
            color = colors[name]
            ax.bar(edges[:-1], density, width=widths, align="edge",
                   facecolor=to_rgba(color, 0.22), edgecolor=color,
                   linewidth=0.75, zorder=3)

            ax.set(xlim=(0.0, upper), ylim=(0.0, None),
                   xlabel="Localization error (m)",
                   ylabel=r"Probability density ($\mathrm{m}^{-1}$)")
            snr_text = f"{snr_db:g}".replace("-", "\N{MINUS SIGN}")
            ax.set_title(f"{name}\n{scene_label}, SNR = {snr_text} dB", pad=7)
            ax.tick_params(direction="in", top=True, right=True,
                           length=3, width=0.7)
            for axis in (ax.xaxis, ax.yaxis):
                formatter = ScalarFormatter(useMathText=True)
                formatter.set_powerlimits((-3, 4))
                axis.set_major_formatter(formatter)
            ax.grid(axis="y", color="0.88", linewidth=0.4, zorder=0)
            fig.savefig(outputs["pdf"], format="pdf")
            fig.savefig(outputs["png"], format="png", dpi=600)
        finally:
            plt.close(fig)
    return outputs
