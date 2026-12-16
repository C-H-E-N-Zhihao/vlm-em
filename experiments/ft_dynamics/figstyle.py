"""Shared matplotlib style and output folder for the paper figures (paper_figs.py, appendix_figs.py). CPU only."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .gatelib import RES  # noqa: E402

OUT = RES / "paper_figs"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference categorical slots 1-4, fixed order
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "serif"})
