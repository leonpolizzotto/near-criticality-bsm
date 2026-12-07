"""Fig. 11: n^2(s, x) = s x ln x for x > 0 and both signs s = +-1. For s = -1 it has its maximum n^2 = 1/e at x = 1/e
(for s = +1 that point is its minimum, -1/e).

Writes output/1d_example_6_n2.pdf."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the nearcrit package

import numpy as np
import matplotlib.pyplot as plt

from nearcrit import style
from nearcrit.style import LINEWIDTH_IN, set_xlabel_right, set_ylabel_top

style.use()


def n2(s, x):
    """n^2 = s x ln x, for x > 0 and s = +-1."""
    if abs(s) != 1:
        raise ValueError("s must be either 1 or -1")
    out = s * x * np.log(x)
    return np.where(out >= 0, out, np.nan)   # elementwise: blank out where n^2 < 0


x = np.linspace(1e-6, 1.5, 1000)
x_star = 1 / np.e   # the extremum of n^2, where n^2 = -s/e

# A simple single-panel figure, drawn at half the line width (include with width=0.5\linewidth) so the 11 pt text
# stays the size of the body text. s = -1 is the case of interest; s = +1 is dashed and fainter.
fig, ax = plt.subplots(figsize=(0.5 * LINEWIDTH_IN, 2.2))
ax.axhline(0, color="gray", lw=0.5)
ax.plot(x, n2(-1, x), color="C0", lw=1.5, label=r"$s=-1$")
ax.plot(x, n2(+1, x), color="C0", lw=1.5, ls="--", alpha=0.45, label=r"$s=+1$")
# Dotted guides from the maximum of the s = -1 curve to the axes.
ax.plot([x_star, x_star, 0], [0, 1 / np.e, 1 / np.e], color="k", lw=0.6, ls=":", zorder=1)
ax.plot(x_star, 1 / np.e, "o", color="C0", ms=3.5)

ax.set_xlim(0, x[-1])
ax.set_ylim(-0.05, 0.62)   # room above the maximum for the legend
ax.set_xticks([x_star, 1], [r"$1/e$", r"$1$"])
ax.set_yticks([1 / np.e], [r"$1/e$"])
set_xlabel_right(ax, r"$z$")
set_ylabel_top(ax, r"$n^2$")
ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=9, handlelength=1.8, columnspacing=1.2)

fig.tight_layout()
style.savefig(fig, "1d_example_6_n2.pdf")
