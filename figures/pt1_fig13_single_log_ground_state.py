"""Fig. 13: the (a, lambda_l) phase diagram of the single-log potential (4.8),
V / (mu_I^4 / 4) = lambda_l (-a x^2 + x^4 ln x), and the ground state along lambda_l = 1.

Writes output/1d_example_running_1_E0.pdf."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the nearcrit package

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from nearcrit import style
from nearcrit.style import LINEWIDTH_IN, set_xlabel_right, set_ylabel_top
from nearcrit.toy_running import (
    A_PM_STYLE, CONTOUR_COLOR, EXTREMA_LINE_STYLE, GS_HEIGHT_IN, HATCH_COLOR, hatch_legend_handles,
    N_EXTREMA_HATCHES, PHASE_ALPHA, PHASE_COLOR_NGS, a_crit_1st_single_log, a_crit_cont_single_log, single_log_minima,
    single_log_n_extrema, single_log_phase_rgb, TRANSITION_STYLE,
)

style.use(amsmath=True)
plt.rcParams["hatch.linewidth"] = 0.3

# lambda_l = 0, where V vanishes identically: the edge of the NGS region, which is not a first-order transition (at
# finite a it is the single point m_h0^2 = lambda_l = 0), so it gets a style of its own.
LAMBDA_ZERO_STYLE = dict(color="k", lw=1.2, ls=(0, (6, 2, 1.5, 2)))


def set_a_ticks(ax):
    """Ticks at a_crit,cont = -e^{-3/2} (the spinodal), a_crit,1st = F(e^{-1/2}) = -1/(2e) (the transition) and 0, the
    first two labels pushed apart (they are close), and the a label."""
    ax.set_xticks([a_crit_cont_single_log, a_crit_1st_single_log, 0],
                  [r"$a_\text{crit,cont}$", r"$a_\text{crit,1st}$", r"$0$"])
    ax.get_xticklabels()[0].set_ha("right")
    ax.get_xticklabels()[1].set_ha("left")
    set_xlabel_right(ax, r"$a$")


def plot_single_log_ground_state(a_range, lam_contour, filename, lam_lim=(-0.6, 1.3), color=CONTOUR_COLOR, n_a=4001):
    """The (a, lambda_l) phase diagram with the line lambda_l = lam_contour, a in a_range, and the ground state along
    it. Every panel spans a_range, so the contour runs across the whole phase diagram."""
    dh = 0.2  # the second row of the line legend
    height = GS_HEIGHT_IN - 2.1 + dh  # the circle figure without its bottom row, plus that legend row
    axes = plt.figure(figsize=(LINEWIDTH_IN, height)).subplot_mosaic([["PD", "x"], ["E", "dE"]])
    fig = axes["PD"].figure
    axPD, axX, axE, axdE = (axes[k] for k in ("PD", "x", "E", "dE"))

    # Phase diagram. V = lambda_l V4p8(x, a): the extrema at x > 0 depend on a alone (minima and maxima swap with the
    # sign of lambda_l), so every boundary is vertical. For lambda_l > 0 the ground state jumps at a_crit,1st; for
    # lambda_l < 0 there is none (NGS).
    a_lim = a_range
    (a_lo, a_hi), (lam_lo, lam_hi) = a_lim, lam_lim
    phase_rects = [
        ((a_lo, a_hi), (lam_lo, 0), 1 - PHASE_ALPHA * (1 - PHASE_COLOR_NGS)),
        ((a_lo, a_crit_1st_single_log), (0, lam_hi), single_log_phase_rgb(False)),
        ((a_crit_1st_single_log, a_hi), (0, lam_hi), single_log_phase_rgb(True)),
    ]
    extrema_rects = [((a_lo, a_crit_cont_single_log), 0), ((a_crit_cont_single_log, 0), 2), ((0, a_hi), 1)]
    for (a0, a1), (l0, l1), rgb in phase_rects:
        axPD.fill([a0, a1, a1, a0], [l0, l0, l1, l1], color=rgb, lw=0, zorder=0)
    for (a0, a1), n in extrema_rects:
        axPD.fill([a0, a1, a1, a0], [lam_lo, lam_lo, lam_hi, lam_hi], facecolor="none", edgecolor=HATCH_COLOR,
                  hatch=N_EXTREMA_HATCHES[n], lw=0, zorder=0.5)
    axPD.plot([0, 0], lam_lim, **EXTREMA_LINE_STYLE)  # x = 0 turns from minimum to maximum
    axPD.plot([a_crit_cont_single_log] * 2, lam_lim, **A_PM_STYLE)  # spinodal: metastable minimum and maximum
    axPD.plot([a_crit_1st_single_log] * 2, [0, lam_hi], color="k", lw=1.5)  # first order, I <-> II
    axPD.plot(a_lim, [0, 0], zorder=2, **LAMBDA_ZERO_STYLE)  # lambda_l = 0: the edge of the region with no ground state
    # the contour, with a dot at its start and an arrow showing its direction (as draw_contour)
    a_line = np.array(a_range)
    axPD.plot(a_line, [lam_contour, lam_contour], color=color, lw=1.5)
    axPD.plot(a_line[0], lam_contour, "o", color=color, ms=3.5, zorder=4, clip_on=False)  # on the left edge
    a_arrow = a_line[0] + 0.8 * np.diff(a_line)[0]  # in phase II, clear of the boundaries
    axPD.annotate("", xy=(a_arrow, lam_contour), xytext=(a_arrow - 1e-3, lam_contour),
                  arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=10))
    set_a_ticks(axPD)
    axPD.set_yticks([0, lam_contour], [r"$0$", rf"${lam_contour:g}$"])
    axPD.set_xlim(a_lim)
    axPD.set_ylim(lam_lim)
    set_ylabel_top(axPD, r"$\lambda_\text{l}$")

    # Along the contour, against a: E0 = lambda_l e0(a), dE0/da = lambda_l e0'(a)
    a = np.linspace(*a_range, n_a)
    ground, meta, in_II = single_log_minima(a)
    scales = (1, lam_contour, lam_contour)  # x, E0, dE0/da from x, e0, e0'
    i_FO = np.searchsorted(a, a_crit_1st_single_log)  # the ground state jumps here
    panels = ((axX, r"$x_\text{min}$"), (axE, r"$E_0$"), (axdE, r"$\partial E_0/\partial a$"))
    for k, (ax, label) in enumerate(panels):
        ax.plot(np.insert(a, i_FO, np.nan), np.insert(scales[k] * ground[k], i_FO, np.nan), color=color, lw=1.5,
                zorder=3)
        ax.plot(np.insert(a, i_FO, np.nan), np.insert(scales[k] * meta[k], i_FO, np.nan), color=color, lw=1.2,
                ls=(0, (1, 1.5)), zorder=2.5)
        lo, hi = np.nanmin(scales[k] * ground[k]), np.nanmax(scales[k] * ground[k])
        if ax is axE:  # include the metastable minimum, above 0
            hi = np.nanmax(scales[k] * meta[k])
        lo, hi = min(lo, 0), max(hi, 0)
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        if ax is axE:  # room above 0 for its tick label, clear of the y label at the top
            ax.set_ylim(lo - pad, max(hi + pad, -0.15 * lo))
        if ax is axdE:
            ax.set_ylabel(label, labelpad=2)
        else:
            set_ylabel_top(ax, label)
        # Background: phase colour and hatching by the number of extrema, and lines where these change
        a_edges = np.array([a_range[0], a_crit_cont_single_log, a_crit_1st_single_log, 0, a_range[1]])
        for a_from, a_to in zip(a_edges[:-1], a_edges[1:]):
            a_mid = 0.5 * (a_from + a_to)
            ax.axvspan(a_from, a_to, color=single_log_phase_rgb(a_mid > a_crit_1st_single_log), lw=0, zorder=0)
            ax.axvspan(a_from, a_to, facecolor="none", edgecolor=HATCH_COLOR,
                       hatch=N_EXTREMA_HATCHES[single_log_n_extrema(a_mid)], lw=0, zorder=0.5)
        ax.axvline(a_crit_cont_single_log, zorder=1, **A_PM_STYLE)
        ax.axvline(0, zorder=1, **EXTREMA_LINE_STYLE)
        ax.axvline(a_crit_1st_single_log, zorder=2, **TRANSITION_STYLE["first"])
        ax.axhline(0, color="gray", lw=0.5, zorder=1)
        ax.set_xlim(a_range)
        ax.set_yticks([0], [r"$0$"])
        set_a_ticks(ax)
    x_top = 1.08 * np.nanmax(ground[0])
    axX.set_ylim(-0.05 * x_top, x_top)
    axX.set_yticks([0, np.exp(-0.5)], [r"$0$", r"$e^{-1/2}$"])  # where x jumps to at the transition

    fig.tight_layout(rect=(0, 0, 1, 1 - (0.79 + dh) / height))  # the legends take the top 0.79 + dh in
    line_handles = [
        Line2D([], [], color=color, lw=1.5, label=rf"Contour ($\lambda_\text{{l}} = {lam_contour:g}$)"),
        Line2D([], [], color=color, lw=1.2, ls=(0, (1, 1.5)), label="Metastable minimum"),
        Line2D([], [], **{**TRANSITION_STYLE["first"], "lw": 1.5}, label="First-order transition"),
        Line2D([], [], **LAMBDA_ZERO_STYLE, label="Quantum phase–NGS boundary"),
    ]
    fig.legend(handles=line_handles, loc="upper center", fontsize=9, frameon=False, ncol=2, handlelength=2.5,
               columnspacing=1.5, bbox_to_anchor=(0.5, 1.0))
    phase_handles = [Patch(color=single_log_phase_rgb(False), label="I"), Patch(color=single_log_phase_rgb(True), label="II"),
                     Patch(color=1 - PHASE_ALPHA * (1 - PHASE_COLOR_NGS), label="NGS")]
    fig.legend(handles=phase_handles, loc="upper right", fontsize=9, frameon=False, ncol=3, columnspacing=1.0,
               title="Quantum phase", title_fontsize=9, bbox_to_anchor=(0.42, 1 - (0.28 + dh) / height))
    fig.legend(handles=hatch_legend_handles()[:3], loc="upper left", fontsize=9, frameon=False, ncol=3,
               columnspacing=1.0, handleheight=1.4, title="Number of nontrivial extrema", title_fontsize=9,
               bbox_to_anchor=(0.5, 1 - (0.28 + dh) / height))
    style.savefig(fig, filename)


plot_single_log_ground_state((-0.3, 0.12), 1.0, "1d_example_running_1_E0.pdf")
