"""Fig. 21: the SM phase diagram (fig. 4 of arXiv:1307.3536) redrawn in terms of the weak-scale couplings: x axis
x = lambda_0 - lambda_c(y0_best), y axis y_0 = y_t(M_t), with lambda_0 = lambda(M_t).

lambda_c(y_0) is the linearised stability bound, eq. (2.42) of the paper; on the x axis it is always evaluated at the
best-fit y_0 = 0.93690, so x is lambda_0 shifted by a constant. The figure shows contours of
u_stab = lambda_0 - lambda_c(y_0) = x - 0.734 (y_0 - 0.93690), eq. (2.44): u_stab = 0 (solid blue) and
|u_stab| = 10^-1, 10^-2 (dashed blue). These are tilted lines, parallel to the linearised stability bound. Also shown
are the 68% and 95% CL ellipses of (lambda_0, y_0).

Reads data/sm_weak_grid.npz (made by compute/sm_weak_grid.py). Writes output/sm_weak_phase_diagram_decades.pdf.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the nearcrit package

import numpy as np
import matplotlib.pyplot as plt

from nearcrit import style
from nearcrit.sm_rge import DMH, DMT, LAMC_BEST, STABILITY_FROM_LAMBDA_EFF, U_BEST, Y0_BEST, lambda_c
from nearcrit.style import LINEWIDTH_IN

style.use()

DATA = style.data_file("sm_weak_grid.npz", made_by="compute/sm_weak_grid.py")

# Colours of the phases, close to those of fig. 4 of arXiv:1307.3536.
C_STAB, C_META, C_INST, C_NOEW = "#8ff08f", "#ffff8c", "#ff9a9a", "#ff5c5c"
# The u_stab contours: a bright blue, so that they are not taken for the (black) phase boundaries.
C_LAMC = "#0039e6"


def load():
    """The grids of both panels, {"wide": {...}, "zoom": {...}}."""
    data = np.load(DATA, allow_pickle=False)
    return {p: {k[len(p) + 1:]: data[k] for k in data.files if k.startswith(p + "_")} for p in ("wide", "zoom")}


def sm_ellipse(delta_chi2=2.30, n=200):
    """CL region of (u, y_0) from eqs. (55) and (57), propagating the errors of M_t, alpha_3, M_h linearly."""
    # Jacobian of (55), (57) with respect to (M_t, alpha_3 in units of its error, M_h).
    J = np.array([[-0.00004, 0.0, 0.00206],
                  [0.00556, -0.00042, 0.0]])
    C = J @ np.diag([DMT**2, 1.0, DMH**2]) @ J.T
    L = np.linalg.cholesky(C)
    phi = np.linspace(0, 2 * np.pi, n)
    dx = np.sqrt(delta_chi2) * L @ np.array([np.cos(phi), np.sin(phi)])
    return U_BEST + dx[0], Y0_BEST + dx[1]


def draw_panel(ax, d):
    """Fill the phases of one panel (see nearcrit/sm_rge.py for the criteria).

    The Planck-scale dominated region of fig. 4 is not drawn: in these coordinates it is a sliver along the
    stability edge, narrower than a grid cell, because lambda(M_Pl) varies ~16 times faster than lambda_0 there.
    """
    U, Y = np.meshgrid(d["u"], d["y0"])
    lo, hi = -1e9, 1e9
    min_lam = d["min_lam_eff"] if STABILITY_FROM_LAMBDA_EFF else d["min_lam"]
    min_lam = np.where(np.isnan(min_lam), hi, min_lam)  # lambda ran into a Landau pole: positive
    ax.set_facecolor(C_STAB)
    ax.contourf(U, Y, min_lam, levels=[lo, 0], colors=[C_META])
    ax.contourf(U, Y, d["log10_p0"], levels=[0, hi], colors=[C_INST])

    # No EW vacuum: lambda_0 < 0.
    ax.axvspan(-hi, -LAMC_BEST, color=C_NOEW, lw=0, zorder=2.5)

    # Phase boundaries, drawn over the lambda_c bands so they stay visible through them.
    kw = dict(colors="k", linewidths=0.8, zorder=2.8)
    ew = U > -LAMC_BEST
    ax.contour(U, Y, np.where(ew, min_lam, np.nan), levels=[0], **kw)
    ax.contour(U, Y, np.where(ew, d["log10_p0"], np.nan), levels=[0], **kw)
    ax.axvline(-LAMC_BEST, color="k", lw=0.8, zorder=2.8)


def u_stab(x, y0):
    """u_stab = lambda_0 - lambda_c(y_0), eq. (2.44), at the point (x, y_0) of the plot."""
    return x + LAMC_BEST - lambda_c(y0)


def draw_decades(ax, exponents, labels):
    """Contours u_stab = 0 (solid) and u_stab = +-10^k for k in `exponents` (dashed), each labelled alongside.

    The contours are straight lines, x = u_stab + 0.734 (y_0 - y0_best), drawn only where lambda_0 > 0. The label of
    the u_stab = v line sits next to it at y_0 = labels[v][0], on its upper-left ("above") or lower-right ("below")
    side, labels[v][1]. In the wide panel only +-10^-1 are drawn, since the tilted +-10^-2 lines merge with
    u_stab = 0 there; likewise +-10^-3 in the zoom.
    """
    x0, x1 = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    X, Y = np.meshgrid(np.linspace(x0, x1, 401), np.linspace(y_lo, y_hi, 401))
    U = np.where(X > -LAMC_BEST, u_stab(X, Y), np.nan)  # only where there is an EW vacuum (lambda_0 > 0)
    levels = sorted([0.0] + [sgn * 10.0**k for k in exponents for sgn in (-1, 1)])
    ax.contour(X, Y, U, levels=levels, colors=C_LAMC, zorder=2.7,
               linewidths=[1.2 if v == 0 else 0.7 for v in levels],
               linestyles=["-" if v == 0 else (0, (4, 2)) for v in levels])
    angle = np.degrees(np.arctan2(1.0, 0.734))  # direction of the lines in data coordinates
    for v in levels:
        y, side = labels[v]
        s = r"$u_{\rm stab}=0$" if v == 0 else rf"${'-' if v < 0 else ''}10^{{{int(round(np.log10(abs(v))))}}}$"
        ax.text(v + 0.734 * (y - Y0_BEST), y, s, fontsize=8, color=C_LAMC, ha="center",
                va="bottom" if side == "above" else "top", rotation=angle, rotation_mode="anchor",
                transform_rotates_text=True, zorder=3)


# Per panel: the exponents k of the |u_stab| = 10^k contours, and where each contour is labelled (see draw_decades).
DECADES = {
    "wide": ((-1,), {-0.1: (1.17, "below"), 0.0: (0.84, "below"), 0.1: (0.85, "below")}),
    "zoom": ((-2,), {-0.01: (0.965, "above"), 0.0: (0.89, "above"), 0.01: (0.97, "below")}),
}


def plot_weak(data):
    """Draw both panels. Returns (fig, (ax_wide, ax_zoom)) so that data can be overlaid."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(LINEWIDTH_IN, 2.9))

    for ax, name in ((ax1, "wide"), (ax2, "zoom")):
        d = data[name]
        draw_panel(ax, d)
        ax.set_xlim(d["u"][0], d["u"][-1])
        ax.set_ylim(d["y0"][0] if name == "zoom" else 0, d["y0"][-1])
        draw_decades(ax, *DECADES[name])
        ax.set_xlabel(r"$\lambda_0 - \lambda_c(y_0(M_t))$")
    for dchi2, color in ((5.99, "0.6"), (2.30, "0.25")):  # 95% and 68% CL
        ax2.fill(*sm_ellipse(dchi2), color=color, lw=0, zorder=3)
    ax2.annotate("SM best fit", xy=(U_BEST - 0.0015, Y0_BEST + 0.004), xytext=(-0.052, 0.956), ha="center", va="center",
                 fontsize=9, arrowprops=dict(arrowstyle="-|>", color="k", lw=0.5, mutation_scale=5), zorder=3)

    labels1 = [(0.12, 0.45, "Stability", 0), (-0.05, 1.12, "Instability", 0),
               (-0.168, 0.62, "No EW vacuum", 90)]
    for x, y, s, rot in labels1:
        ax1.text(x, y, s, ha="center", va="center", fontsize=9, rotation=rot)
    # The metastable band is too thin here for its label, which sits in the stable region with an arrow instead.
    ax1.annotate("Metastability", xy=(0.0, 0.96), xytext=(0.0, 0.45), ha="center", va="center", fontsize=9,
                 rotation=90, arrowprops=dict(arrowstyle="-|>", color="k", lw=0.5, mutation_scale=5), zorder=3)
    labels2 = [(0.045, 0.89, "Stability", 0), (-0.045, 0.995, "Instability", 0),
               (-0.056, 0.895, "Metastability", 42)]
    for x, y, s, rot in labels2:
        ax2.text(x, y, s, ha="center", va="center", fontsize=9, rotation=rot)
    ax1.set_ylabel(r"$y_0$")
    ax1.set_yticks(np.arange(0, 1.26, 0.25), [rf"${v:.2f}$" for v in np.arange(0, 1.26, 0.25)])
    ax2.set_yticks([0.90, 0.95, 1.00], [r"$0.90$", r"$0.95$", r"$1.00$"])
    fig.tight_layout()
    return fig, (ax1, ax2)


if __name__ == "__main__":
    fig, (ax_wide, ax_zoom) = plot_weak(load())
    # Overlay your own points here, e.g.
    #   ax_zoom.plot(my_u, my_y0, "o", color="C4", ms=3)
    style.savefig(fig, "sm_weak_phase_diagram_decades.pdf")
