"""Make the figures of "Formalizing (near-)criticality in high-energy physics", Parts I and II (here parts 1 and 2).

Figures are named by part and number, as PART:N or PART:N-M; PART alone means all figures of that part.

    python make_figures.py                 all figures, from the data in data/ (a few minutes)
    python make_figures.py 1:21 2:5-9      only these figures (Fig. 21 of part 1, Figs. 5-9 of part 2)
    python make_figures.py 2               all figures of part 2
    python make_figures.py --compute       first recompute all of data/ (about 9 hours; see README.md), then all figures
    python make_figures.py --compute 2:10  first recompute only the data of Fig. 10 of part 2, then that figure
    python make_figures.py --tests         run the tests in tests/
    python make_figures.py --no-tex        draw the text without LaTeX (also automatic if LaTeX is not installed)

Each script runs in its own process, exactly as when it is run by hand, and writes its PDFs to output/.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Each data file (in data/) and the command that computes it, in the order they depend on each other (the gallery
# points come from the zoom maps).
COMPUTE = {
    "sm_weak_grid": ["compute/sm_weak_grid.py"],
    **{name: ["compute/loop_phase_maps.py", name]
       for name in ("loop_grid_rg", "loop_grid_rg_kneg", "loop_grid_rg_mSneg", "loop_grid_rg_kneg_mSneg",
                    "loop_corner", "loop_zoom", "loop_zoom_signs")},
    "loop_gallery_points": ["compute/loop_gallery_points.py"],
    **{f"loop_contour_{name}": ["compute/loop_contours.py", name]
       for name in ("r1_k05", "r2_k05_zoom", "rm1_km1", "rm05_km05_zoom")},
}

# The data each figure (part, number) needs, including what that data is computed from (figures not listed need none).
DATA = {
    (1, 21): ["sm_weak_grid"],
    (2, 5): ["loop_grid_rg"],
    (2, 6): ["loop_corner"],
    (2, 7): ["loop_grid_rg_kneg"],
    (2, 8): ["loop_grid_rg_kneg_mSneg"],
    (2, 9): ["loop_grid_rg_mSneg"],
    (2, 10): ["loop_zoom", "loop_zoom_signs"],
    (2, 11): ["loop_zoom", "loop_zoom_signs", "loop_gallery_points"],
    (2, 12): ["loop_zoom", "loop_zoom_signs", "loop_gallery_points"],
    (2, 13): ["loop_grid_rg", "loop_contour_r1_k05"],
    (2, 14): ["loop_zoom", "loop_contour_r2_k05_zoom"],
    (2, 15): ["loop_grid_rg_kneg_mSneg", "loop_contour_rm1_km1"],
    (2, 16): ["loop_zoom_signs", "loop_contour_rm05_km05_zoom"],
}


# Each plotting script and the figures (part, number in that part) it makes, in the order of the papers.
FIGURES = {
    "pt1_fig01_quartic_phases.py": [(1, 1)],
    "pt1_fig02_phase_diagram_energy.py": [(1, 2)],
    "pt1_fig03_tilted_potential.py": [(1, 3)],
    "pt1_fig04_tilted_energy.py": [(1, 4)],
    "pt1_fig05_rg_flow.py": [(1, 5)],
    "pt1_fig06_critical_surface.py": [(1, 6)],
    "pt1_fig07_08_sextic_levels.py": [(1, 7), (1, 8)],
    "pt1_fig09_10_potential_phases.py": [(1, 9), (1, 10)],
    "pt1_fig11_n2.py": [(1, 11)],
    "pt1_fig12_single_log_extrema.py": [(1, 12)],
    "pt1_fig13_single_log_ground_state.py": [(1, 13)],
    "pt1_fig14_single_log_gallery.py": [(1, 14)],
    "pt1_fig15_H_and_G.py": [(1, 15)],
    "pt1_fig16_regions.py": [(1, 16)],
    "pt1_fig17_18_crossover.py": [(1, 17), (1, 18)],
    "pt1_fig19_circle_contour.py": [(1, 19)],
    "pt1_fig20_two_log_gallery.py": [(1, 20)],
    "pt1_fig21_sm_phase_diagram.py": [(1, 21)],
    "pt2_fig01_tree_gallery.py": [(2, 1)],
    "pt2_fig02_03_tree_atlases.py": [(2, 2), (2, 3)],
    "pt2_fig04_tree_contour.py": [(2, 4)],
    "pt2_fig05_09_loop_phase_grids.py": [(2, 5), (2, 6), (2, 7), (2, 8), (2, 9)],
    "pt2_fig10_loop_zooms.py": [(2, 10)],
    "pt2_fig11_12_loop_galleries.py": [(2, 11), (2, 12)],
    "pt2_fig13_16_loop_contours.py": [(2, 13), (2, 14), (2, 15), (2, 16)],
}
ALL = {f for figures in FIGURES.values() for f in figures}


def parse_figures(args):
    """The figures (part, number) named by arguments like 1:7, 2:5-9 or 2 (all of part 2)."""
    figures = set()
    for a in args:
        part, _, numbers = a.partition(":")
        if not numbers:
            figures |= {f for f in ALL if f[0] == int(part)}
            continue
        lo, _, hi = numbers.partition("-")
        figures |= {(int(part), n) for n in range(int(lo), int(hi or lo) + 1)}
    if unknown := figures - ALL:
        sys.exit(f"No such figure: {', '.join(f'{p}:{n}' for p, n in sorted(unknown))}")
    return figures


def run(path, *args):
    """Run one script in its own process (stops if it fails)."""
    t0 = time.time()
    print(f"--- {' '.join([str(path.relative_to(ROOT)), *args])}", flush=True)
    subprocess.run([sys.executable, str(path), *args], check=True)
    print(f"    ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("figures", nargs="*", help="figures as PART:N, PART:N-M or PART (default: all)")
    parser.add_argument("--compute", action="store_true", help="recompute the data of these figures first (slow)")
    parser.add_argument("--tests", action="store_true", help="run the tests instead")
    parser.add_argument("--no-tex", action="store_true", help="draw the text without LaTeX")
    args = parser.parse_args()
    if args.tests:
        for path in sorted((ROOT / "tests").glob("test_*.py")):
            run(path)
        sys.exit()
    wanted = parse_figures(args.figures)
    if args.compute:
        needed = {d for f in (wanted or DATA) for d in DATA.get(f, [])}
        for name, (script, *script_args) in COMPUTE.items():
            if name in needed:
                run(ROOT / script, *script_args)
    for script, figures in FIGURES.items():
        if not wanted or wanted & set(figures):
            run(ROOT / "figures" / script, *(["--no-tex"] if args.no_tex else []))
    print(f"Figures are in {ROOT / 'output'}")
