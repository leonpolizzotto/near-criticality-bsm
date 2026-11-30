# Formalizing (near-)criticality in high-energy physics: figures

Code to reproduce the figures of the two papers
- *Formalizing (near-)criticality in high-energy physics, Part I: Framework and Standard Model*
  ([arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)), referred to below as part 1;
- *Formalizing (near-)criticality in high-energy physics, Part II: Singlet extension*
  ([arXiv:YYYY.YYYYY](https://arxiv.org/abs/YYYY.YYYYY)), referred to below as part 2.

The scripts in `figures/` draw every figure of both parts, one script per figure or per small group of closely related
figures. Each script is named after the part and the figures it draws: `pt1_fig07_08_sextic_levels.py` draws Figs. 7
and 8 of part 1. The slow computations (the SM running on a grid, and the one-loop phase maps of the Higgs-singlet model)
are done by the scripts in `compute/`, whose results are stored in `data/` and committed, so the figures can be
remade in a few minutes without them.

## Installation

The code needs Python 3 (3.12 was used). The papers' figures are typeset with LaTeX (matplotlib's `text.usetex`),
which needs `latex` and `dvipng`, with the `type1cm`, `type1ec` (cm-super) and `amsmath` packages, all included in a
full TeX Live. Without LaTeX the figures are still drawn: matplotlib then typesets the text itself, in the same
Computer Modern fonts, so they look slightly different from the papers'. This happens automatically if LaTeX or one
of its packages is missing, and can be asked for with `--no-tex`.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact versions the figures were made and verified with.

## Reproducing the figures

```
python make_figures.py                 # all figures, from data/ (about 4 minutes)
python make_figures.py 1:21 2:5-9      # only some figures, as PART:NUMBER (Fig. 21 of part 1, Figs. 5-9 of part 2)
python make_figures.py 2               # all figures of part 2
python make_figures.py --compute 2:10  # recompute the data of Fig. 10 of part 2 (about 1 hour, see below), then draw it
python make_figures.py --compute       # recompute all of data/ (about 9 hours), then draw all figures
python make_figures.py --tests         # run the tests (about a minute)
python make_figures.py --no-tex        # draw the text without LaTeX (any figure script also takes --no-tex)
```

Most figures take a few seconds each. Figs. 11-12 of part 2 take about 15 s, because the gallery script evaluates the
one-loop potential at each panel's point. The first run takes longest, while LaTeX builds its cache of the labels.

The figures are written to `output/`, under the file names used in the papers' sources. Every script can also be run
on its own, from any directory, e.g. `python figures/pt1_fig21_sm_phase_diagram.py`.

## Recomputing the data

Only Fig. 21 of part 1 and Figs. 5-16 of part 2 need precomputed data. `python make_figures.py --compute P:N`
recomputes everything that Fig. N of part P needs (including the files that data is computed from) and then draws it.
The compute scripts can also be run directly, for one file at a time:

| Data file (in `data/`) | Computed by | Used by figures (part:number) | Time |
|---|---|---|---|
| `sm_weak_grid.npz` | `compute/sm_weak_grid.py` | 1:21 | 2.5 min |
| `loop_grid_rg.npz` | `compute/loop_phase_maps.py loop_grid_rg` | 2:5, 2:13 | 1.1 h |
| `loop_corner.npz` | `compute/loop_phase_maps.py loop_corner` | 2:6 | 1.3 h |
| `loop_grid_rg_kneg.npz` | `compute/loop_phase_maps.py loop_grid_rg_kneg` | 2:7 | 1.25 h |
| `loop_grid_rg_kneg_mSneg.npz` | `compute/loop_phase_maps.py loop_grid_rg_kneg_mSneg` | 2:8, 2:15 | 3.1 h |
| `loop_grid_rg_mSneg.npz` | `compute/loop_phase_maps.py loop_grid_rg_mSneg` | 2:9 | 0.75 h |
| `loop_zoom.npz` | `compute/loop_phase_maps.py loop_zoom` | 2:10-12, 2:14 | 18 min |
| `loop_zoom_signs.npz` | `compute/loop_phase_maps.py loop_zoom_signs` | 2:10-12, 2:16 | 45 min |
| `loop_gallery_points.npz` | `compute/loop_gallery_points.py` (from the two zoom files) | 2:11, 2:12 | seconds |
| `loop_contour_<name>.npz` | `compute/loop_contours.py <name>` | 2:13-16 | 1.5 min each |

What the files contain:
- `sm_weak_grid.npz`: the SM phase on two grids of (u, y_0), from the 3-loop running up to M_Pl.
- `loop_*` maps: the one-loop phase maps, 160 x 160 points per panel.
- `loop_gallery_points.npz`: the parameter points of the gallery panels of phases d, e, g and h.
- `loop_contour_*.npz`: the ground state and its derivatives along the four contours.

`compute/loop_phase_maps.py` saves each panel as soon as it is computed, to `data/<name>.partial.npz`. The finished
file replaces `data/<name>.npz` only at the end. If a run is interrupted, running the same command again resumes from
the partial file.

**About the times.** They were measured on a 2025 laptop (Intel Core Ultra 7 255H), with each script using one
processor core. The speed of a single core is what matters, not the number of cores, so:
- another recent laptop or desktop should take about as long (within a factor of 2);
- an older computer takes longer.

The scripts are independent apart from the gallery points, which need the two zoom files. You can run several at
once, in separate terminals, to use more cores: the whole of `data/` then takes about 3 hours instead of 9.

## Layout

```
make_figures.py     entry point
figures/            one plotting script per figure (or group of figures); they read data/ and write output/
compute/            the slow computations; they write data/
data/               their results, as compressed .npz files (nearcrit/data_io.py reads them)
nearcrit/           code shared by several scripts:
  style.py              figure size and fonts (the papers' text width, 11 pt LaTeX), axis-label helpers, paths
  toy_quartic.py        the quartic toy model (part 1, Figs. 1-5, 9, 10)
  toy_running.py        the running-coupling toy potentials (part 1, Figs. 12-20)
  sm_rge.py             SM running and vacuum-stability classification, after arXiv:1307.3536 (part 1, Fig. 21)
  singlet_tree.py       the tree-level Higgs-singlet potential, its extrema and phases (part 2, Figs. 1-4)
  singlet_tree_plot.py  drawing of Higgs-singlet phase maps (part 2, Figs. 2-16)
  singlet_loop.py       the one-loop (RG-improved Coleman-Weinberg) Higgs-singlet potential and its extrema
  loop_boundaries.py    phase boundaries solved from the conditions that define them
  loop_maps.py          the one-loop phase maps: computation, labelling, drawing (part 2, Figs. 5-16)
  data_io.py            saving and loading the data files
tests/              checks of the physics code (python make_figures.py --tests)
```

## Tests

`tests/` checks the physics code:
- `test_sm_rge.py`: the SM running against arXiv:1307.3536 (couplings at M_Pl, eqs. (61a)-(61e); the scales of
  sec. 4.2; the stability bound, eq. (64)).
- `test_singlet_loop.py`: the one-loop potential. Its derivatives agree with finite differences; with the loop
  switched off it reproduces the tree-level phase map; the RG improvement is consistent with the one-loop beta
  functions.
- `test_loop_boundaries.py`: the solved phase boundaries agree with the phase map just either side of them.
- `test_tree_gallery.py`: every panel of Fig. 1 of part 2 is in the potential phase it is labelled with.

Run them with `python make_figures.py --tests`, one at a time with `python tests/<file>.py`, or with pytest.

## How this code was written

Most of the code in this repository was written by Claude, an AI model made by Anthropic, using Claude Code, working
under the direction of the authors. The authors wrote the potentials and most of the explicit expressions for the
phase boundaries of the single-field models and of the tree-level two-field model. Claude turned these into the
figures, and implemented the numerical methods for the one-loop two-field model (finding its extrema and
solving for its phase boundaries). Claude also reorganized the code into this repository and checked that every figure
reproduces the papers'. The authors designed the computations and reviewed the code and its results, and they take
full responsibility for both.

## Citation

If you use this code, please cite the papers:

```
@article{nearcriticality1,
    title   = "{Formalizing (near-)criticality in high-energy physics, Part I: Framework and Standard Model}",
    author  = "Lodman, Jackie and Polizzotto, Leon and Steingasser, Thomas",
    journal = "[JOURNAL]",
    eprint  = "XXXX.XXXXX",
    archivePrefix = "arXiv",
    year    = "2026"
}

@article{nearcriticality2,
    title   = "{Formalizing (near-)criticality in high-energy physics, Part II: Singlet extension}",
    author  = "Lodman, Jackie and Polizzotto, Leon and Steingasser, Thomas",
    journal = "[JOURNAL]",
    eprint  = "YYYY.YYYYY",
    archivePrefix = "arXiv",
    year    = "2026"
}
```

## License

MIT, see `LICENSE`.
