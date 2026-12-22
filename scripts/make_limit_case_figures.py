"""
Summary figures of the limit cases: how the depth-integrated polarization depends on the
pitch-angle distribution of the injected beam.

Compares three injections (config.INJECTIONS):
    beam       Gaussian in mu with the small width DELTA_MU_BEAM (beamed limit)
    gaussian   default injection, Eq. (15), width DELTA_MU
    isotropic  isotropic over the downward hemisphere (mu > 0)

Like make_figures.py, it only reads the saved f and never re-solves. Solve the cases first:

    python scripts/run_solver.py                                        # gaussian (default)
    python scripts/run_solver.py --injection beam --n-iter 20000
    python scripts/run_solver.py --injection isotropic --n-iter 20000

Usage
-----
    python scripts/make_limit_case_figures.py                   # everything
    python scripts/make_limit_case_figures.py --only summary    # only the summary figure (needs only CEB)

Output, in results/polarization/limit_cases/:
    summary      polarization_integrated_summary.png    Q/I vs photon energy at several viewing angles,
                                                        one column per injection, one row per gamma
    integrated   fig5_integrated_<injection>.png        spectra and Q/I in the Fig. 5 layout, one row per model
                 hxr_integrado_<injection>_gamma<g>_<model>_<grid>.csv    energy, normalized flux, Q/I (theta = 90)

The Stokes parameters are integrated over depth first and Q/I is taken at the end,
Zharkova et al. (2010) Eqs. (7)-(8).
"""

import argparse
import time

import numpy as np


# The model functions live in ../src
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config as C
import plotting as pl
from data_io import load_results, load_f, write_csv, grid_tag, POL_DIR
from polarization import (
    integrated_fig5_data, integrated_stokes, refine_all_layers, polarization_from_stokes,
)

OUT = POL_DIR / "limit_cases"
ORDER = ["beam", "gaussian", "isotropic"]          # most to least anisotropic
LABELS = {
    "beam": rf"Beam ($\Delta\mu={C.DELTA_MU_BEAM}$)",
    "gaussian": rf"Gaussian ($\Delta\mu={C.DELTA_MU}$, Eq. 15)",
    "isotropic": r"Isotropic ($\mu>0$)",
}
PHOTON_KEV = np.logspace(np.log10(15.0), np.log10(700.0), 40)


# Integrated Q/I vs energy at several viewing angles, all injections side by side
def fig_summary(model="CEB", thetas=(30.0, 60.0, 90.0, 120.0, 150.0)):
    QI = {}
    for inj in ORDER:
        for g in C.GAMMAS:
            t0 = time.time()
            refined = refine_all_layers(load_f(g, model, inj))
            for th in thetas:
                I_t, Q_t, U_t, *_ = integrated_stokes(None, PHOTON_KEV, th, refined=refined)
                QI[(inj, g, th)] = polarization_from_stokes(I_t, Q_t, U_t)[1]
            print(f"summary: {inj}, gamma={g} done ({time.time() - t0:.0f}s)")
    pl.plot_integrated_polarization_summary(PHOTON_KEV, QI, ORDER, C.GAMMAS, thetas, model,
                                            outname=OUT / "polarization_integrated_summary.png",
                                            injection_labels=LABELS)


# Fig. 5 layout integrated over depth, one figure per injection, plus the CSVs
def fig_integrated():
    rows = [(f"{m}\nintegrated", m, None) for m in C.MODELS]
    for inj in ORDER:
        results = load_results(C.GAMMAS, C.MODELS, inj)
        data = integrated_fig5_data(results, PHOTON_KEV, C.MODELS, gammas=C.GAMMAS)
        pl.make_fig5(data, rows, PHOTON_KEV, outname=OUT / f"fig5_integrated_{inj}.png",
                     title=f"Depth-integrated HXR spectra and polarization: {inj} injection",
                     p_ylim=(-0.9, 0.6))
        for r, model in enumerate(C.MODELS):
            for g in C.GAMMAS:
                I90 = data[(r, g)]["I"][90.0][0]
                write_csv(OUT / f"hxr_integrado_{inj}_gamma{g}_{model}_{grid_tag()}.csv",
                          PHOTON_KEV, I90 / I90[0], data[(r, g)]["P"][0])


FIGURES = {
    "summary": fig_summary,
    "integrated": fig_integrated,
}


def main():
    parser = argparse.ArgumentParser(description="Summary figures of the limit cases of the injection.")
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), help="figures to make (default: all)")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.only or list(FIGURES):
        print(f"\n--- {name} ---")
        FIGURES[name]()


if __name__ == "__main__":
    main()
