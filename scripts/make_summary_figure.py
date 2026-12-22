"""
Summary figure: depth-integrated Q/I vs photon energy for three injected beams.

Rows: gamma = 3, 7.  Columns: beamed, Gaussian, and isotropic injection.
One curve per viewing angle theta. Grey band: SHARP range (up to 100 keV).

The three injections only differ in the width of exp[-(1 - mu)^2 / DELTA_MU^2] for mu > 0:
    beam       DELTA_MU = 0.05   (narrow, about 2 cells of the mu grid)
    gaussian   DELTA_MU of config.py (reads the f saved by run_solver.py)
    isotropic  DELTA_MU = 1e6    (the exponential is 1 for every mu > 0)

Usage
-----
    python scripts/make_summary_figure.py            # solve, integrate and plot
    python scripts/make_summary_figure.py --replot   # only redraw, from the saved Q/I
"""

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from data_io import load_f, POL_DIR
from fokker_planck import run_model
from polarization import stokes_per_layer, depth_integrated, refine_all_layers

MODEL = "CEB"
THETAS = [30.0, 60.0, 90.0, 120.0, 150.0]               # viewing angles [deg]
PHOTON_KEV = np.logspace(np.log10(15.0), np.log10(500.0), 16)
INJECTIONS = {                                          # name: (DELTA_MU, title)
    "beam": (0.05, r"Beam ($\Delta\mu = 0.05$)"),
    "gaussian": (C.DELTA_MU, rf"Gaussian ($\Delta\mu = {C.DELTA_MU}$, Eq. 15)"),
    "isotropic": (1.0e6, r"Isotropic ($\mu > 0$)"),
}
QI_FILE = POL_DIR / "summary_integrated_QI.npz"
FIG_FILE = POL_DIR / "summary_integrated_polarization.png"


def solve(gamma, injection):
    """Distribution f(s, z, mu) for one gamma and one injection."""
    if injection == "gaussian":
        return load_f(gamma, MODEL)
    C.DELTA_MU = INJECTIONS[injection][0]               # read by make_injection_bc
    C.N_ITER = 20000                                    # the isotropic case converges more slowly
    f, *_ = run_model(gamma, MODEL, verbose=False)      # prints a WARNING if it does not converge
    return f


def compute():
    """Integrated Q/I, array of shape (injection, gamma, theta, photon energy)."""
    QI = np.zeros((len(INJECTIONS), len(C.GAMMAS), len(THETAS), PHOTON_KEV.size))
    for i, injection in enumerate(INJECTIONS):
        for g, gamma in enumerate(C.GAMMAS):
            print(f"{injection}, gamma={gamma}: solving", flush=True)
            f = solve(gamma, injection)
            refined = refine_all_layers(f)
            for t, theta in enumerate(THETAS):
                print(f"{injection}, gamma={gamma}: theta={theta:.0f}", flush=True)
                I_l, Q_l, U_l, _ = stokes_per_layer(f, PHOTON_KEV, theta, refined=refined, verbose=False)
                I, Q, _ = depth_integrated(I_l, Q_l, U_l)
                QI[i, g, t] = Q / I
    np.savez(QI_FILE, QI=QI, photon_keV=PHOTON_KEV, thetas=THETAS)
    return QI


def plot(QI):
    """Draw the figure from the array returned by compute()."""
    fig, axes = plt.subplots(len(C.GAMMAS), len(INJECTIONS), figsize=(12.6, 6.8),
                             sharex=True, sharey=True, squeeze=False)
    colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.9, len(THETAS)))
    for i, (_, title) in enumerate(INJECTIONS.values()):
        axes[0, i].set_title(title)
        axes[-1, i].set_xlabel("Photon energy (keV)")
        for g, gamma in enumerate(C.GAMMAS):
            ax = axes[g, i]
            ax.axvspan(PHOTON_KEV[0], 100.0, color="0.92", zorder=0)
            ax.axhline(0.0, color="k", lw=0.6)
            for t, theta in enumerate(THETAS):
                ax.plot(PHOTON_KEV, QI[i, g, t], color=colors[t], lw=1.6, label=rf"$\theta = {theta:.0f}^\circ$")
            ax.set_xscale("log")
            ax.set_xlim(PHOTON_KEV[0], PHOTON_KEV[-1])
            ax.set_xticks([20, 50, 100, 200, 500], labels=["20", "50", "100", "200", "500"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_ylabel(rf"$\gamma = {gamma}$" + "\nintegrated $Q/I$")
    fig.suptitle(f"Depth-integrated HXR polarization, model {MODEL} (grey: SHARP band)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(THETAS), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG_FILE, dpi=200)
    print(f"Saved: {FIG_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summary figure of the integrated polarization.")
    parser.add_argument("--replot", action="store_true", help="only redraw, from the saved Q/I")
    args = parser.parse_args()
    plot(np.load(QI_FILE)["QI"] if args.replot else compute())