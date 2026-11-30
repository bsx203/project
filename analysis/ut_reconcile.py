"""u_t / kappa reconciliation against He et al. (2025), Fig. 8b-c / 9b / 13a.

Question: is our large texture tilt (kappa up to 0.45) caused by
  (a) our tangential compliance kernel C_t, or
  (b) our sharper/higher p_asp (the cavitation branch)?

We hold the converged state (h, angle, mu) fixed and evaluate
    u_t = C_t (tau_f + f p_c)
for four traction inputs:
  ours            p_c = p_asp of the converged PINN field
  ours-scaled     same shape, peak rescaled to He's ~2.2 MPa
  ours-smoothed   Gaussian-smoothed p_asp, rescaled to 2.2 MPa
  He-like         p_c = Psc - p_f, with p_f digitised from He Fig. 8b (V=3)
and compare the span of u_t and the range of kappa = du_t/dy with
He's u_t span (~10-50 um, kappa ~ 0.006-0.03).

Run: python analysis/ut_reconcile.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from params import Config
from physics import (
    fluid_gap,
    lip_traction,
    tangential_matrix,
)
from pinn import axial_derivative_means
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def he_pf_profile(Y: np.ndarray) -> np.ndarray:
    """Digitised He Fig. 8b p_f (V=3 m/s), MPa.

    p_f rises smoothly from 1.0 at the oil side to ~2.9 MPa just before the
    mud-side edge, then drops to 1.1 MPa.  Values are read from the figure;
    they are used only for the *shape/edge sharpness* comparison.
    """
    yp = np.array([0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70,
                   0.80, 0.85, 0.90, 0.93, 0.95, 0.96, 0.97, 0.98, 0.99, 1.00])
    fp = np.array([1.00, 1.20, 1.35, 1.50, 1.60, 1.75, 1.90, 2.05,
                   2.25, 2.45, 2.70, 2.85, 2.90, 2.60, 1.80, 1.40, 1.20, 1.10])
    return np.interp(Y, yp, fp) * 1.0e6


def stats(name: str, ut: np.ndarray, y: np.ndarray) -> dict:
    kappa = np.gradient(ut, y)
    angle = np.pi / 2.0 - np.arctan(kappa)
    return {
        "case": name,
        "ut_min_um": ut.min() * 1e6,
        "ut_max_um": ut.max() * 1e6,
        "ut_span_um": (ut.max() - ut.min()) * 1e6,
        "kappa_min": kappa.min(),
        "kappa_max": kappa.max(),
        "angle_min_deg": np.degrees(angle.min()),
        "angle_max_deg": np.degrees(angle.max()),
        "max_abs_kappa": np.max(np.abs(kappa)),
    }


def main() -> None:
    cfg = Config()
    d = np.load(HERE.parent / "outputs" / "step1_fields.npz")
    y = np.asarray(d["y"], dtype=float)
    Y = y / y[-1]
    h = np.asarray(d["h"], dtype=float)
    theta = np.asarray(d["theta"], dtype=float)
    psi = np.asarray(d["psi"], dtype=float)
    angle = np.asarray(d["angle"], dtype=float)
    pasp = np.asarray(d["pasp"], dtype=float)
    psc = np.asarray(d["psc"], dtype=float)
    pf = np.asarray(d["pf"], dtype=float)
    mu = float(d["mu"])

    # Our converged field should reproduce the saved u_t from C_t (tau_f + f p_asp).
    dpsi_dx, dpsi_dy, _ = axial_derivative_means(psi, cfg)
    dp_dx = dpsi_dx * cfg.delta_p / cfg.length_x
    C = tangential_matrix(cfg, y)
    tau_f, _ = lip_traction(cfg, h, angle, mu, dp_dx)
    ut_saved = np.asarray(d["ut"], dtype=float)
    ut_ours = C @ (tau_f + cfg.friction * pasp)
    print(f"reproduce saved ut: max|diff| = {np.max(np.abs(ut_ours - ut_saved)) * 1e6:.3f} um")

    peak_he = 2.2e6
    s = peak_he / max(pasp.max(), 1.0)
    pasp_scaled = pasp * s
    pasp_sm = gaussian_filter(pasp, sigma=3.0)
    pasp_sm *= peak_he / max(pasp_sm.max(), 1.0)
    pf_he = he_pf_profile(Y)
    pasp_he = np.maximum(psc - pf_he, 0.0)

    # He's mu is ~0.047 at V=3 (Fig. 8a / 11c); tau_f scales with mu.
    tau_f_he, _ = lip_traction(cfg, h, angle, 0.047, dp_dx)

    cases = [
        ("ours (final PINN)", tau_f, pasp),
        ("ours, peak scaled to 2.2 MPa", tau_f, pasp_scaled),
        ("ours, smoothed + scaled", tau_f, pasp_sm),
        ("He-like p_c = Psc - p_f", tau_f_he, pasp_he),
    ]
    rows = []
    profiles = []
    for name, tf, pc in cases:
        ut = C @ (tf + cfg.friction * pc)
        st = stats(name, ut, y)
        rows.append(st)
        profiles.append((name, ut))

    header = f"{'case':32s} {'ut_span':>9s} {'kappa_min':>10s} {'kappa_max':>10s} {'angle range':>16s}"
    print("\n" + header)
    print("-" * len(header))
    for st in rows:
        print(f"{st['case']:32s} {st['ut_span_um']:9.2f} "
              f"{st['kappa_min']:10.3f} {st['kappa_max']:10.3f} "
              f"{st['angle_min_deg']:7.2f}-{st['angle_max_deg']:6.2f} deg")
    print("\nHe reference (Fig. 9b/13a): ut span ~10-50 um, kappa ~0.006-0.03, "
          "angle ~88-90 deg")

    # Save CSV + figure for the record.
    out_csv = HERE.parent / "outputs" / "csv" / "15_ut_reconcile.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = ["case", "ut_min_um", "ut_max_um", "ut_span_um", "kappa_min",
            "kappa_max", "angle_min_deg", "angle_max_deg", "max_abs_kappa"]
    with out_csv.open("w") as fh:
        fh.write(",".join(keys) + "\n")
        for st in rows:
            fh.write(",".join(str(st[k]) for k in keys) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for name, ut in profiles:
        axes[0].plot(Y, ut * 1e6, lw=1.4, label=name)
        axes[1].plot(Y, np.gradient(ut, y), lw=1.4, label=name)
    axes[0].axhspan(0, 0, color="none")
    axes[0].set_xlabel("Y = y / L_y")
    axes[0].set_ylabel(r"$u_t$ / $\mu$m")
    axes[0].set_title(r"$u_t$ from $C_t(\tau_f + f p_c)$")
    axes[1].set_xlabel("Y = y / L_y")
    axes[1].set_ylabel(r"$\kappa = du_t/dy$")
    axes[1].set_title(r"$\kappa$")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_png = HERE.parent / "outputs" / "figures" / "15_ut_reconcile.png"
    fig.savefig(out_png, dpi=160)
    print(f"\nwrote {out_csv}\nwrote {out_png}")


if __name__ == "__main__":
    main()
