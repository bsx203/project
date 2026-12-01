"""Pressure-profile comparison for the texture-angle sign fix.

He Fig. (b): at V=3 m/s P_f rises from 1.0 to ~2.9 MPa near L_y=1.55 mm and
drops to 1.1 at the mud side.  This script solves the X-uniform full-film ODE

    Kyy dPsi/dY = 6 xi phi_scy + C,   Psi(0)=1, Psi(1)=1.1

for the stored (old-sign) dynamic angle, the flipped angle, and uniform
He-level kappa, and writes a figure/CSV for comparison.

Run: python analysis/pressure_profile_compare.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from params import Config
from physics import fluid_gap, rotate_flow

ROOT = HERE.parent
OUT_PNG = ROOT / "figures" / "17_pressure_profile_compare.png"
OUT_CSV = ROOT / "outputs" / "csv" / "17_pressure_profile_compare.csv"


def full_film_profile(cfg, h, angle, mu):
    Y = np.linspace(0.0, 1.0, len(h))
    hf = fluid_gap(h, cfg)
    fac = rotate_flow(hf, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    Kyy = fac["phi_yy"] * hf ** 3
    scy = fac["phi_scy"]
    xi6 = 6.0 * cfg.xi(mu)

    def ct(f):
        o = np.zeros_like(f)
        o[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(Y))
        return o

    iK = 1.0 / Kyy
    I1 = ct(iK)[-1]
    I2 = ct(scy * iK)[-1]
    C = (cfg.phi_mud - cfg.phi_oil - xi6 * I2) / I1
    psi = cfg.phi_oil + xi6 * ct(scy * iK) + C * ct(iK)
    return Y, psi, C


def main() -> None:
    cfg = Config()
    d = np.load(ROOT / "outputs" / "full_dynamic2" / "step1_fields.npz")
    h = np.asarray(d["h"], dtype=float)
    angle_old = np.asarray(d["angle"], dtype=float)
    mu = float(d["mu"])

    cases = [
        ("old sign (stored angle, 90-atan kappa)", angle_old, mu),
        ("flipped dynamic angle (pi-angle)", np.pi - angle_old, mu),
    ]
    for k in [0.01, 0.02, 0.03, 0.05, 0.10]:
        a = np.full_like(h, np.pi / 2 + np.arctan(k))
        cases.append((f"uniform kappa={k:g}, new sign", a, mu))
    a002 = np.full_like(h, np.pi / 2 + np.arctan(0.02))
    cases.append(("uniform kappa=0.02, new sign, mu=0.08", a002, 0.08))

    rows = []
    curves = []
    for label, ang, m in cases:
        Y, psi, C = full_film_profile(cfg, h, ang, m)
        y_mm = Y * cfg.length_y * 1e3
        pf_mpa = psi * cfg.delta_p / 1e6
        rows.append((label, m, psi.min(), psi.max(), y_mm[int(np.argmax(psi))], psi[0], psi[-1]))
        curves.append((label, y_mm, pf_mpa))
        print(f"{label:44s} mu={m:.4f} psi[{psi.min():+.3f},{psi.max():+.3f}] "
              f"peak@ {y_mm[int(np.argmax(psi))]:.3f} mm")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, y_mm, pf in curves:
        lw = 2.4 if "flipped" in label or "0.02, new" in label else 1.4
        ax.plot(y_mm, pf, lw=lw, label=label)
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.axhline(1.1, color="k", lw=0.6, ls=":")
    ax.annotate("He Fig.(b) peak ~2.9 MPa @ ~1.55 mm", xy=(1.55, 2.9),
                xytext=(0.55, 3.1), arrowprops=dict(arrowstyle="->", lw=1.0))
    ax.set_xlabel("L_y (mm)")
    ax.set_ylabel("P_f (MPa)")
    ax.set_title("Full-film pressure profile: texture-angle sign comparison")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=130)
    print(f"wrote {OUT_PNG}")

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "mu", "psi_min", "psi_max", "peak_y_mm", "psi_0", "psi_1"])
        w.writerows(rows)
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
