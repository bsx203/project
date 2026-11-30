"""Flow-factor reconciliation table vs Patir-Cheng (1978/79) and Lo (1992).

The user's coefficients in physics.py are the standard PC tables:
  phi_x (gamma<=1): 1 - C exp(-rH),  gamma=1/3: C=1.18, r=0.42
  phi_y (gamma=1/3): phi_x(H,3) = 1 + 0.225 H^-1.5
  phi_sc (gamma=1/3): 1.858 H^1.01 exp(-0.76H + 0.03H^2)
  Lo rotation: phi_scy = sin(da)cos(da) (scy - scx), da = a - pi/2
This script tabulates them at H=1,2,3, gamma=1/3, and the shear-vs-pressure
coefficient ratio 6 xi |phi_scy| / (H^3 phi_yy).

Run: python analysis/flow_factor_audit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from params import Config
from physics import phi_sc_single, phi_x, rotate_flow


def main() -> None:
    cfg = Config()
    gamma = cfg.gamma
    mu = 0.0349
    xi = cfg.xi(mu)
    xi6 = 6.0 * xi
    print(f"gamma={gamma:.4f}  mu={mu:g}  xi={xi:.2f}  6xi={xi6:.1f}")

    rows = []
    for H in (1.0, 2.0, 3.0):
        px = float(phi_x(H, gamma))
        py = float(phi_x(H, 1.0 / gamma))
        scx = float(phi_sc_single(H, gamma))
        scy = float(phi_sc_single(H, 1.0 / gamma))
        for kap in (0.02, 0.06):
            a = 0.5 * np.pi - np.arctan(kap)
            fac = rotate_flow(np.array([H]), np.array([a]), gamma, cfg.sigma1, cfg.sigma2)
            scy_rot = float(fac["phi_scy"][0])
            ratio = xi6 * abs(scy_rot) / (H ** 3 * py)
            rows.append({
                "H": H, "kappa": kap, "angle_deg": float(np.degrees(a)),
                "phi_x": px, "phi_y": py,
                "phi_sc_single_0": scx, "phi_sc_single_90": scy,
                "phi_scy": scy_rot, "shear_pressure_ratio": ratio,
            })

    print("\n=== flow factors at gamma=1/3 ===")
    print(f"{'H':>4} {'phi_x':>8} {'phi_y':>8} {'sc(theta=0)':>12} {'sc(theta=90)':>13}")
    for H in (1.0, 2.0, 3.0):
        r = next(x for x in rows if x["H"] == H and x["kappa"] == 0.02)
        print(f"{H:4.1f} {r['phi_x']:8.4f} {r['phi_y']:8.4f} "
              f"{r['phi_sc_single_0']:12.4f} {r['phi_sc_single_90']:13.4f}")

    print("\n=== Lo rotation phi_scy and shear/pressure ratio ===")
    print(f"{'H':>4} {'kappa':>6} {'angle':>7} {'phi_scy':>10} {'6xi|scy|/(H^3 phi_y)':>22}")
    for r in rows:
        print(f"{r['H']:4.1f} {r['kappa']:6.2f} {r['angle_deg']:7.2f} "
              f"{r['phi_scy']:10.5f} {r['shear_pressure_ratio']:22.3f}")

    out = HERE.parent / "outputs" / "csv" / "17_flow_factor_audit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["H", "kappa", "angle_deg", "phi_x", "phi_y",
            "phi_sc_single_0", "phi_sc_single_90", "phi_scy", "shear_pressure_ratio"]
    with out.open("w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
