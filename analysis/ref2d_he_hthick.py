"""2-D x-periodic reference with a He-level film thickness.

The flow-factor audit showed the coefficients match Patir-Cheng/Lo; the
remaining difference is the film thickness: our H_min=0.625 is shear-dominated
(6xi|phi_scy|/(H^3 phi_y) = 6-18 at H=1), while He's H_min~1.2 is closer to
pressure-dominated.  This run shifts h up so H_min=1.2 (preserving the wedge
shape) and re-solves with the flipped phi_scy sign at kappa=0.02/0.06 and
mu=0.035/0.047.

Run: python analysis/ref2d_he_hthick.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import physics

_orig_rotate = physics.rotate_flow


def rotate_flip(h, angle, gamma, sigma1, sigma2):
    fac = dict(_orig_rotate(h, angle, gamma, sigma1, sigma2))
    fac["phi_scy"] = -fac["phi_scy"]
    return fac


physics.rotate_flow = rotate_flip

import ref2d  # noqa: E402
from params import Config  # noqa: E402
from pinn import axial_derivative_means  # noqa: E402
from physics import pumping_rate  # noqa: E402

ref2d.rotate_flow = rotate_flip


def main() -> None:
    base = np.load(HERE.parent / "outputs" / "he_k002" / "step1_fields.npz")
    h0 = np.asarray(base["h"], dtype=float)
    y = np.asarray(base["y"], dtype=float)
    H_MIN = 1.2
    h = h0 + (H_MIN - h0.min())
    print(f"[hthick] h0=[{h0.min():.3f},{h0.max():.3f}] -> h=[{h.min():.3f},{h.max():.3f}]")
    states = HERE.parent / "outputs" / "kmu_states"
    states.mkdir(parents=True, exist_ok=True)

    cases = [(0.02, 0.035), (0.02, 0.047), (0.06, 0.047)]
    rows = []
    out_json = HERE.parent / "outputs" / "ref2d_hthick.json"
    for kap, mu in cases:
        theta = 0.5 * np.pi - np.arctan(kap)
        angle = np.full_like(h, theta)
        tag = f"hthick_k{kap:g}_mu{mu:g}"
        tmp = states / f"{tag}.npz"
        np.savez(tmp, y=y, h=h, angle=angle, mu=np.array(mu),
                 kappa=np.full_like(h, kap))
        ref2d.FIELDS = str(tmp)
        cfg = Config()
        cfg.mu_ref = float(mu)
        print("=" * 72)
        print(f"[hthick] kappa={kap:g} (angle={np.degrees(theta):.3f} deg) mu={mu:g} "
              f"H_min={h.min():.3f}")
        diag, coef = ref2d.solve(nx=64, eps=0.05, shift_pi=0.0, cfg=cfg, max_newton=30)
        dpsi_dx, dpsi_dy, _ = axial_derivative_means(diag["psi"], cfg)
        flow = pumping_rate(cfg, h, angle, float(mu), dpsi_dx, dpsi_dy)
        q_ring = float(flow["q_ring"]) * 1e9
        rec = {
            "kappa": kap, "mu": mu, "H_min": float(h.min()),
            "angle_deg": float(np.degrees(theta)),
            "cav_frac": float(diag["cav_frac_50"]),
            "theta_min": float(diag["theta_min"]),
            "pf_min_MPa": float(diag["pf_min"] / 1e6),
            "pf_max_MPa": float(diag["pf_max"] / 1e6),
            "Q_ring_mm3s": q_ring,
            "res_max": float(diag["res_max"]),
        }
        rows.append(rec)
        out_json.write_text(json.dumps(rows, indent=2))
        print(f"[hthick] -> pf=[{rec['pf_min_MPa']:.3f},{rec['pf_max_MPa']:.3f}] MPa "
              f"cav={100*rec['cav_frac']:.1f}% Q={q_ring:.1f} mm3/s "
              f"res={rec['res_max']:.2e}", flush=True)

    print("\n=== H_min=1.2 summary (He: pf 1.0-2.9 MPa, Q +122.8) ===")
    print(f"{'kappa':>6} {'mu':>6} {'pf_min':>8} {'pf_max':>8} {'Q':>9} {'cav%':>6}")
    for r in rows:
        print(f"{r['kappa']:6.2f} {r['mu']:6.3f} {r['pf_min_MPa']:8.3f} "
              f"{r['pf_max_MPa']:8.3f} {r['Q_ring_mm3s']:9.1f} {100*r['cav_frac']:6.1f}")
    print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main()
