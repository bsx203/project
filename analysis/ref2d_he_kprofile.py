"""2-D x-periodic reference with a He-like kappa(y) profile (not uniform).

He's u_t increases from the oil side to the mud side, so kappa = du_t/dy > 0
and varies with y.  A non-uniform kappa adds the term
    d(phi_scy)/dy = dphi_scy/dH * dH/dy + dphi_scy/dkappa * dkappa/dy
which uniform-kappa runs miss.  This script uses kappa(y) = linspace(k_oil,
k_mud) (default 0.005 -> 0.03), h shifted to H_min=1.2 (He-level), mu=0.047,
and the q_Y sign already aligned with He S2.  Run once without and once with
--flip (negate phi_scy) to isolate the sign.

Run: python analysis/ref2d_he_kprofile.py            (code sign)
     python analysis/ref2d_he_kprofile.py --flip     (negated phi_scy)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import physics

_orig_rotate = physics.rotate_flow

if "--flip" in sys.argv:
    def rotate_flip(h, angle, gamma, sigma1, sigma2):
        fac = dict(_orig_rotate(h, angle, gamma, sigma1, sigma2))
        fac["phi_scy"] = -fac["phi_scy"]
        return fac
    physics.rotate_flow = rotate_flip

import ref2d  # noqa: E402
from params import Config  # noqa: E402
from pinn import axial_derivative_means  # noqa: E402
from physics import pumping_rate  # noqa: E402

if "--flip" in sys.argv:
    ref2d.rotate_flow = physics.rotate_flow


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--hmin", type=float, default=1.2)
    ap.add_argument("--mu", type=float, default=0.047)
    ap.add_argument("--kap-oil", type=float, default=0.005)
    ap.add_argument("--kap-mud", type=float, default=0.03)
    ap.add_argument("--out", default=str(HERE.parent / "outputs" / "ref2d_kprofile.json"))
    args = ap.parse_args()

    base = np.load(HERE.parent / "outputs" / "he_k002" / "step1_fields.npz")
    h0 = np.asarray(base["h"], dtype=float)
    y = np.asarray(base["y"], dtype=float)
    h = h0 + (args.hmin - h0.min())
    kappa = np.linspace(args.kap_oil, args.kap_mud, h.size)
    angle = 0.5 * np.pi - np.arctan(kappa)
    print(f"[kprof] flip={args.flip} h=[{h.min():.3f},{h.max():.3f}] "
          f"kappa=[{kappa[0]:.4f},{kappa[-1]:.4f}] angle=[{np.degrees(angle[-1]):.2f},"
          f"{np.degrees(angle[0]):.2f}] deg mu={args.mu:g}")

    tmp = HERE.parent / "outputs" / "kmu_states" / f"kprof_h{args.hmin:g}_flip{int(args.flip)}.npz"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tmp, y=y, h=h, angle=angle, mu=np.array(args.mu), kappa=kappa)
    ref2d.FIELDS = str(tmp)
    cfg = Config()
    cfg.mu_ref = float(args.mu)
    diag, coef = ref2d.solve(nx=64, eps=0.05, shift_pi=0.0, cfg=cfg, max_newton=30)

    dpsi_dx, dpsi_dy, _ = axial_derivative_means(diag["psi"], cfg)
    flow = pumping_rate(cfg, h, angle, float(args.mu), dpsi_dx, dpsi_dy)
    q_ring = float(flow["q_ring"]) * 1e9
    rec = {
        "flip_phi_scy": bool(args.flip),
        "hmin": float(args.hmin), "mu": float(args.mu),
        "kappa_oil": float(args.kap_oil), "kappa_mud": float(args.kap_mud),
        "cav_frac": float(diag["cav_frac_50"]),
        "theta_min": float(diag["theta_min"]),
        "pf_min_MPa": float(diag["pf_min"] / 1e6),
        "pf_max_MPa": float(diag["pf_max"] / 1e6),
        "Q_ring_mm3s_HeS2": q_ring,
        "res_max": float(diag["res_max"]),
    }
    Path(args.out).write_text(json.dumps(rec, indent=2))
    print(f"[kprof] pf=[{rec['pf_min_MPa']:.3f},{rec['pf_max_MPa']:.3f}] MPa "
          f"cav={100*rec['cav_frac']:.1f}% Q={q_ring:.1f} mm3/s "
          f"res={rec['res_max']:.2e}  (He pf 1.0-2.9, Q +122.8)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
