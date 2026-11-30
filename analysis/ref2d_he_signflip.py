"""2-D x-periodic reference with the phi_scy sign flipped.

The current model drives p_f DOWN (0.72-1.13 MPa) or into a cavity, while He's
MHD drives it UP (1.0-2.9 MPa).  Same h, mu, BC, flow factors: the only term
that can flip the pressure response is the shear source 6 xi F d(phi_scy)/dY.
This run negates phi_scy in both ref2d's coefficients and physics.pumping_rate
and re-solves at the kappa=0.02 He-level state.

Run: python analysis/ref2d_he_signflip.py
"""

from __future__ import annotations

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


# Patch before importing ref2d so its module-level `rotate_flow` is the wrapper,
# and keep physics.rotate_flow patched so pumping_rate() is consistent.
physics.rotate_flow = rotate_flip

import ref2d  # noqa: E402
from params import Config  # noqa: E402
from pinn import axial_derivative_means  # noqa: E402
from physics import pumping_rate  # noqa: E402

ref2d.rotate_flow = rotate_flip


def main() -> None:
    state = HERE.parent / "outputs" / "he_k002" / "step1_fields.npz"
    d = np.load(state)
    ref2d.FIELDS = str(state)
    cfg = Config()
    cfg.mu_ref = float(d["mu"])
    print(f"[signflip] state={state} mu={cfg.mu_ref:.6f} "
          f"angle={np.degrees(d['angle'][0]):.3f} deg  phi_scy -> -phi_scy")

    diag, coef = ref2d.solve(nx=64, eps=0.05, shift_pi=0.0, cfg=cfg, max_newton=30)

    psi = diag["psi"]
    dpsi_dx, dpsi_dy, _ = axial_derivative_means(psi, cfg)
    flow = pumping_rate(cfg, d["h"], d["angle"], float(d["mu"]), dpsi_dx, dpsi_dy)
    q_ring = float(flow["q_ring"]) * 1e9

    print("\n=== ref2d signflip summary ===")
    print(f"cav_frac(theta<0.5) = {100*diag['cav_frac_50']:.1f}%")
    print(f"theta_min           = {diag['theta_min']:.4f}")
    print(f"pf range (MPa)      = [{diag['pf_min']:.3f}, {diag['pf_max']:.3f}]")
    print(f"res max/rms         = {diag['res_max']:.3e} / {diag['res_rms']:.3e}")
    print(f"Q_ring              = {q_ring:.2f} mm3/s   (He 122.82)")

    out = HERE.parent / "outputs" / "ref2d_he_k002_signflip.npz"
    np.savez(
        out,
        psi=psi, theta=diag["theta"], phi=diag["phi"],
        X=diag["X"], Y=diag["Y"],
        q_ring_mm3s=np.array(q_ring),
        cav_frac=np.array(diag["cav_frac_50"]),
        theta_min=np.array(diag["theta_min"]),
        pf_min=np.array(diag["pf_min"]), pf_max=np.array(diag["pf_max"]),
        res_max=np.array(diag["res_max"]), res_rms=np.array(diag["res_rms"]),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
