"""Run the 2-D x-periodic reference (ref2d.py) at the kappa=0.02 He-level state.

The 1-D X-uniform JFO is infeasible at a cavitating state (see ref2d.py
docstring), so the reference must keep the X direction and the Couette term.

Run: python analysis/ref2d_he.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ref2d
from params import Config
from pinn import axial_derivative_means
from physics import pumping_rate


def main() -> None:
    state = HERE.parent / "outputs" / "he_k002" / "step1_fields.npz"
    d = np.load(state)
    ref2d.FIELDS = str(state)
    cfg = Config()
    cfg.mu_ref = float(d["mu"])          # xi6 must use the state's mu
    print(f"[ref2d-he] state={state} mu={cfg.mu_ref:.6f} "
          f"angle=[{np.degrees(d['angle']).min():.2f},{np.degrees(d['angle']).max():.2f}] deg")

    diag, coef = ref2d.solve(nx=64, eps=0.05, shift_pi=0.0, cfg=cfg, max_newton=30)

    psi = diag["psi"]
    dpsi_dx, dpsi_dy, _ = axial_derivative_means(psi, cfg)
    flow = pumping_rate(cfg, d["h"], d["angle"], float(d["mu"]), dpsi_dx, dpsi_dy)
    q_ring = float(flow["q_ring"]) * 1e9

    print("\n=== ref2d He-level summary ===")
    print(f"cav_frac(theta<0.5) = {100*diag['cav_frac_50']:.1f}%")
    print(f"theta_min           = {diag['theta_min']:.4f}")
    print(f"pf range (MPa)      = [{diag['pf_min']:.3f}, {diag['pf_max']:.3f}]")
    print(f"res max/rms         = {diag['res_max']:.3e} / {diag['res_rms']:.3e}")
    print(f"Q0, Q1 (norm)       = {diag['Q0']:.4e}, {diag['Q1']:.4e}")
    print(f"Q_ring              = {q_ring:.2f} mm3/s   (He 122.82)")

    out = HERE.parent / "outputs" / "ref2d_he_k002.npz"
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
