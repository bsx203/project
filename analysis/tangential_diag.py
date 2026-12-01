"""Tangential-only diagnostic: where does kappa ~ O(1) come from?

Uses the saved state (h, pasp, mu) and the He-calibrated influence matrices.
Decomposes u_t = C_t (tau_f + tau_a) into the fluid-Couette, pressure, and
asperity contributions, and reports kappa = du_t/dy for each.  Also scans the
friction coefficient and the tangential scale to see what would be needed for
He-level kappa (0.006-0.03).

Run: python analysis/tangential_diag.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from params import Config
from physics import (
    asperity_traction,
    kappa_from_displacement,
    lip_traction,
    texture_angle,
)
from run_step1 import prepare


def kappa_of(cfg, case, h, pasp, mu, tau_extra=None):
    tau_f, _ = lip_traction(cfg, h, np.full_like(h, cfg.theta0), mu, np.zeros_like(h))
    tau_a = asperity_traction(cfg, pasp)
    tau = tau_f + tau_a if tau_extra is None else tau_f + tau_extra
    ut = case["ct"] @ tau
    kap = kappa_from_displacement(ut, case["y"])
    return tau_f, tau_a, ut, kap


def main() -> None:
    cfg = Config()
    case = prepare(cfg)
    y = case["y"]
    d = np.load(HERE.parent / "outputs" / "full_dynamic2" / "step1_fields.npz")
    h = np.asarray(d["h"], dtype=float)
    pasp = np.asarray(d["pasp"], dtype=float)
    mu = float(d["mu"])

    print(f"scales normal={cfg.normal_scale:g} tangential={cfg.tangential_scale:g} "
          f"friction={cfg.friction:g} mu={mu:.5f}")
    print(f"ct[0,0]={case['ct'][0, 0]:.3e} m/Pa\n")

    tau_f, tau_a, ut, kap = kappa_of(cfg, case, h, pasp, mu)
    print("tau_f  [Pa]  min %+.3e max %+.3e mean %+.3e" % (tau_f.min(), tau_f.max(), tau_f.mean()))
    print("tau_a  [Pa]  min %+.3e max %+.3e mean %+.3e" % (tau_a.min(), tau_a.max(), tau_a.mean()))
    print("|tau_a|/|tau_f| max %.2f mean %.2f" %
          (np.max(np.abs(tau_a)) / max(np.max(np.abs(tau_f)), 1e-30),
           np.mean(np.abs(tau_a)) / max(np.mean(np.abs(tau_f)), 1e-30)))
    print("ut     [m]   min %+.3e max %+.3e  spread %.3e" % (ut.min(), ut.max(), ut.max() - ut.min()))
    print("kappa  min %+.4f max %+.4f  (y_max %.4f, y_min %.4f)" %
          (kap.min(), kap.max(), y[int(np.argmax(kap))] / y[-1], y[int(np.argmin(kap))] / y[-1]))
    print("kappa  at y=0 %.4f, y=1 %.4f, interior max %.4f" %
          (kap[0], kap[-1], np.max(np.abs(kap[2:-2]))))
    for i in [0, 1, 2, 3, 5, 10, 20, 60, 120, 180, 220, 238, 240]:
        print("  y=%.4f  tau_f=%+.2e  tau_a=%+.2e  kappa=%+.4f" %
              (y[i] / y[-1], tau_f[i], tau_a[i], kap[i]))

    print("\n--- decomposition (He scale 2.47) ---")
    for label, t in [
        ("fluid only (tau_f)", tau_f),
        ("asperity only (tau_a)", tau_a),
        ("both", tau_f + tau_a),
        ("fluid + 0.1*tau_a", tau_f + 0.1 * tau_a),
        ("fluid + 0.02*tau_a", tau_f + 0.02 * tau_a),
    ]:
        ut_l = case["ct"] @ t
        k = kappa_from_displacement(ut_l, y)
        print(f"{label:28s} kappa [{k.min():+.4f}, {k.max():+.4f}]  |k|max(interior) {np.max(np.abs(k[2:-2])):.4f}")

    print("\n--- friction scan (both) ---")
    for f in [0.2, 0.1, 0.05, 0.02, 0.01]:
        cfg_f = Config()
        cfg_f.friction = f
        _, _, _, k = kappa_of(cfg_f, case, h, pasp, mu)
        print(f"friction={f:4.2f}  kappa [{k.min():+.4f}, {k.max():+.4f}]  |k|max(interior) {np.max(np.abs(k[2:-2])):.4f}")

    print("\n--- tangential_scale scan (both, friction 0.2) ---")
    for s in [1.0, 1.5, 2.0, 2.47]:
        cfg_s = Config()
        cfg_s.tangential_scale = s
        case_s = prepare(cfg_s)
        tau_f_s, _ = lip_traction(cfg_s, h, np.full_like(h, cfg_s.theta0), mu, np.zeros_like(h))
        tau_a_s = asperity_traction(cfg_s, pasp)
        ut_s = case_s["ct"] @ (tau_f_s + tau_a_s)
        k = kappa_from_displacement(ut_s, case_s["y"])
        print(f"scale={s:4.2f}  kappa [{k.min():+.4f}, {k.max():+.4f}]  |k|max(interior) {np.max(np.abs(k[2:-2])):.4f}")


if __name__ == "__main__":
    main()
