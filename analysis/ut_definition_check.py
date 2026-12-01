"""Check the kappa = du_t/dy definition against He S7 and the traction split.

Compares:
  - code kernel C_t (tangential_scale = 2.47) vs He S7 direct integral
  - tau_f (fluid) vs tau_a (asperity) contributions
  - max / interior / average kappa (three possible "kappa" definitions)
  - kappa sensitivity to the asperity pressure (emulating a larger h)

Run: python analysis/ut_definition_check.py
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
    phi_f,
    phi_fp,
    phi_fs_single,
)
from run_step1 import prepare


def ut_he(tau, y, e_star):
    """He S7: tau_def(x) = -pi/(2E*) integral tau(s) ln((x-s)^2) ds."""
    n = len(y)
    dy = np.min(np.diff(y))
    u = np.empty(n)
    for i in range(n):
        d = np.maximum(np.abs(y[i] - y), 0.5 * dy)
        u[i] = -np.pi / e_star * np.trapz(tau * np.log(d), y)
    return u


def kstats(ut, y):
    k = kappa_from_displacement(ut, y)
    avg = (ut[-1] - ut[0]) / (y[-1] - y[0])
    return k.min(), k.max(), np.max(np.abs(k[2:-2])), avg, k


def main() -> None:
    cfg = Config()
    case = prepare(cfg)
    y = case["y"]
    d = np.load(HERE.parent / "outputs" / "full_dynamic2" / "step1_fields.npz")
    h = np.asarray(d["h"], dtype=float)
    pasp = np.asarray(d["pasp"], dtype=float)
    mu = float(d["mu"])

    print(f"scales normal={cfg.normal_scale:g} tangential={cfg.tangential_scale:g} "
          f"E*={cfg.young_star:.4e} G={cfg.shear_modulus:.4e} mu={mu:.5f}")
    print(f"phi_f/phi_fs/phi_fp at H=1,2,3: "
          f"{phi_f(np.array([1.,2.,3.]))}, {phi_fs_single(np.array([1.,2.,3.]), cfg.gamma)}, "
          f"{phi_fp(np.array([1.,2.,3.]), cfg.gamma)}")

    tau_f, _ = lip_traction(cfg, h, np.full_like(h, cfg.theta0), mu, np.zeros_like(h))
    tau_a = asperity_traction(cfg, pasp)
    cases = {
        "total": tau_f + tau_a,
        "fluid": tau_f,
        "asperity": tau_a,
        "0.1*asperity": 0.1 * tau_a,
        "0.01*asperity": 0.01 * tau_a,
    }

    print("\n--- traction magnitudes ---")
    print(f"tau_f [{tau_f.min():+.2e},{tau_f.max():+.2e}]  "
          f"tau_a [{tau_a.min():+.2e},{tau_a.max():+.2e}]")

    print("\n--- code kernel C_t (scale 2.47) ---")
    for name, tau in cases.items():
        ut = case["ct"] @ tau
        kmin, kmax, kint, kavg, _ = kstats(ut, y)
        print(f"{name:14s} u_t[{ut.min():+.3e},{ut.max():+.3e}] "
              f"kappa min/max/int/avg {kmin:+.3f} {kmax:+.3f} {kint:.3f} {kavg:+.3f}")

    print("\n--- He S7 direct integral (same tau, E*) ---")
    for name, tau in cases.items():
        ut = ut_he(tau, y, cfg.young_star)
        kmin, kmax, kint, kavg, _ = kstats(ut, y)
        print(f"{name:14s} u_t[{ut.min():+.3e},{ut.max():+.3e}] "
              f"kappa min/max/int/avg {kmin:+.3f} {kmax:+.3f} {kint:.3f} {kavg:+.3f}")

    print("\n--- code kernel, scale 1.0 vs 2.47 (total) ---")
    ut1 = (case["ct"] / cfg.tangential_scale) @ (tau_f + tau_a)
    for s, ut in [(1.0, ut1), (2.47, case["ct"] @ (tau_f + tau_a))]:
        kmin, kmax, kint, kavg, _ = kstats(ut, y)
        print(f"scale={s:4.2f}  kappa min/max/int/avg {kmin:+.3f} {kmax:+.3f} {kint:.3f} {kavg:+.3f}")

    print("\n--- kappa profile (total, code kernel) ---")
    ut = case["ct"] @ (tau_f + tau_a)
    k = kappa_from_displacement(ut, y)
    for i in [0, 1, 2, 3, 5, 10, 20, 60, 120, 180, 220, 238, 240]:
        print(f"  y/Y={y[i]/y[-1]:.3f}  tau_f={tau_f[i]:+.2e} tau_a={tau_a[i]:+.2e} kappa={k[i]:+.4f}")


if __name__ == "__main__":
    main()
