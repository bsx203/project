"""Expected cavitation on the REAL tilted field (backup run).

Uses the actual non-uniform angle(Y) from outputs.prev_*/step1_fields.npz, so this
is the true comparison for what the PINN should have produced.
"""
import sys
import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import fluid_gap, rotate_flow

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs.prev_20261113_131214/step1_fields.npz", allow_pickle=True)
y = d["y"]
Y = (y - y[0]) / (y[-1] - y[0])
h_nom = d["h"]
angle = d["angle"]
kap = d["kappa"]
h_fl = fluid_gap(h_nom, cfg)
xi6 = 6.0 * cfg.xi(cfg.mu_ref)
dY = np.diff(Y)
fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
Kyy = fac["phi_yy"] * h_fl ** 3
pscy = fac["phi_scy"]
print("angle(Y) in [%.4f, %.4f]  (pi/2=%.4f); kappa in [%.4f, %.4f]"
      % (angle.min(), angle.max(), 0.5 * np.pi, kap.min(), kap.max()))
print("phi_scy in [%+.5f, %+.5f]; max|dphi_scy/dY|=%.3f"
      % (pscy.min(), pscy.max(), np.abs(np.gradient(pscy, Y)).max()))


def march(C, clamp):
    P = np.empty_like(Y); P[0] = cfg.phi_oil
    for i in range(len(Y) - 1):
        F_i = 1.0 if (not clamp or P[i] > 0.0) else 0.0
        d1 = (xi6 * F_i * pscy[i] + C) / Kyy[i]
        d2 = (xi6 * F_i * pscy[i + 1] + C) / Kyy[i + 1]
        P[i + 1] = P[i] + 0.5 * (d1 + d2) * dY[i]
        if clamp and P[i + 1] < 0.0:
            P[i + 1] = 0.0
    return P


def shoot(clamp):
    lo, hi = -1e7, 1e7
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if march(mid, clamp)[-1] < cfg.phi_mud:
            lo = mid
        else:
            hi = mid
    return march(0.5 * (lo + hi), clamp)


Pfull = shoot(clamp=False)
Pcav = shoot(clamp=True)
cav = 1.0 - (Pcav > 1e-12).mean()
print()
print("full-film (no clamp) min Psi = %+.5f  -> %s"
      % (Pfull.min(), "cavitation FORCED" if Pfull.min() < -1e-9 else "full film admissible"))
print("clamped solution: cavity = %.2f%%  Psi range [%+.4f, %+.4f]"
      % (100 * cav, Pcav.min(), Pcav.max()))
print()
print("PINN run produced:  theta in [%.5f, %.5f]  -> cavity = %.2f%%"
      % (d["theta"].min(), d["theta"].max(), 100 * (d["theta"] < 0.5).mean()))
