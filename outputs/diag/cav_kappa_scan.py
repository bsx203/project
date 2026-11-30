"""Cavity fraction vs texture tilt, on the REAL frozen film shape.

Uses the actual H from step1_fields.npz (pre-tilt state) so the result is not an
artefact of an assumed film. marchess the code's X-uniform cavitating ODE.
"""
import sys
import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import fluid_gap, rotate_flow, texture_angle

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs/step1_fields.npz", allow_pickle=True)
h_nom = d["h"]
y = d["y"]
Y = (y - y[0]) / (y[-1] - y[0])
h_fl = fluid_gap(h_nom, cfg)
xi6 = 6.0 * cfg.xi(cfg.mu_ref)
dY = np.diff(Y)
print("real H in [%.3f, %.3f], fluid h in [%.4f, %.4f]" % (h_nom.min(), h_nom.max(), h_fl.min(), h_fl.max()))
print()

def cav_frac(kap):
    angle = texture_angle(np.full_like(Y, kap), cfg.theta0)
    fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    Kyy = fac["phi_yy"] * h_fl ** 3
    pscy = fac["phi_scy"]

    def march(C):
        P = np.empty_like(Y); P[0] = cfg.phi_oil
        for i in range(len(Y) - 1):
            F_i = 1.0 if P[i] > 0.0 else 0.0
            d1 = (xi6 * F_i * pscy[i] + C) / Kyy[i]
            d2 = (xi6 * F_i * pscy[i + 1] + C) / Kyy[i + 1]
            P[i + 1] = P[i] + 0.5 * (d1 + d2) * dY[i]
            if P[i + 1] < 0.0:
                P[i + 1] = 0.0
        return P

    lo, hi = -1e7, 1e7
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if march(mid)[-1] < cfg.phi_mud:
            lo = mid
        else:
            hi = mid
    P = march(0.5 * (lo + hi))
    return 1.0 - (P > 1e-12).mean(), P

print("  kappa   cavity%   Psi_min   Psi_max")
for kap in (0.0, 0.01, 0.02, 0.03, 0.036, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.34):
    c, P = cav_frac(kap)
    print("  %.3f   %6.2f%%   %+8.4f  %+8.4f" % (kap, 100 * c, P.min(), P.max()))
