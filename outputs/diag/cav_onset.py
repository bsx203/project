"""Where does cavitation ONSET?  Onset = smallest tilt at which the full-film
(unclamped) solution of the code's X-uniform equation dips below zero.

Below onset a positive full-film solution exists and satisfies the equation, so
theta_min = 1.0 is CORRECT, not a bug. Above onset the Psi >= 0 clamp is required.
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

def unclamped_min(kap, sgn=+1.0):
    angle = texture_angle(sgn * np.full_like(Y, kap), cfg.theta0)
    fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    Kyy = fac["phi_yy"] * h_fl ** 3
    pscy = fac["phi_scy"]

    def march(C):
        P = np.empty_like(Y); P[0] = cfg.phi_oil
        for i in range(len(Y) - 1):
            d1 = (xi6 * pscy[i] + C) / Kyy[i]
            d2 = (xi6 * pscy[i + 1] + C) / Kyy[i + 1]
            P[i + 1] = P[i] + 0.5 * (d1 + d2) * dY[i]
        return P

    lo, hi = -1e7, 1e7
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if march(mid)[-1] < cfg.phi_mud:
            lo = mid
        else:
            hi = mid
    return march(0.5 * (lo + hi))

print("  kappa    min(Psi) unclamped   onset?")
for kap in (0.0, 0.01, 0.02, 0.025, 0.03, 0.036, 0.04, 0.05, 0.08, 0.10):
    m = unclamped_min(kap)
    print("  %.3f      %+9.4f        %s" % (kap, m.min(), "CAVITATES" if m.min() < -1e-9 else "-"))
