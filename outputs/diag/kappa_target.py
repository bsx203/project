"""What kappa does the traction actually demand, and how far is it from the
stored kappa? Uses the backup's stored tau_f / tau_asp and rebuilds ct.
"""
import sys
import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import tangential_matrix, kappa_from_displacement, texture_angle, fluid_gap, rotate_flow

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs.prev_20261113_131214/step1_fields.npz", allow_pickle=True)
y_old = d["y"]
Yold = (y_old - y_old[0]) / (y_old[-1] - y_old[0])
# Current code uses n_y = 241 (odd); resample the 240-node backup onto it.
y = np.linspace(0.0, cfg.length_y, cfg.n_y)
h = np.interp(y, y_old, d["h"])
angle = np.interp(y, y_old, d["angle"])
kappa = np.interp(y, y_old, d["kappa"])
ut = np.interp(y, y_old, d["ut"])
tau = np.interp(y, y_old, d["tau_f"] + d["tau_asp"])
ct = tangential_matrix(cfg, y)
ut_hat = ct @ tau
kappa_hat = kappa_from_displacement(ut_hat, y)

print("stored kappa   max|.| = %.4f  (range [%+.4f, %+.4f])" % (np.abs(kappa).max(), kappa.min(), kappa.max()))
print("traction kappa max|.| = %.4f  (range [%+.4f, %+.4f])" % (np.abs(kappa_hat).max(), kappa_hat.min(), kappa_hat.max()))
print("|kappa_hat - kappa|_inf = %.4f  (kappa_tol = %.3f)" % (np.max(np.abs(kappa_hat - kappa)), cfg.kappa_tol))
print()
# angle the PINN used vs the angle the traction demands
angle_demanded = texture_angle(kappa_hat, cfg.theta0)
print("angle stored   range [%.4f, %.4f] rad" % (angle.min(), angle.max()))
print("angle demanded range [%.4f, %.4f] rad" % (angle_demanded.min(), angle_demanded.max()))
print("|da| tilt demanded: max %.4f rad = %.2f deg" % (np.max(np.abs(angle_demanded - cfg.theta0)),
                                                         np.degrees(np.max(np.abs(angle_demanded - cfg.theta0)))))
print()
# what cavity fraction would the demanded tilt produce?
h_fl = fluid_gap(h, cfg)
xi6 = 6.0 * cfg.xi(cfg.mu_ref)
Y = (y - y[0]) / (y[-1] - y[0]); dY = np.diff(Y)


def cav_frac(kap):
    ang = texture_angle(kap, cfg.theta0)
    fac = rotate_flow(h_fl, ang, cfg.gamma, cfg.sigma1, cfg.sigma2)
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
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if march(mid)[-1] < cfg.phi_mud:
            lo = mid
        else:
            hi = mid
    P = march(0.5 * (lo + hi))
    return 1.0 - (P > 1e-12).mean()


for name, kap in (("stored kappa", kappa), ("demanded kappa_hat", kappa_hat)):
    print("cavity fraction with %-18s = %.1f%%" % (name, 100 * cav_frac(kap)))
