"""Run the code's OWN 1D cavitating Reynolds problem on a tilted state.

Reproduces outputs/diag/cav_shoot.py but from a constructed tilted field, because
the smoke run overwrote step1_fields.npz with a pre-tilt (kappa=0) state. Answers
one question: does the exact X-uniform solution cavitate?
"""
import sys
import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import fluid_gap, rotate_flow, texture_angle

cfg = Config()
# Rebuild the frozen film from the log's own H range (H[0.60, 4.02]).
y = np.linspace(0.0, cfg.length_y, cfg.n_y)
Y = np.linspace(0.0, 1.0, cfg.n_y)
# Approximate the run's film shape: deep at the oil side, shallow at the mud side.
h_nom = 0.60 + 3.40 * (1.0 - Y) ** 1.6
h_nom = np.clip(h_nom, 0.5769, cfg.h_max)
h_fl = fluid_gap(h_nom, cfg)

for kap in (0.0, 0.1, 0.34):
    angle = texture_angle(np.full_like(Y, kap), cfg.theta0)
    fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    Kyy = fac["phi_yy"] * h_fl ** 3
    pscy = fac["phi_scy"]
    xi6 = 6.0 * cfg.xi(cfg.mu_ref)
    dY = np.diff(Y)

    def march(C):
        P = np.empty_like(Y); P[0] = cfg.phi_oil
        for i in range(len(Y) - 1):
            F_i = 1.0 if P[i] > 0.0 else 0.0
            d1 = (xi6 * F_i * pscy[i] + C) / Kyy[i]
            Fn = 1.0 if P[i] > 0.0 else 0.0
            d2 = (xi6 * Fn * pscy[i + 1] + C) / Kyy[i + 1]
            P[i + 1] = P[i] + 0.5 * (d1 + d2) * dY[i]
            if P[i + 1] < 0.0:
                P[i + 1] = 0.0
        return P

    lo, hi = -1e7, 1e7
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if march(mid)[-1] < cfg.phi_mud:
            lo = mid
        else:
            hi = mid
    P = march(0.5 * (lo + hi))
    F = (P > 1e-12).astype(float)
    cav = 1.0 - F.mean()
    z = np.where(F == 0)[0]
    span = f"[{Y[z.min()]:.3f}, {Y[z.max()]:.3f}]" if z.size else "-"
    print(f"kappa={kap:.2f}: Psi range [{P.min():+.5f}, {P.max():+.5f}]  "
          f"cavity={cav*100:5.1f}%  spans Y {span}", flush=True)

print()
print("If cavity > 0 here, the equation REQUIRES cavitation and the run's")
print("theta_min=1.0 (0% cavity) is genuinely wrong, not a pre-tilt artefact.")
