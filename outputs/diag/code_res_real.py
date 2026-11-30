"""Evaluate the CODE's residual on the run's real tilted field, resampled to 241.

The backup predates the n_y 240 -> 241 change, so resample first. Answers: did the
code's own residual see the missing cavitation, and what is the residual floor of
the full-film branch at this tilt?
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import fluid_gap, rotate_flow
import pinn

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs.prev_20261113_131214/step1_fields.npz", allow_pickle=True)
y_old = d["y"]; Yold = (y_old - y_old[0]) / (y_old[-1] - y_old[0])
Ynew = np.linspace(0.0, 1.0, cfg.n_y)
h = np.interp(Ynew, Yold, d["h"])
angle = np.interp(Ynew, Yold, d["angle"])
psi = np.stack([np.interp(Ynew, Yold, d["psi"][:, j]) for j in range(d["psi"].shape[1])], axis=1)
theta = np.stack([np.interp(Ynew, Yold, d["theta"][:, j]) for j in range(d["theta"].shape[1])], axis=1)
xi6 = 6.0 * cfg.xi(cfg.mu_ref)

pack = pinn._stack(cfg, h, angle, "cpu")
gx = pack["x"].clone().requires_grad_(True)
gy = pack["y"].clone().requires_grad_(True)
psi_t = torch.tensor(psi.reshape(-1, 1).copy(), dtype=torch.float64) * (
    1.0 + 1.0e-9 * torch.sin(2 * np.pi * gx) * torch.cos(2 * np.pi * gy))
th_t = torch.tensor(theta.reshape(-1, 1).copy(), dtype=torch.float64)
phi_t = psi_t + th_t - 1.0
r, _ = pinn.residual(psi_t, th_t, phi_t, gx, gy, pack["fields"], cfg.xi(cfg.mu_ref), 1.0e-3)
print("residual on the RUN's real field : max|R|/(6xi)=%.4e  rms=%.4e"
      % (float(torch.max(torch.abs(r)) / xi6), float(torch.sqrt(torch.mean(r ** 2)) / xi6)))
print("  run theta in [%.5f, %.5f] -> cavity = %.2f%%"
      % (theta.min(), theta.max(), 100 * (theta < 0.5).mean()))

# Residual floor of the best possible FULL-FILM field: take the connected
# positive-part (no zeroing) and see how small the residual can be made.
h_fl = fluid_gap(h, cfg)
fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
Kyy = fac["phi_yy"] * h_fl ** 3
pscy = fac["phi_scy"]
dY = np.diff(Ynew)


def march(C):
    P = np.empty_like(Ynew); P[0] = cfg.phi_oil
    for i in range(len(Ynew) - 1):
        d1 = (xi6 * pscy[i] + C) / Kyy[i]
        d2 = (xi6 * pscy[i + 1] + C) / Kyy[i + 1]
        P[i + 1] = P[i] + 0.5 * (d1 + d2) * dY[i]
    return P


lo, hi = -1e7, 1e7
for _ in range(90):
    mid = 0.5 * (lo + hi)
    if march(mid)[-1] < cfg.phi_mud:
        lo = mid
    else:
        hi = mid
Pfull = march(0.5 * (lo + hi))
print("  unclamped full-film Psi min = %+.4f  (clamp needed: %s)"
      % (Pfull.min(), Pfull.min() < 0))
R = np.gradient(Kyy * np.gradient(Pfull, Ynew), Ynew) - xi6 * np.gradient(pscy, Ynew)
print("  residual floor of the best FULL-FILM field: max|R|/(6xi)=%.4e"
      % (np.abs(R).max() / xi6))
