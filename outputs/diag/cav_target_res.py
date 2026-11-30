"""Can the cavitated reference reach the code's residual gate?

Takes the exact clamped (cavitated) 1D solution, converts it to the code's Phi =
Psi + theta - 1, and evaluates the code's own residual through the softplus/sigmoid
switch at several eps. Tells us whether the gate (1e-3) is reachable at all, or
whether the soft switch itself floors the residual.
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
Yn = np.linspace(0.0, 1.0, cfg.n_y)
h = np.interp(Yn, Yold, d["h"]); angle = np.interp(Yn, Yold, d["angle"])
h_fl = fluid_gap(h, cfg)
fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
Kyy = fac["phi_yy"] * h_fl ** 3; pscy = fac["phi_scy"]
xi6 = 6.0 * cfg.xi(cfg.mu_ref); dY = np.diff(Yn)


def march(C):
    P = np.empty_like(Yn); P[0] = cfg.phi_oil
    for i in range(len(Yn) - 1):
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
Pcav = march(0.5 * (lo + hi))
theta_ref = np.where(Pcav > 1e-12, 1.0, 1.0 - 1.0)  # hard cavity: theta = 0
phi_ref = Pcav + theta_ref - 1.0
print("reference: cavity = %.1f%%, Phi in [%.3f, %.3f]"
      % (100 * (theta_ref < 0.5).mean(), phi_ref.min(), phi_ref.max()))

pack = pinn._stack(cfg, h, angle, "cpu")
gx = pack["x"].clone().requires_grad_(True)
gy = pack["y"].clone().requires_grad_(True)


def fourier_fit(v, nf=80):
    Yl = np.linspace(0.0, 1.0, len(v), endpoint=False)
    cols = [np.ones_like(Yl)]
    for k in range(1, nf + 1):
        cols += [np.cos(2 * np.pi * k * Yl), np.sin(2 * np.pi * k * Yl)]
    A = np.stack(cols, axis=1)
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return c, nf


def feval(c, nf, y):
    out = torch.full_like(y, float(c[0])); idx = 1
    for k in range(1, nf + 1):
        out = out + float(c[idx]) * torch.cos(2 * np.pi * k * y) + float(c[idx + 1]) * torch.sin(2 * np.pi * k * y)
        idx += 2
    return out


c, nf = fourier_fit(Pcav)
for eps in (1.0e-2, 1.0e-3, 1.0e-4):
    psi = feval(c, nf, gy) * (1.0 + 1.0e-9 * torch.sin(2 * np.pi * gx) * torch.cos(2 * np.pi * gy))
    th = feval(*fourier_fit(theta_ref), gy)
    phi = psi + th - 1.0
    r, _ = pinn.residual(psi, th, phi, gx, gy, pack["fields"], cfg.xi(cfg.mu_ref), eps)
    print("  eps=%.0e : cavitated reference residual max|R|/(6xi)=%.4e  rms=%.4e"
          % (eps, float(torch.max(torch.abs(r)) / xi6), float(torch.sqrt(torch.mean(r ** 2)) / xi6)))
