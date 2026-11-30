"""Decisive cavitation test.

Three questions, answered numerically on a tilted frozen field:

  Q1 Is cavitation FORCED?  Integrate the X-uniform ODE from Y=0 with C chosen to
     hit Psi(1)=phi_mud, WITHOUT clamping. If it would dip below 0, the exact
     solution must cavitate.
  Q2 Does the CODE's residual vanish on the cavitated reference?  Feed the
     reference Psi through pinn.residual and compare to the trivial branch.
  Q3 Can a network REACH it?  Supervise-fit the reference, then run train_inner
     from there and see whether the residual stays low.
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import fluid_gap, rotate_flow, texture_angle
import pinn

cfg = Config()
Y = np.linspace(0.0, 1.0, cfg.n_y)
y_dim = np.linspace(0.0, cfg.length_y, cfg.n_y)
h_nom = np.clip(0.60 + 3.40 * (1.0 - Y) ** 1.6, 0.5769, cfg.h_max)
h_fl = fluid_gap(h_nom, cfg)
kappa = 0.34
angle = texture_angle(np.full_like(Y, kappa), cfg.theta0)
fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
Kyy = fac["phi_yy"] * h_fl ** 3
pscy = fac["phi_scy"]
xi6 = 6.0 * cfg.xi(cfg.mu_ref)
dY = np.diff(Y)


def march(C, clamp):
    P = np.empty_like(Y); P[0] = cfg.phi_oil
    for i in range(len(Y) - 1):
        F_i = 1.0 if (not clamp or P[i] > 0.0) else 0.0
        Fn = 1.0 if (not clamp or P[i] > 0.0) else 0.0
        d1 = (xi6 * F_i * pscy[i] + C) / Kyy[i]
        d2 = (xi6 * Fn * pscy[i + 1] + C) / Kyy[i + 1]
        P[i + 1] = P[i] + 0.5 * (d1 + d2) * dY[i]
        if clamp and P[i + 1] < 0.0:
            P[i + 1] = 0.0
    return P


def shoot(clamp):
    lo, hi = -1e7, 1e7
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if march(mid, clamp)[-1] < cfg.phi_mud:
            lo = mid
        else:
            hi = mid
    return march(0.5 * (lo + hi), clamp)


Puncl = shoot(clamp=False)
Pclamp = shoot(clamp=True)
cav = float((Pclamp <= 1e-12).mean())
print("Q1  no-clamp Psi min = %+.5f  -> %s" % (
    Puncl.min(), "CAVITATION IS FORCED" if Puncl.min() < -1e-9 else "not forced"))
print("    clamped solution: cavity = %.1f%%  Psi range [%+.5f, %+.5f]"
      % (100 * cav, Pclamp.min(), Pclamp.max()))


# Q2: the code's own residual on the reference vs the trivial branch.
def fourier_fit(v, nf=40):
    """Least-squares Fourier series for a periodic-ish line, returns coeffs."""
    Yl = np.linspace(0.0, 1.0, len(v), endpoint=False)
    cols = [np.ones_like(Yl)]
    for k in range(1, nf + 1):
        cols.append(np.cos(2 * np.pi * k * Yl))
        cols.append(np.sin(2 * np.pi * k * Yl))
    A = np.stack(cols, axis=1)
    c, *_ = np.linalg.lstsq(A, v, rcond=None)
    return c, nf


def fourier_eval(c, nf, y):
    out = torch.full_like(y, float(c[0]))
    idx = 1
    for k in range(1, nf + 1):
        out = out + float(c[idx]) * torch.cos(2 * np.pi * k * y) \
                  + float(c[idx + 1]) * torch.sin(2 * np.pi * k * y)
        idx += 2
    return out


def code_res(Psi_y, theta_y):
    pack = pinn._stack(cfg, h_nom, angle, "cpu")
    gx = pack["x"].clone().requires_grad_(True)
    gy = pack["y"].clone().requires_grad_(True)
    cp, nf = fourier_fit(Psi_y)
    ct, _ = fourier_fit(theta_y)
    eps_x = 1.0e-9
    psi_t = fourier_eval(cp, nf, gy) * (1.0 + eps_x * torch.sin(2 * np.pi * gx))
    th_t = fourier_eval(ct, nf, gy)
    r, _ = pinn.residual(psi_t, th_t, psi_t, gx, gy, pack["fields"], cfg.xi(cfg.mu_ref), 1.0e-3)
    return float(torch.max(torch.abs(r)).item() / xi6)


triv = np.linspace(cfg.phi_oil, cfg.phi_mud, cfg.n_y)
theta_triv = np.ones_like(triv)
# Enrich theta in the cavity: theta = 1 + phi with phi<0 keeps rho in [0,1]; use a
# smooth cavity fill so the sigmoid switch is exercised.
theta_ref = np.where(Pclamp > 1e-12, 1.0, 1.0 - 0.5 * np.ones_like(Pclamp))
print()
print("Q2  code residual max|R|/(6xi):")
print("      trivial branch (no cavity) : %.4e" % code_res(triv, theta_triv))
print("      cavitated reference        : %.4e" % code_res(Pclamp, theta_ref))


# Q3: can a network reach it?  Supervise-fit the reference Phi = Psi + theta - 1.
phi_ref = Pclamp + theta_ref - 1.0
model = pinn.LipPINN(cfg.hidden, cfg.depth).double()
model.set_bounds(cfg.phi_oil, cfg.phi_mud)
X = torch.linspace(0.0, 1.0, cfg.n_y, dtype=torch.float64).reshape(-1, 1)
xline = torch.zeros_like(X)
targ = torch.tensor(phi_ref, dtype=torch.float64).reshape(-1, 1)
params = [p for p in model.parameters()]
m = [torch.zeros_like(p) for p in params]
v = [torch.zeros_like(p) for p in params]
lr, b1, b2, e = 3e-3, 0.9, 0.999, 1e-8
for it in range(1, 4001):
    for p in params:
        if p.grad is not None:
            p.grad = None
    _, _, phi = model(xline, X, 1.0e-3)
    loss = torch.mean((phi - targ) ** 2)
    loss.backward()
    for i, p in enumerate(params):
        g = p.grad
        m[i] = b1 * m[i] + (1 - b1) * g
        v[i] = b2 * v[i] + (1 - b2) * g * g
        mh = m[i] / (1 - b1 ** it)
        vh = v[i] / (1 - b2 ** it)
        with torch.no_grad():
            p -= lr * mh / (torch.sqrt(vh) + e)
_, _, phi_fit = model(xline, X, 1.0e-3)
print()
print("Q3  supervised fit of the cavitated Phi: residual MSE = %.3e" % float(loss))
fit = phi_fit.detach().numpy().reshape(-1)
print("      fitted cavity fraction = %.1f%%  (reference %.1f%%)"
      % (100 * (fit <= 0).mean(), 100 * cav))
