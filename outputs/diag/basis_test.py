"""Closed-form least-squares: is the exact 1D solution representable by each
candidate Y-basis?  No training, no autograd — exact answer."""
import math
import sys

import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import fluid_gap, rotate_flow

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs/step1_fields.npz")
y_np, h_nom, angle = d["y"], d["h"], d["angle"]
Y = (y_np - y_np[0]) / (y_np[-1] - y_np[0])
h_fl = fluid_gap(h_nom, cfg)
fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
Kyy = fac["phi_yy"] * h_fl ** 3
phi_scy = fac["phi_scy"]
xi6 = 6.0 * cfg.xi(cfg.mu_ref)
inv = 1.0 / Kyy
C = ((cfg.phi_mud - cfg.phi_oil) - np.trapz(xi6 * phi_scy * inv, Y)) / np.trapz(inv, Y)
dpsi = (xi6 * phi_scy + C) * inv
Psi = cfg.phi_oil + np.concatenate([[0.0], np.cumsum(0.5 * (dpsi[:-1] + dpsi[1:]) * np.diff(Y))])

# solve for the free part w = Psi - lift, w(0)=w(1)=0
lift = (1 - Y) * cfg.phi_oil + Y * cfg.phi_mud
w = Psi - lift


def basis(kind):
    cols = []
    if kind == "linear":
        cols = [Y ** k for k in range(1, 41)]                 # polynomials y^1..y^40
    elif kind == "bare+poly":
        cols = [Y ** k for k in range(1, 21)]
    elif kind == "fourier":
        cols = []
        for n in range(1, 41):
            cols += [np.sin(np.pi * n * Y), 1 - np.cos(2 * np.pi * n * Y)]
    elif kind == "shrink":
        # Dirichlet basis on a sigmoid-warped coordinate: xx = sigmoid((Y-c)/s)
        for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.4):
            xx = 1 / (1 + np.exp(-(Y - 0.5) / s))
            xx = xx - (1 - Y) * xx[0] - Y * xx[-1]
            for n in range(1, 8):
                cols += [np.sin(np.pi * n * xx)]
    return np.array(cols).T


print(f"exact Psi: [{Psi.min():+.4f},{Psi.max():+.4f}]  |dPsi/dY|max={np.abs(dpsi).max():.1f}")
print(f"\n{'basis':>28}  {'#cols':>5}  {'max fit err':>12}  {'PDE resid/6xi':>14}")
for kind in ("bare+poly", "linear", "fourier", "shrink"):
    B = basis(kind)
    coef, *_ = np.linalg.lstsq(B, w, rcond=None)
    fit = lift + B @ coef
    err = np.abs(fit - Psi).max()
    dfit = np.gradient(fit, Y)
    r = Kyy * dfit - (xi6 * phi_scy + C)
    print(f"{kind:>28}  {B.shape[1]:>5}  {err:>12.3e}  {np.abs(r).max()/xi6:>14.3e}")

# also: fit with the ACTUAL network basis (bare y through a deep tanh) is not
# closed-form; instead show what a pure Fourier basis truncated at pinn's 6 freqs does
F = (1, 2, 3, 6, 10, 16)
cols = []
for n in F:
    cols += [np.sin(2 * np.pi * n * Y), 1 - np.cos(2 * np.pi * n * Y)]
B = np.array(cols).T
coef, *_ = np.linalg.lstsq(B, w, rcond=None)
fit = lift + B @ coef
r = Kyy * np.gradient(fit, Y) - (xi6 * phi_scy + C)
print(f"\n{'Fourier n∈{1,2,3,6,10,16} (X freqs)':>28}  {B.shape[1]:>5}  "
      f"{np.abs(fit-Psi).max():>12.3e}  {np.abs(r).max()/xi6:>14.3e}")
