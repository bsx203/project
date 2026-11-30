"""Evaluate the CODE's own residual on the run's ACTUAL saved field.

The backup holds psi (n_y, n_x) and theta with real X-dependence, so autograd
works. This tells us whether the code's reported res_scaled agreed with the
field it actually saved, or missed the missing cavitation.
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
import pinn

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs.prev_20261113_131214/step1_fields.npz", allow_pickle=True)
h = d["h"]; angle = d["angle"]
psi = np.asarray(d["psi"]); theta = np.asarray(d["theta"])
print("psi shape", psi.shape, "theta shape", theta.shape)
xi6 = 6.0 * cfg.xi(cfg.mu_ref)

pack = pinn._stack(cfg, h, angle, "cpu")
gx = pack["x"].clone().requires_grad_(True)
gy = pack["y"].clone().requires_grad_(True)
psi_t = torch.tensor(psi.reshape(-1, 1), dtype=torch.float64, requires_grad=True)
th_t = torch.tensor(theta.reshape(-1, 1), dtype=torch.float64)
phi_t = psi_t + th_t - 1.0
r, _ = pinn.residual(psi_t, th_t, phi_t, gx, gy, pack["fields"], cfg.xi(cfg.mu_ref), 1.0e-3)
print("code residual on the RUN's saved field: max|R|/(6xi) = %.4e" % float(torch.max(torch.abs(r)) / xi6))
print("                                          rms  = %.4e" % float(torch.sqrt(torch.mean(r ** 2)) / xi6))
print("run reported res_scaled ~ 2e-2 at the end; theta in [%.5f, %.5f]"
      % (theta.min(), theta.max()))
