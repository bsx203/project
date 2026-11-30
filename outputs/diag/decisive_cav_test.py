"""Reviewer's decisive experiment: 1 pass x N steps on the frozen tilted (h, angle),
checking whether the reformulated F-Phi network drives theta_min below ~0.1.

Run on the state saved by the last full run (step1_fields.npz), whose texture is
already tilted (kappa ~ 0.036), so the shear source 6 xi k dphi_scy/dY is live.
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
import pinn

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs/step1_fields.npz")
h = d["h"]
angle = d["angle"]
print("frozen state: h in [%.3f, %.3f], angle in [%.4f, %.4f] rad, kappa_max=%.4f"
      % (h.min(), h.max(), angle.min(), angle.max(), np.abs(d["kappa"]).max()), flush=True)

steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
torch.manual_seed(0)
model = pinn.LipPINN(cfg.hidden, cfg.depth).double()
res = pinn.train_inner(
    model, cfg, h, angle, cfg.mu_ref, steps, "cpu",
    label="decisive",
    anneal=True, eps_from=2.0e-2, eps_to=1.0e-3,
    lr_from=1.0e-4, lr_to=1.0e-4,
)
rep = res["report"]
print("RESULT res_scaled=%.3e psi_max=%.4f" % (rep["res_scaled"], rep["psi_max"]), flush=True)
print("theta_min=%.4f theta_max=%.4f" % (res["theta"].min(), res["theta"].max()), flush=True)
print("psi range [%.4f, %.4f]" % (res["psi"].min(), res["psi"].max()), flush=True)
cav = (res["theta"] < 0.5).mean()
print("cavity fraction (theta<0.5) = %.1f%%" % (100 * cav), flush=True)
