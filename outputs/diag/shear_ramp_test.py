"""Decisive check: does the shear-source continuation remove the tilt jump?

Reproduces the event that made res_scaled jump 8.99e-4 -> 8.19e0 in out.log.
Holds the network weights fixed (so the comparison isolates the source term) and
measures the residual the optimizer sees at step 1 of the opening pass:

  * OLD : the new texture angle is committed in one go (ramp pinned to 1)
  * NEW : the source is ramped in from the previous angle (ramp starts at 0)

With `ramp` the only difference, the jump is the source term's contribution.
"""

import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from params import Config
from pinn import _stack, _losses, LipPINN

cfg = Config()
d = np.load("outputs/step1_fields.npz", allow_pickle=True)
h = d["h"]
mu = float(d["mu"])
angle_old = np.full_like(h, cfg.theta0)   # pre-tilt axial texture: phi_scy == 0
angle_new = d["angle"]                     # the tilted field the run reached

model = LipPINN(cfg.hidden, cfg.depth).double()
model.set_bounds(cfg.phi_oil, cfg.phi_mud)
torch.manual_seed(cfg.seed)
# Any fixed state works: compare the *same* weights across ramps.
for p in model.parameters():
    with torch.no_grad():
        if p.dim() >= 2:
            p.normal_(0.0, 0.02)


def probe(angle_a, angle_b, ramp):
    pack = _stack(cfg, h, angle_b, "cpu", angle_prev=angle_a)
    pack["fields"]["shear_ramp"].fill_(ramp)
    total, parts, res, psi, theta = _losses(model, pack, cfg, mu, 1.0e-3)
    res_scaled = float(torch.max(torch.abs(res)).item() / (6.0 * cfg.xi(mu)))
    return res_scaled, float(parts["pde"])


pre_res, pre_l = probe(angle_old, angle_old, 0.0)
old_res, old_l = probe(angle_old, angle_new, 1.0)
print(f"pre-tilt (source identically 0)      : res_scaled={pre_res:.4e}  L_pde={pre_l:.4e}", flush=True)
print(f"OLD one-step commit (ramp=1)         : res_scaled={old_res:.4e}  L_pde={old_l:.4e}", flush=True)
print(f"        jump factor                  : {old_res / max(pre_res, 1e-300):.1f}x  on res, {old_l / max(pre_l, 1e-300):.1f}x on L_pde")
print(flush=True)
print("NEW continuation (same weights, ramp 0 -> 1):", flush=True)
first = None
for r in (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
    rs, lp = probe(angle_old, angle_new, r)
    if first is None:
        first = rs
    print(f"  ramp={r:4.2f} -> res_scaled={rs:.4e}  L_pde={lp:.4e}")
print(f"  step-1 jump vs pre-tilt: {first / max(pre_res, 1e-300):.2f}x  (was {old_res / max(pre_res, 1e-300):.1f}x)", flush=True)
print(flush=True)
same_res, same_l = probe(angle_new, angle_new, 1.0)
print(f"later passes (angle_prev == angle, ramp 1): res_scaled={same_res:.4e}  L_pde={same_l:.4e}", flush=True)
print(f"  identical to OLD one-step commit? {np.isclose(same_res, old_res, rtol=1e-9)}", flush=True)
