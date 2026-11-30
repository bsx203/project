"""Directly exercise train_inner's shear-continuation path on a small grid.

Checks that the opening pass (a) actually commits the source when the network can
follow it, and (b) reports the ramp matching the weights it kept, so a stalled
pass resumes instead of pinning the source at zero. Also checks a later pass
(ramp_from == ramp_to == 1) is unaffected by the continuation.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from params import Config
from pinn import LipPINN, train_inner

cfg = Config()
cfg.n_y = 41
cfg.n_x = 8
cfg.lbfgs_steps = 0
y = np.linspace(0.0, 1.0, cfg.n_y)
h = 1.6 + 0.4 * np.cos(2.0 * np.pi * y)
angle_prev = np.full(cfg.n_y, cfg.theta0)
# A realistic per-tick angle change (the run injected |Δθ|_∞ = 0.012 rad).
angle_new = cfg.theta0 + 0.012 * np.sin(2.0 * np.pi * y)

model = LipPINN(cfg.hidden, cfg.depth).double()

t0 = time.perf_counter()
opening = train_inner(
    model, cfg, h, angle_new, cfg.mu_ref, steps=800, device="cpu",
    label="opening", anneal=True, eps_from=cfg.eps_open, eps_to=2.0e-2,
    lr_from=cfg.lr_start, lr_to=cfg.lr_end,
    angle_prev=angle_prev, ramp_from=0.0, ramp_to=1.0,
)
rep = opening["report"]
print(f"opening: steps_ran={rep['steps_ran']} shear_ramp={rep['shear_ramp']:.4f} "
      f"res_scaled(target)={rep['res_scaled']:.4e} blew_up={rep['blew_up']}  "
      f"({time.perf_counter() - t0:.1f}s)", flush=True)
assert rep["steps_ran"] > 1
# The network can follow a 0.012 rad source, so the pass must NOT pin the ramp back
# to step 1 (that was the bug in the first attempt).
assert rep["shear_ramp"] > 0.5, f"ramp pinned at {rep['shear_ramp']:.4f}"

# A later pass has ramp_from == ramp_to == 1: identical to the old residual.
later = train_inner(
    model, cfg, h, angle_new, cfg.mu_ref, steps=40, device="cpu",
    label="later", anneal=False, eps_to=2.0e-2, lr_fixed=cfg.lr_end,
    angle_prev=angle_new, ramp_from=1.0, ramp_to=1.0,
)
rep2 = later["report"]
print(f"later:   steps_ran={rep2['steps_ran']} shear_ramp={rep2['shear_ramp']:.4f} "
      f"res_scaled={rep2['res_scaled']:.4e} blew_up={rep2['blew_up']}", flush=True)
assert abs(rep2["shear_ramp"] - 1.0) < 1e-9
print("ramp path OK", flush=True)
