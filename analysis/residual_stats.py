"""Residual statistics of the frozen+full-film state (max vs RMS).

`res_scaled = max|R|/(6xi)` is the reported inner criterion.  The thesis may
only need an L2/RMS bound.  This script loads the saved state/model, evaluates
the continuous residual on the collocation, and prints max/RMS/percentiles plus
the location of the max (edge vs interior).

Run: python analysis/residual_stats.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pinn
from params import Config


def main() -> None:
    root = HERE.parent
    d = np.load(root / "outputs" / "final_frozen2" / "step1_fields.npz")
    h = np.asarray(d["h"], dtype=float)
    angle = np.asarray(d["angle"], dtype=float)
    mu = float(d["mu"])
    cfg = Config()
    cfg.lbfgs_steps = 0
    eps = cfg.eps_end
    model = pinn.LipPINN(cfg.hidden, cfg.depth, front=True).double()
    model.set_bounds(cfg.phi_oil, cfg.phi_mud)
    model.load_state_dict(torch.load(root / "outputs" / "final_frozen2" / "pinn_final.pt",
                                     map_location="cpu"))
    model.eval()

    pack = pinn._stack(cfg, h, angle, "cpu")
    x, y = pack["x"], pack["y"]
    psi, theta, phi, frac = model(x, y, eps, return_frac=True)
    res, _ = pinn.residual(psi, theta, phi, x, y, pack["fields"], cfg.xi(mu), eps,
                           frac_in=frac)
    r = (res.abs() / (6.0 * cfg.xi(mu))).detach().numpy().ravel()
    yy = y.detach().numpy().ravel()
    xx = x.detach().numpy().ravel()

    i = int(np.argmax(r))
    print(f"n={r.size}  xi={cfg.xi(mu):.2f}  6xi={6*cfg.xi(mu):.1f}")
    print(f"max   = {r.max():.4e}   at Y={yy[i]:.4f}, X={xx[i]:.4f}")
    print(f"rms   = {np.sqrt(np.mean(r**2)):.4e}")
    print(f"mean  = {r.mean():.4e}   median = {np.median(r):.4e}")
    for q in (90, 95, 99, 99.9):
        print(f"p{q:<4}= {np.percentile(r, q):.4e}")
    print(f"fraction > 1e-3: {np.mean(r > 1e-3):.4f}   > 2e-3: {np.mean(r > 2e-3):.4f}")
    # edge vs interior
    edge = (yy < 0.05) | (yy > 0.95)
    print(f"edge (Y<0.05 or >0.95): max={r[edge].max():.4e} rms={np.sqrt(np.mean(r[edge]**2)):.4e}")
    inner = ~edge
    print(f"interior:               max={r[inner].max():.4e} rms={np.sqrt(np.mean(r[inner]**2)):.4e}")


if __name__ == "__main__":
    main()
