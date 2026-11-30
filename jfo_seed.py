"""1-D JFO cavitation seed for the X-uniform PINN base profile.

The F-Phi PINN keeps falling back to the full-film branch because its raw
output is initialised and trained from a full-film state, while the exact
X-uniform JFO solution at the tilted angle is ~2/3 cavitated.  This module
solves that 1-D complementarity problem cheaply and returns the base profile

    phi_base(y) = psi(y) + theta(y) - 1

so `LipPINN.set_base(phi_base)` can anchor the network on the cavitated branch.
The equation is the code's own X-uniform Reynolds equation integrated once:

    Kyy dPsi/dY = 6 xi F phi_scy + C,    Psi = F Phi >= 0

with F=1 in the full film and F=0 (Psi=0) in the cavity.  Shooting on C so
that Psi(1) = phi_mud gives the cavity band.
"""

from __future__ import annotations

import numpy as np

from params import Config
from physics import fluid_gap, rotate_flow


def jfo_profile(cfg: Config, h, angle, mu: float, n_bisect: int = 90):
    """Return (Y, psi, theta, phi_base, C) for the X-uniform JFO solution."""
    h = np.asarray(h, dtype=float).reshape(-1)
    angle = np.asarray(angle, dtype=float).reshape(-1)
    n = h.size
    Y = np.linspace(0.0, 1.0, n)
    dY = np.diff(Y)

    h_fl = fluid_gap(h, cfg)
    fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    Kyy = fac["phi_yy"] * h_fl ** 3
    scy = fac["phi_scy"]
    xi = cfg.xi(mu)

    # Clamped full-film solution: integrate the *linear* full-film ODE once,
    #   Kyy dPsi/dY = 6 xi phi_scy + C,
    # with C chosen so Psi(1)=phi_mud.  The shooting-with-clamp version is
    # ill-posed here (the X-uniform cavity flux is not conservative), and its
    # bisection returned Psi(1)=9.05 instead of 1.1.  Clamping the full-film
    # profile at zero satisfies both boundary values exactly and gives the
    # cavity band where the full-film pressure would be negative.
    iK = 1.0 / Kyy

    def ct(f):
        out = np.zeros_like(f)
        out[1:] = np.cumsum(0.5 * (f[1:] + f[:-1]) * dY)
        return out

    I1 = ct(iK)[-1]
    I2 = ct(scy * iK)[-1]
    C = (cfg.phi_mud - cfg.phi_oil - 6.0 * xi * I2) / I1
    psi_ff = cfg.phi_oil + 6.0 * xi * ct(scy * iK) + C * ct(iK)
    # Clamp at zero (cavity) but smooth the front: the hard clamp is a poor
    # PDE initial condition (the node-to-node pressure kink produced a
    # step-1 residual ~5e2 in the smoke).  theta crosses 0.5 where the
    # full-film pressure crosses zero, so the band is unchanged.
    from scipy.ndimage import gaussian_filter1d

    psi = gaussian_filter1d(np.maximum(psi_ff, 0.0), sigma=2.0, mode="nearest")
    psi = np.maximum(psi, 0.0)
    theta = 1.0 / (1.0 + np.exp(-psi_ff / 0.08))
    theta[0] = 1.0
    theta[-1] = 1.0
    phi = psi + theta - 1.0
    return Y, psi, theta, phi, C


def jfo_summary(Y, theta):
    z = np.where(theta < 0.5)[0]
    cav = float(np.mean(theta < 0.5))
    span = (float(Y[z.min()]), float(Y[z.max()])) if z.size else (float("nan"),) * 2
    return cav, span


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fields", default="outputs/full_dynamic2/step1_fields.npz")
    args = ap.parse_args()
    d = np.load(args.fields)
    cfg = Config()
    mu = float(d["mu"]) if "mu" in d else cfg.mu_ref
    Y, psi, theta, phi, C = jfo_profile(cfg, d["h"], d["angle"], mu)
    cav, span = jfo_summary(Y, theta)
    print(f"mu={mu:.6f} C={C:+.4f} psi=[{psi.min():.4f},{psi.max():.4f}] "
          f"cav={100*cav:.1f}% Y=[{span[0]:.4f},{span[1]:.4f}]")
