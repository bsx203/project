"""Definitive diagnostic: what is the fluid field, and why won't it solve?

Uses the SAME operator the solver codes in pinn.residual(), evaluated on the
X-uniform frozen state, on (a) the run's own Psi and (b) the exact solution.
"""
import math
import sys

import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import fluid_gap, rotate_flow, average_gap

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs/step1_fields.npz")
y_np, h_nom, angle, kappa = d["y"], d["h"], d["angle"], d["kappa"]
Y = (y_np - y_np[0]) / (y_np[-1] - y_np[0])
h_fl = fluid_gap(h_nom, cfg)
fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
Kyy = fac["phi_yy"] * h_fl ** 3
phi_scy = fac["phi_scy"]
dphi_scy = np.gradient(phi_scy, Y)
xi = cfg.xi(cfg.mu_ref)
xi6 = 6.0 * xi
inv = 1.0 / Kyy

# --- exact full-film 1D (residual 0 by construction) ---
C = ((cfg.phi_mud - cfg.phi_oil) - np.trapz(xi6 * phi_scy * inv, Y)) / np.trapz(inv, Y)
dpsi_ex = (xi6 * phi_scy + C) * inv
Psi_ex = cfg.phi_oil + np.concatenate([[0.0], np.cumsum(0.5 * (dpsi_ex[:-1] + dpsi_ex[1:]) * np.diff(Y))])


def residual(psi, cav):
    """pinn.residual() reduced to X-uniform: div - 6xi*cav*dphi_scy/dY."""
    dp = np.gradient(psi, Y)
    div = np.gradient(Kyy * dp, Y)
    return div - xi6 * cav * dphi_scy


R_ex = residual(Psi_ex, np.ones_like(Y))
Psi_run = d["psi"].mean(axis=1)
cav_run = 1.0 - d["theta"].mean(axis=1)     # cav = 1 - theta in full-film terms
R_run = residual(Psi_run, np.ones_like(Y))

print("=" * 74)
print("1) THE FROZEN OPERATOR  (X-uniform reduction)")
print("=" * 74)
print(f"  xi = {xi:.1f}    6*xi = {xi6:.0f}")
print(f"  Dirichlet span  = {cfg.phi_mud - cfg.phi_oil:.4f}")
print(f"  phi_scy         = [{phi_scy.min():+.5f}, {phi_scy.max():+.5f}]")
print(f"  dphi_scy/dY     = [{dphi_scy.min():+.4f}, {dphi_scy.max():+.4f}]")
print(f"  6*xi*max|dphi|  = {xi6*np.abs(dphi_scy).max():.1f}")
print(f"  Kyy = phi_yy*H^3= [{Kyy.min():.3f}, {Kyy.max():.3f}]")

print()
print("=" * 74)
print("2) EXACT SOLUTION OF THE CODE'S OWN EQUATION")
print("=" * 74)
print(f"  Psi exact       = [{Psi_ex.min():+.4f}, {Psi_ex.max():+.4f}]")
print(f"  goes negative   = {Psi_ex.min() < 0}   -> the model MUST cavitate")
print(f"  nodes Psi<0     = {(Psi_ex < 0).sum()}/{len(Psi_ex)} = {(Psi_ex<0).mean()*100:.0f}% of the contact")
print(f"  |dPsi/dY| max   = {np.abs(dpsi_ex).max():.1f}")
print(f"  its residual    = {np.abs(R_ex).max()/(xi6):.3e}  (zero by construction)")

print()
print("=" * 74)
print("3) WHAT THE RUN PRODUCED")
print("=" * 74)
print(f"  Psi (X-mean)    = [{Psi_run.min():.4f}, {Psi_run.max():.4f}]")
print(f"  theta           = [{d['theta'].min():.6f}, {d['theta'].max():.6f}]")
print(f"  1-theta max     = {1-d['theta'].min():.2e}   -> essentially NO cavitation")
print(f"  |R| max/(6xi)   = {np.abs(R_run).max()/xi6:.4f}")
print(f"  exact is        = 0")
print(f"  run-vs-exact    = max|Psi_run - Psi_ex| = {np.abs(Psi_run-Psi_ex).max():.4f}")

print()
print("=" * 74)
print("4) WHERE THE RESIDUAL LIVES")
print("=" * 74)
i = int(np.argmax(np.abs(R_run)))
print(f"  max |R| at Y    = {Y[i]:.4f}  (node {i})")
print(f"  there: dphi_scy/dY = {dphi_scy[i]:+.3f}, 6xi*dphi = {xi6*dphi_scy[i]:+.1f}")
print(f"         Kyy = {Kyy[i]:.4f}, Psi_run' = {np.gradient(Psi_run,Y)[i]:+.4f}")
print(f"  => the residual is dominated by the shear source 6xi*dphi_scy/dY,")
print(f"     which the network never cancelled.")

print()
print("=" * 74)
print("5) SCALE COMPARISON: shear swing vs boundary data")
print("=" * 74)
print(f"  shear-driven Psi swing  = {Psi_ex.max()-Psi_ex.min():.3f}")
print(f"  Dirichlet span          = {cfg.phi_mud-cfg.phi_oil:.3f}")
print(f"  ratio                   = {(Psi_ex.max()-Psi_ex.min())/(cfg.phi_mud-cfg.phi_oil):.1f} : 1")
print(f"  => the boundary data is a ~1% perturbation on a shear-dominated field.")
