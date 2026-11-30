"""Solve the code's OWN X-uniform Reynolds equation with the F-phi cavitation
complementarity, to see what the fluid field should actually look like.

Equation (X-uniform, K=1, phi_cc=0, no Couette since d/dX=0):
    d/dY [ Kyy dPsi/dY ] = 6 xi * F * dphi_scy/dY ,   Psi = F*Phi >= 0
Integrate once:  Kyy dPsi/dY = 6 xi * F * phi_scy + C
Full film F=1; cavity F=0 and Psi=0. Shooting on C so that Psi(1)=phi_mud,
with the Psi>=0 clamp producing the cavity plateau.
"""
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
h = np.diff(Y)


def march(C):
    """Integrate from Y=0 with Psi(0)=phi_oil, clamping at 0 (cavity)."""
    P = np.empty_like(Y)
    P[0] = cfg.phi_oil
    F = np.ones_like(Y)
    dP = np.empty_like(Y)
    for i in range(len(Y) - 1):
        F_i = 1.0 if P[i] > 0.0 else 0.0
        dP[i] = (xi6 * F_i * phi_scy[i] + C) / Kyy[i]
        P[i + 1] = P[i] + 0.5 * (dP[i] + (xi6 * F_i * phi_scy[i + 1] + C) / Kyy[i + 1]) * h[i]
        if P[i + 1] < 0.0:
            P[i + 1] = 0.0
    F = (P > 1e-12).astype(float)
    return P, F


# bisection on C so that Psi(end) = phi_mud
lo, hi = -1e5, 1e5
for _ in range(80):
    mid = 0.5 * (lo + hi)
    P, F = march(mid)
    if P[-1] < cfg.phi_mud:
        lo = mid          # C too small -> Psi too low -> raise C
    else:
        hi = mid
C = 0.5 * (lo + hi)
P, F = march(C)
cavfrac = 1.0 - F.mean()

print("=" * 72)
print("CODE'S OWN 1D PROBLEM WITH CAVITATION (F-phi complementarity)")
print("=" * 72)
print(f"  C (integration const)  = {C:+.4f}")
print(f"  Psi range              = [{P.min():.5f}, {P.max():.5f}]   (>=0 enforced)")
print(f"  Dirichlet span         = {cfg.phi_mud-cfg.phi_oil:.4f}")
print(f"  cavity nodes           = {int((F==0).sum())}/{len(F)} = {cavfrac*100:.1f}% of the contact")
z = np.where(F == 0)[0]
if z.size:
    print(f"  cavity spans Y         = [{Y[z.min()]:.4f}, {Y[z.max()]:.4f}]")
print(f"  |dPsi/dY| max          = {np.abs(np.gradient(P,Y)).max():.1f}")

print()
print("=" * 72)
print("COMPARISON")
print("=" * 72)
print(f"  {'quantity':>26} {'should be':>14} {'run produced':>16}")
Psi_run = d["psi"].mean(axis=1)
print(f"  {'Psi_min':>26} {P.min():>14.5f} {Psi_run.min():>16.5f}")
print(f"  {'Psi_max':>26} {P.max():>14.5f} {Psi_run.max():>16.5f}")
print(f"  {'cavitated fraction':>26} {cavfrac*100:>13.1f}% {'~0%':>16}")
print(f"  {'theta_min':>26} {'(cavity)':>14} {d['theta'].min():>16.4f}")

# what the run's theta implies for the liquid fraction
print()
print(f"  run theta range        = [{d['theta'].min():.5f}, {d['theta'].max():.5f}]")
print(f"  => run says 'no cavitation anywhere'; the equation says {cavfrac*100:.0f}% is cavitated.")

# residual of the run field against the cavitated equation
dPr = np.gradient(Psi_run, Y)
R_run = np.gradient(Kyy * dPr, Y) - xi6 * F * np.gradient(phi_scy, Y)
print(f"\n  residual of the RUN field vs the cavitated equation: "
      f"max|R|/(6xi) = {np.abs(R_run).max()/xi6:.4f}")
