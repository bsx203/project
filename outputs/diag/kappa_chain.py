"""Trace the outer-loop kappa chain on the real field.

kappa = d(ut)/dy, with ut = ct @ (tau_f + tau_asperity). Check which term dominates
and whether the magnitude is physically sensible.
"""
import sys
import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import lip_traction, asperity_traction, tangential_matrix, fluid_gap

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs.prev_20261113_131214/step1_fields.npz", allow_pickle=True)
print("keys:", list(d.keys()))
y = d["y"]
ut = d["ut"]; kappa = d["kappa"]
tau_f_b = d.get("tau_f"); tau_asp_b = d.get("tau_asp")
h = d["h"]; angle = d["angle"]

print("y in [%.3e, %.3e] (len_y=%.3e), dy=%.3e" % (y.min(), y.max(), cfg.length_y, y[1] - y[0]))
print()
print("--- stored chain ---")
print("ut      range [%+.3e, %+.3e] m" % (ut.min(), ut.max()))
print("kappa   range [%+.4e, %+.4e]  max|kappa|=%.4e" % (kappa.min(), kappa.max(), np.abs(kappa).max()))
if tau_f_b is not None:
    print("tau_f   range [%+.3e, %+.3e] Pa  max|.|=%.3e" % (tau_f_b.min(), tau_f_b.max(), np.abs(tau_f_b).max()))
if tau_asp_b is not None:
    print("tau_asp range [%+.3e, %+.3e] Pa  max|.|=%.3e" % (tau_asp_b.min(), tau_asp_b.max(), np.abs(tau_asp_b).max()))
print()

# Recompute the chain to see the split
pasp = d.get("pasp")
print("--- physical scales ---")
print("shear_modulus G = %.4e Pa ; 1/(piG) = %.4e m/Pa" % (cfg.shear_modulus, 1.0 / (np.pi * cfg.shear_modulus)))
print("fluid gap  h*sigma: h in [%.3f, %.3f] -> gap in [%.3e, %.3e] m"
      % (h.min(), h.max(), fluid_gap(h, cfg).min() * cfg.sigma, fluid_gap(h, cfg).max() * cfg.sigma))
print("mu*U/gap (Couette shear scale) ~ %.3e .. %.3e Pa"
      % (cfg.mu_ref * cfg.speed / (fluid_gap(h, cfg).max() * cfg.sigma),
         cfg.mu_ref * cfg.speed / (fluid_gap(h, cfg).min() * cfg.sigma)))
if pasp is not None:
    print("pasp range [%.3e, %.3e] Pa" % (pasp.min(), pasp.max()))
print()

if tau_f_b is not None:
    # which traction dominates?
    print("--- traction split ---")
    print("max|tau_f| = %.3e Pa ; max|tau_asp| = %.3e Pa" % (np.abs(tau_f_b).max(), np.abs(tau_asp_b).max()))
    print("ratio max|tau_asp|/max|tau_f| = %.3f" % (np.abs(tau_asp_b).max() / max(np.abs(tau_f_b).max(), 1e-30)))

print()
print("--- is kappa a gradient of ut? check consistency ---")
kap_re = np.gradient(ut, y)
print("max|dkappa| between stored and d(ut)/dy = %.3e" % np.max(np.abs(kap_re - kappa)))
print("ut span = %.3e m ; dy = %.3e m -> kappa scale ~ ut_span/len_y = %.3e"
      % (ut.max() - ut.min(), y[1] - y[0], (ut.max() - ut.min()) / cfg.length_y))
print("stored max|kappa| = %.3e" % np.abs(kappa).max())
