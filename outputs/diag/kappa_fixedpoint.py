"""Isolated kappa fixed-point iteration, with h (and dp_dx) frozen.

Map:  kappa_{n+1} = d/dy [ Ct @ (tau_f(h) + friction*max(pasp(h),0)) ]

Because lip_traction ignores its angle argument and tau_asp depends only on h,
with h frozen this map does NOT depend on kappa at all. If so it is a ONE-SHOT,
not a contraction: it lands on kappa* in a single step and stays bit-for-bit.

Also iterates from several starting kappa to prove independence, and reports what
the outer loop's damped version (omega_t = 0.1) would need.
"""
import sys
import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import (
    tangential_matrix, kappa_from_displacement, fluid_gap, lip_traction,
    asperity_traction,
)

cfg = Config()
d = np.load("/data/JSMCX04/BSX-PINN/pinn_step1/outputs.prev_20261113_131214/step1_fields.npz", allow_pickle=True)
y_old = d["y"]
y = np.linspace(0.0, cfg.length_y, cfg.n_y)          # current code grid (odd, 241)
h = np.interp(y, y_old, d["h"])
# dp/dx of the frozen fluid field (independent of kappa here).
dpsi_dx = np.interp(y, y_old, np.gradient(d["psi"], y_old, axis=0)[:, 0])
dp_dx = dpsi_dx * cfg.delta_p / cfg.length_x

ct = tangential_matrix(cfg, y)
pasp = np.interp(y, y_old, d["pasp"])
tau_f, _ = lip_traction(cfg, h, np.full_like(h, cfg.theta0), cfg.mu_ref, dp_dx)
tau_a = asperity_traction(cfg, pasp)
kappa_star = kappa_from_displacement(ct @ (tau_f + tau_a), y)

print("frozen h in [%.3f, %.3f];  tau_f max|.|=%.3e Pa;  tau_asp max|.|=%.3e Pa"
      % (h.min(), h.max(), np.abs(tau_f).max(), np.abs(tau_a).max()))
print("kappa* = d/dy[Ct@(tau_f+tau_asp)]  -> max|kappa*|=%.4f  range [%+.4f, %+.4f]"
      % (np.abs(kappa_star).max(), kappa_star.min(), kappa_star.max()))
print()

for kappa0 in (0.0, 0.035, 0.5, 1.0):
    kappa = np.full_like(h, kappa0)
    print("start kappa = %.3f" % kappa0)
    for it in range(1, 6):
        # angle is passed but unused by the traction; the map ignores kappa.
        kappa_next = kappa_from_displacement(ct @ (tau_f + tau_a), y)
        dk = np.max(np.abs(kappa_next - kappa))
        print("   iter %d: max|kappa|=%.4f  |dkappa|_inf=%.3e" % (it, np.abs(kappa_next).max(), dk))
        kappa = kappa_next
        if dk == 0.0:
            break
    print()

print("=== damped outer-loop behaviour (omega_t = 0.1, as in the logs) ===")
for om in (0.1, 1.0):
    ut = np.zeros_like(h)
    kappa = np.zeros_like(h)
    ut_hat = ct @ (tau_f + tau_a)
    for it in range(1, 4):
        ut = (1.0 - om) * ut + om * ut_hat
        kappa = kappa_from_displacement(ut, y)
        print("   omega_t=%.1f iter %d: max|kappa|=%.4f" % (om, it, np.abs(kappa).max()))
    n = 200
    ut = np.zeros_like(h)
    for _ in range(n):
        ut = (1.0 - om) * ut + om * ut_hat
    kappa = kappa_from_displacement(ut, y)
    print("   omega_t=%.1f after %d iters: max|kappa|=%.4f (kappa*=%.4f)"
          % (om, n, np.abs(kappa).max(), np.abs(kappa_star).max()))
    print()
