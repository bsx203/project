"""beta stability boundary of the COUPLED (h, kappa) outer loop, WITH the code's
own load_reducing_beta line search.

The earlier coupled run used a FIXED beta and oscillated at 1e-3. The real solver
never does that: every outer it searches film_beta_ladder with load_reducing_beta
and picks the candidate that most lowers the load. This script replicates that
mechanism (plus adapt_beta growth) and sweeps beta_max to find where the loop is
stable, so a change to params.py is grounded rather than guessed.

Fluid solve is the exact X-uniform 1D cavitating Reynolds (fast, X-uniform).
"""
import sys
import numpy as np

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")
from params import Config
from physics import (
    GreenwoodWilliamson, initial_gap, normal_matrix, tangential_matrix,
    lip_traction, asperity_traction, kappa_from_displacement, texture_angle,
    load_ratio, fluid_gap, rotate_flow,
)
from run_step1 import load_psc, damped_film_step, film_beta_ladder, load_reducing_beta

cfg = Config()
y, psc = load_psc(cfg)
gw = GreenwoodWilliamson(cfg)
cn = normal_matrix(cfg, y)
ct = tangential_matrix(cfg, y)
Y = (y - y[0]) / (y[-1] - y[0])
dY = np.diff(Y)
xi6 = 6.0 * cfg.xi(cfg.mu_ref)


def solve_fluid(h, angle):
    h_fl = fluid_gap(h, cfg)
    fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    Kyy = fac["phi_yy"] * h_fl ** 3
    pscy = fac["phi_scy"]

    def march(C):
        P = np.empty_like(Y); P[0] = cfg.phi_oil
        for i in range(len(Y) - 1):
            F_i = 1.0 if P[i] > 0.0 else 0.0
            d1 = (xi6 * F_i * pscy[i] + C) / Kyy[i]
            d2 = (xi6 * F_i * pscy[i + 1] + C) / Kyy[i + 1]
            P[i + 1] = P[i] + 0.5 * (d1 + d2) * dY[i]
            if P[i + 1] < 0.0:
                P[i + 1] = 0.0
        return P

    lo, hi = -1e7, 1e7
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if march(mid)[-1] < cfg.phi_mud:
            lo = mid
        else:
            hi = mid
    P = march(0.5 * (lo + hi))
    return P, np.where(P > 1e-12, 1.0, 0.0)


def iterate(beta_max, omega_h=0.003, outers=200, omega_t=1.0, use_linesearch=True):
    h = np.clip(initial_gap(cfg, psc, y, gw), gw.h_grid[0], cfg.h_max)
    angle = np.full_like(h, cfg.theta0)
    kappa = np.zeros_like(h)
    ut = np.zeros_like(h)
    beta = omega_h
    prev_inc = None
    streak = 0
    hist = {"kappa": [], "cav": [], "load": [], "beta": []}
    for outer in range(outers):
        P, theta = solve_fluid(h, angle)
        pf = P * cfg.delta_p + cfg.p_cav
        pasp = gw.pressure_of(h)
        rel = load_ratio(pf, pasp, psc, y)
        delta_big_h = cn @ (pf + pasp - psc) / cfg.sigma

        if use_linesearch:
            ladder = film_beta_ladder(beta, cfg.beta_min, beta_max)
            bb, br = load_reducing_beta(cfg, gw, y, h, pf, pasp, psc, delta_big_h, ladder, rel)
            use_b = bb if bb is not None else max(beta * 0.5, cfg.beta_min)
        else:
            use_b = beta
        step, capped = damped_film_step(delta_big_h, use_b, cfg.h_step_max)
        film_inc = float(np.max(np.abs(delta_big_h)))
        h = np.clip(h + step, gw.h_grid[0], cfg.h_max)

        # adapt_beta (matches run_step1.adapt_beta)
        if prev_inc is not None:
            if film_inc > prev_inc:
                beta = max(use_b * 0.5, cfg.beta_min); streak = 0
            elif film_inc < prev_inc:
                streak += 1
                beta = min(use_b * 1.25, beta_max) if streak >= 2 else use_b
            else:
                beta = use_b
        else:
            beta = use_b
        prev_inc = film_inc

        tau_f, _ = lip_traction(cfg, h, angle, cfg.mu_ref, np.zeros_like(h))
        tau_a = asperity_traction(cfg, pasp)
        ut_hat = ct @ (tau_f + tau_a)
        ut = (1.0 - omega_t) * ut + omega_t * ut_hat
        kappa = kappa_from_displacement(ut, y)
        angle_new = texture_angle(kappa, cfg.theta0)
        if cfg.angle_step_max > 0.0:
            d = angle_new - angle; m = np.max(np.abs(d))
            if m > cfg.angle_step_max:
                angle_new = angle + d * (cfg.angle_step_max / m)
        angle = angle_new

        hist["kappa"].append(float(np.abs(kappa).max()))
        hist["cav"].append(100 * float((theta < 0.5).mean()))
        hist["load"].append(rel)
        hist["beta"].append(float(use_b))
    return hist


print("with line search (as in the solver), 300 outers each:")
print("  %-10s %-26s %-20s %s" % ("beta_max", "kappa tail mean[min,max]",
                                  "cav% tail", "load tail mean"))
rows = []
for beta_max in (3.0e-3, 2.5e-3, 2.0e-3, 1.0e-4, 3.0e-4):
    hist = iterate(beta_max, outers=300)
    k = np.array(hist["kappa"]); c = np.array(hist["cav"]); l = np.array(hist["load"])
    kk = k[-100:]; cc = c[-100:]; ll = l[-100:]
    print("  %.1e   %.4f [%.4f, %.4f]   %5.1f [%.1f, %.1f]   %.3e"
          % (beta_max, kk.mean(), kk.min(), kk.max(), cc.mean(), cc.min(), cc.max(), ll.mean()))
    rows.append((beta_max, kk.max() - kk.min(), ll.mean()))

print()
print("amplitude (kappa spread) vs beta_max:")
for bm, amp, lm in rows:
    flag = "  <-- STABLE" if amp < 5e-3 and lm < cfg.load_tol else ""
    print("  beta_max=%.1e  kappa_amp=%.5f  load=%.3e%s" % (bm, amp, lm, flag))

print()
print("amplitude (kappa spread) vs beta_max:")
for bm, amp, lm in rows:
    print("  beta_max=%.0e  kappa_amp=%.5f  load=%.3e" % (bm, amp, lm))
