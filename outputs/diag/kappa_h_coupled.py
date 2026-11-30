"""Coupled (h, kappa) fixed-point iteration, fast surrogate fluid solve.

Why not the PINN: the film update needs only pf = axial mean of Psi, and kappa is
driven ~7x more by tau_asp(h) than by the fluid (and tau_asp depends only on h).
So drive the loop with the EXACT X-uniform 1D cavitating Reynolds solution instead
of a PINN that is still 1e-2 away from converged. This isolates the h <-> kappa
fixed point from the PINN's own convergence, and runs in milliseconds per outer.

Loop per outer:
    Psi, theta = 1D cavitating solve on (h, angle)
    pf   = Psi * delta_p + p_cav
    pasp = gw.pressure_of(h)
    h   += beta * cn @ (pf + pasp - psc) / sigma        (trust-regioned)
    ut_hat = ct @ (tau_f(h) + friction*max(pasp,0));  ut = (1-w) ut + w ut_hat
    kappa = d(ut)/dy ;  angle = pi/2 - arctan(kappa)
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
from run_step1 import load_psc, damped_film_step

cfg = Config()
y, psc = load_psc(cfg)
gw = GreenwoodWilliamson(cfg)
cn = normal_matrix(cfg, y)
ct = tangential_matrix(cfg, y)
Y = (y - y[0]) / (y[-1] - y[0])
dY = np.diff(Y)
xi6 = 6.0 * cfg.xi(cfg.mu_ref)


def solve_fluid(h, angle):
    """Exact X-uniform cavitating Reynolds on (h, angle). Returns Psi, theta."""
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
    theta = np.where(P > 1e-12, 1.0, 0.0)
    return P, theta


def iterate(omega_t, beta, outers=40):
    h = np.clip(initial_gap(cfg, psc, y, gw), gw.h_grid[0], cfg.h_max)
    angle = np.full_like(h, cfg.theta0)
    kappa = np.zeros_like(h)
    ut = np.zeros_like(h)
    print("   omega_t=%.2f beta=%.1e" % (omega_t, beta))
    print("   %4s %11s %9s %8s %11s %9s" % ("out", "kappa_max", "dkappa", "cav%", "load", "h_min"))
    prev_dec = 0
    hist = {"outer": [], "kappa": [], "kerr": [], "cav": [], "load": [], "hmin": []}
    for outer in range(outers):
        P, theta = solve_fluid(h, angle)
        pf = P * cfg.delta_p + cfg.p_cav
        pasp = gw.pressure_of(h)
        rel = load_ratio(pf, pasp, psc, y)
        cav = float((theta < 0.5).mean())

        delta_big_h = cn @ (pf + pasp - psc) / cfg.sigma
        step, capped = damped_film_step(delta_big_h, beta, cfg.h_step_max)
        h = np.clip(h + step, gw.h_grid[0], cfg.h_max)

        # X-uniform fluid => dpsi_dx = 0.
        tau_f, _ = lip_traction(cfg, h, angle, cfg.mu_ref, np.zeros_like(h))
        tau_a = asperity_traction(cfg, pasp)
        ut_hat = ct @ (tau_f + tau_a)
        ut = (1.0 - omega_t) * ut + omega_t * ut_hat
        kappa_new = kappa_from_displacement(ut, y)
        kerr = float(np.max(np.abs(kappa_new - kappa)))
        kappa = kappa_new
        angle_new = texture_angle(kappa, cfg.theta0)
        if cfg.angle_step_max > 0.0:
            d = angle_new - angle
            m = np.max(np.abs(d))
            if m > cfg.angle_step_max:
                angle_new = angle + d * (cfg.angle_step_max / m)
        angle = angle_new
        hist["outer"].append(outer); hist["kappa"].append(float(np.abs(kappa).max()))
        hist["kerr"].append(kerr); hist["cav"].append(100 * cav)
        hist["load"].append(rel); hist["hmin"].append(float(h.min()))
        if outer < 12 or outer % 4 == 0 or outer == outers - 1:
            print("   %4d %11.5f %9.2e %8.1f %11.3e %9.3f%s" %
                  (outer, np.abs(kappa).max(), kerr, 100 * cav, rel, h.min(),
                   " trust" if capped else ""), flush=True)
    return kappa, h, angle, hist


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [(1.0, 1.0e-3), (0.3, 1.0e-3), (1.0, 3.0e-4), (0.5, 1.0e-3)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    print("\n=== last-60-outer statistics ===")
    print("  %-16s  kappa mean[min,max]      cavity%% mean[min,max]   load mean" % "run")
    for om, beta in runs:
        kappa, h, angle, hist = iterate(om, beta, outers=200)
        lbl = "wt=%.1f, b=%.0e" % (om, beta)
        axes[0].plot(hist["outer"], hist["kappa"], label=lbl)
        axes[1].plot(hist["outer"], hist["cav"], label=lbl)
        axes[2].plot(hist["outer"], hist["load"], label=lbl)
        km = np.array(hist["kappa"][-60:]); cm = np.array(hist["cav"][-60:]); lm = np.array(hist["load"][-60:])
        print("  %-16s  %.4f [%.4f, %.4f]   %5.1f [%5.1f, %5.1f]   %.3e"
              % (lbl, km.mean(), km.min(), km.max(), cm.mean(), cm.min(), cm.max(), lm.mean()))
    axes[0].axhline(0.3465, color="k", ls="--", lw=1, label="one-shot kappa*")
    axes[0].axhline(0.05, color="r", ls=":", lw=1, label="kappa_tol")
    axes[0].set_xlabel("outer"); axes[0].set_ylabel("max|kappa|"); axes[0].set_title("kappa")
    axes[1].set_xlabel("outer"); axes[1].set_ylabel("cavity %"); axes[1].set_title("cavity fraction")
    axes[2].set_xlabel("outer"); axes[2].set_ylabel("load ratio"); axes[2].set_title("normal load error")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("Coupled (h, kappa) fixed-point iteration (exact 1D fluid)")
    fig.tight_layout()
    out = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/diag/kappa_h_coupled.png"
    fig.savefig(out, dpi=110)
    print("wrote", out)
