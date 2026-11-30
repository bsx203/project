"""Coupled (h, angle) outer loop driven by the 2-D textured reference solver.

This is the pragmatic path agreed after the PINN warm start failed: the
resolution-free grid solve in ref2d_tex is used as the fluid field, so the
load feedback sees a real cavity (p_f ~ 0 over the band) instead of the PINN's
full-film branch.  The PINN is left out of this loop for now.

Per outer:
    Psi, theta = ref2d_tex.solve(h, angle, mu)      (warm-started from the last Psi)
    pf   = axial mean of Psi*Delta p + p_cav
    pasp = GW pressure(h)
    h   += damped beta * C (pf + pasp - psc)/sigma
    ut   -> kappa -> angle  (relaxed, capped; never one-shot 0.34)

Run:
    python run_coupled_ref.py --outers 30 --depth 0.8 --duty 0.3 --nx 64 --eps 0.05
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import ref2d_tex
from params import Config
from physics import (
    GreenwoodWilliamson,
    asperity_traction,
    kappa_from_displacement,
    lip_traction,
    load_ratio,
    normal_matrix,
    tangential_matrix,
    texture_angle,
)
from run_step1 import damped_film_step, load_psc

HERE = Path(__file__).resolve().parent
FIELDS = str(HERE / "outputs" / "full_ffilm" / "step1_fields.npz")
OUT = str(HERE / "outputs" / "coupled_ref_fields.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outers", type=int, default=30)
    ap.add_argument("--depth", type=float, default=0.8)
    ap.add_argument("--duty", type=float, default=0.3)
    ap.add_argument("--edge", type=float, default=0.04)
    ap.add_argument("--nx", type=int, default=64)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=1.0e-3)
    ap.add_argument("--omega-t", type=float, default=0.5)
    ap.add_argument("--angle-step", type=float, default=0.15)
    ap.add_argument("--fields", type=str, default=FIELDS,
                    help="base state for y/h/angle (default: outputs/full_ffilm)")
    ap.add_argument("--mu", type=float, default=None,
                    help="override viscosity; default from --fields/--init")
    ap.add_argument("--init", type=str, default=None,
                    help="previous coupled_ref_fields.npz to continue from")
    ap.add_argument("--out", type=str, default=OUT)
    args = ap.parse_args()

    cfg = Config()
    d = np.load(args.fields)
    y = d["y"]
    h = d["h"].copy()
    angle = d["angle"].copy()
    kappa = d.get("kappa", np.zeros_like(h)).copy()
    ut = d.get("ut", np.zeros_like(h)).copy()
    mu = float(args.mu) if args.mu is not None else (
        float(d["mu"]) if "mu" in d else cfg.mu_ref
    )
    _, psc = load_psc(cfg)
    gw = GreenwoodWilliamson(cfg)
    cn = normal_matrix(cfg, y)
    ct = tangential_matrix(cfg, y)

    phi_prev = None
    if args.init:
        p = Path(args.init)
        if p.exists():
            d0 = np.load(p)
            # Continue the (h, angle) outer loop from the previous coupled state.
            if "h" in d0 and len(d0["h"]) == len(y):
                h = d0["h"].copy()
            if "angle" in d0:
                angle = d0["angle"].copy()
            if "kappa" in d0:
                kappa = d0["kappa"].copy()
            if "ut" in d0:
                ut = d0["ut"].copy()
            if args.mu is None and "mu" in d0:
                mu = float(d0["mu"])
            if "phi" in d0 and d0["phi"].shape == (len(y), args.nx):
                phi_prev = d0["phi"].copy()
            elif "psi" in d0 and "theta" in d0:
                # F-Phi identity: Phi = Psi + theta - 1.  Older outputs did not
                # save phi; reconstruct it so the Newton solve starts from the
                # previous cavity pattern instead of re-seeding from scratch.
                phi_prev = np.asarray(d0["psi"]) + np.asarray(d0["theta"]) - 1.0
            print(f"[coupled] warm start from {args.init}: "
                  f"h[{h.min():.3f},{h.max():.3f}] mu={mu:.5f} "
                  f"phi={'yes' if phi_prev is not None else 'no'}")
    beta = float(args.beta)
    hist = []
    t0 = time.time()
    for outer in range(args.outers):
        diag, coef = ref2d_tex.solve(
            args.nx, args.eps, args.depth, args.duty, args.edge, cfg,
            max_newton=20, h_in=h, angle_in=angle, mu=mu, init_phi=phi_prev,
        )
        psi = diag["psi"]
        theta = diag["theta"]
        phi_prev = diag["phi"].copy()
        if diag["res_max"] > 1.0e-2:
            print(f"[{outer:02d}] WARNING res={diag['res_max']:.2e} > 1e-2")
        pf = psi.mean(axis=1) * cfg.delta_p + cfg.p_cav
        pasp = gw.pressure_of(h)
        rel = load_ratio(pf, pasp, psc, y)

        delta_big_h = cn @ (pf + pasp - psc) / cfg.sigma
        film_inc = float(np.max(np.abs(delta_big_h)))

        print(f"[{outer:02d}] res={diag['res_max']:.2e} cav={100*diag['cav_deficit']:.1f}% "
              f"Q0={diag['Q0']:+.3e} Q1={diag['Q1']:+.3e} mass={diag['mass_rel']:.2e} "
              f"pf=[{pf.min()/1e6:.2f},{pf.max()/1e6:.2f}]MPa load={rel:.2e} "
              f"film_inc={film_inc:.2e} beta={beta:.1e} h=[{h.min():.2f},{h.max():.2f}] "
              f"kappa_max={np.max(np.abs(kappa)):.3f}", flush=True)

        hist.append({
            "outer": outer, "res": diag["res_max"], "cav": diag["cav_deficit"],
            "cav_frac_50": diag["cav_frac_50"],
            "Q0": diag["Q0"], "Q1": diag["Q1"], "mass_rel": diag["mass_rel"],
            "load": rel, "film_inc": film_inc, "h_min": float(h.min()),
            "h_max": float(h.max()), "kappa_max": float(np.max(np.abs(kappa))),
            "pf_min": float(pf.min()), "pf_max": float(pf.max()), "beta": float(beta),
        })

        stop = rel <= cfg.load_tol and film_inc <= cfg.film_tol
        if stop:
            print(f"[{outer:02d}] converged: load={rel:.2e} film_inc={film_inc:.2e}")
            break
        if outer == args.outers - 1:
            break

        # film update (trust-regioned beta)
        step, capped = damped_film_step(delta_big_h, beta, cfg.h_step_max)
        h = np.clip(h + step, gw.h_grid[0], cfg.h_max)
        if film_inc > hist[-2]["film_inc"] if len(hist) > 1 else False:
            beta = max(beta * 0.5, cfg.beta_min)

        # relaxed tangential update: kappa from the current traction, angle by kappa
        dx = 1.0 / args.nx
        dpsi_dx = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2.0 * dx)
        dp_dx = dpsi_dx.mean(axis=1) * cfg.delta_p / cfg.length_x
        tau_f, _ = lip_traction(cfg, h, angle, mu, dp_dx)
        tau_a = asperity_traction(cfg, pasp)
        ut_hat = ct @ (tau_f + tau_a)
        ut = (1.0 - args.omega_t) * ut + args.omega_t * ut_hat
        kappa_new = kappa_from_displacement(ut, y)
        angle_new = texture_angle(kappa_new, cfg.theta0)
        delta_a = angle_new - angle
        peak = float(np.max(np.abs(delta_a)))
        if peak > args.angle_step:
            delta_a = delta_a * (args.angle_step / peak)
        angle = angle + delta_a
        kappa = np.tan(cfg.theta0 - angle)

    np.savez(
        args.out, y=y, h=h, angle=angle, kappa=kappa, ut=ut,
        psi=psi, theta=theta, phi=phi_prev, pf=pf, pasp=pasp, psc=psc,
        Q0=diag["Q0"], Q1=diag["Q1"], mass_rel=diag["mass_rel"],
        depth_um=args.depth, duty=args.duty, edge=args.edge, eps=args.eps, mu=mu,
    )
    print(f"wrote {args.out}  ({time.time()-t0:.0f}s)")
    with open(args.out.replace(".npz", "_history.json"), "w") as f:
        json.dump(hist, f, indent=1)


if __name__ == "__main__":
    main()
