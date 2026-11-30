"""Phase 1: continuous-PINN xi continuation at a frozen textured state.

Keeps the autograd continuous PDE residual.  The only change is that the
Reynolds number xi is ramped from xi_scale=1 to the target, one training stage
per step, carrying the network weights across stages.  The cavity is expected
to appear as xi grows; if it does not by xi_scale~100, Phase 2 (front-aware
ansatz) is needed.

Run (short smoke test):
    python train_pinn_continuation.py --device cpu --stages 1,10 --steps 100
Run (full, GPU node):
    python train_pinn_continuation.py --device cuda --stages 1,3,10,30,100,300,1000,2419 --steps 3000
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import pinn
from params import Config

COUPLED = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/coupled_ref_fields.npz"
STEP1 = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/step1_fields.npz"
OUT = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/pinn_continuation_fields.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--stages", type=str, default="0.0025,0.005,0.01,0.02,0.04,0.075,0.12,0.18,0.25,0.35,0.5,0.7,0.85,1.0",
                    help="xi as FRACTIONS of the target xi=mu U Lx/(dp sigma^2)")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--state", choices=["step1", "coupled"], default="step1",
                    help="step1 = the document model's own h/angle; coupled = the 100-outer grid state")
    ap.add_argument("--texture", choices=["none", "groove"], default="none",
                    help="none = document statistical texture only; groove = discrete axial groove")
    ap.add_argument("--depth", type=float, default=0.8)
    ap.add_argument("--duty", type=float, default=0.3)
    ap.add_argument("--edge", type=float, default=0.04)
    ap.add_argument("--eps-start", type=float, default=0.1)
    ap.add_argument("--eps-end", type=float, default=0.02)
    ap.add_argument("--lr-start", type=float, default=1.0e-3)
    ap.add_argument("--lr-end", type=float, default=1.0e-4)
    ap.add_argument("--stop-res", type=float, default=1.0e-2)
    ap.add_argument("--stop-res-final", type=float, default=1.0e-3)
    ap.add_argument("--front", dest="front", action="store_true", default=True)
    ap.add_argument("--no-front", dest="front", action="store_false")
    ap.add_argument("--front-y1", type=float, default=0.20)
    ap.add_argument("--front-y2", type=float, default=0.88)
    ap.add_argument("--front-w", type=float, default=0.05)
    ap.add_argument("--init", type=str, default=None)
    ap.add_argument("--out", type=str, default=OUT)
    args = ap.parse_args()

    cfg = Config()
    cfg.lbfgs_steps = 0
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    d = np.load(STEP1 if args.state == "step1" else COUPLED)
    h = np.asarray(d["h"], dtype=float).reshape(-1)
    angle = np.asarray(d["angle"], dtype=float).reshape(-1)
    mu = float(d["mu"]) if "mu" in d else cfg.mu_ref

    import ref2d_tex
    X = np.linspace(0.0, 1.0, cfg.n_x, endpoint=False)
    if args.texture == "groove":
        gro = ref2d_tex.groove_profile(X, args.duty, args.edge)
        depth_sigma = args.depth * 1.0e-6 / cfg.sigma
        h2 = h[:, None] + depth_sigma * gro[None, :]
        print(f"[cont] device={device} state={args.state} TEXTURE=groove h2={h2.shape} "
              f"depth={args.depth}um duty={args.duty} mu={mu}")
    else:
        h2 = h
        print(f"[cont] device={device} state={args.state} TEXTURE=none (document statistical model) "
              f"h={h2.shape} mu={mu}")
    print(f"[cont] target xi={cfg.xi(mu):.2f}  6xi={6*cfg.xi(mu):.1f}")

    model = pinn.LipPINN(cfg.hidden, cfg.depth, front=args.front).double().to(device)
    model.set_bounds(cfg.phi_oil, cfg.phi_mud)
    if args.front:
        model.set_front_init(args.front_y1, args.front_y2, args.front_w, 0.1)
        print(f"[cont] front ansatz: y1={args.front_y1} y2={args.front_y2} w={args.front_w}")
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
        print(f"[cont] resumed from {args.init}")

    stages = [float(s) for s in args.stages.split(",") if s.strip()]
    hist = []
    t0 = time.time()
    for k, s in enumerate(stages):
        stop = args.stop_res_final if k == len(stages) - 1 else args.stop_res
        print("=" * 72)
        xi_abs = cfg.xi(mu) * s
        print(f"[cont] stage {k+1}/{len(stages)}  xi={xi_abs:.2f} (scale {s:g})  stop_res={stop:g}")
        trained = pinn.train_inner(
            model, cfg, h2, angle, mu=mu, steps=args.steps, device=str(device),
            label=f"xi{s:g}", anneal=True,
            eps_from=args.eps_start, eps_to=args.eps_end,
            lr_from=args.lr_start, lr_to=args.lr_end,
            stop_res=stop, xi_scale=s,
        )
        rep = trained["report"]
        rec = {
            "stage": k, "xi_scale": s, "xi": xi_abs,
            "res_scaled": rep["res_scaled"],
            "res_scaled_target": rep["res_scaled_target"],
            "theta_min": rep["theta_min"], "cav_frac": rep["cav_frac"],
            "psi_max": rep["psi_max"], "psi_std_x": rep["psi_std_x"],
            "steps_ran": rep["steps_ran"], "blew_up": rep["blew_up"],
            "l_bc": rep.get("bc", float("nan")),
        }
        hist.append(rec)
        print(f"[cont] xi={xi_abs:.2f}: res_stage={rec['res_scaled']:.3e} "
              f"res_target={rec['res_scaled_target']:.3e} "
              f"theta_min={rec['theta_min']:.4f} cav={100*rec['cav_frac']:.1f}% "
              f"psi_max={rec['psi_max']:.3f} L_bc={rec['l_bc']:.2e} steps={rec['steps_ran']}", flush=True)
        torch.save(model.state_dict(), args.out.replace(".npz", f"_stage{s:g}.pt"))

    # final field on the grid
    pack = pinn._stack(cfg, h2, angle, device)
    with torch.no_grad():
        psi, theta, phi = model(pack["x"], pack["y"], args.eps_end)
    shape = pack["shape"]
    psi = psi.detach().cpu().numpy().reshape(shape)
    theta = theta.detach().cpu().numpy().reshape(shape)
    phi = phi.detach().cpu().numpy().reshape(shape)
    pf = psi.mean(axis=1) * cfg.delta_p + cfg.p_cav
    np.savez(
        args.out, X=X, Y=np.linspace(0, 1, cfg.n_y), psi=psi, theta=theta, phi=phi,
        pf=pf, h=h, h2=h2, angle=angle, stages=np.array(stages), history=json.dumps(hist),
    )
    print(f"[cont] wrote {args.out}  ({time.time()-t0:.0f}s)")
    print(f"[cont] final cav(1-theta)={100*(1-theta.mean()):.1f}%  "
          f"cav(theta<0.5)={100*(theta<0.5).mean():.1f}%  "
          f"xstd_theta={theta.std(axis=1).mean():.3e}")
    with open(args.out.replace(".npz", "_history.json"), "w") as f:
        json.dump(hist, f, indent=1)


if __name__ == "__main__":
    main()
