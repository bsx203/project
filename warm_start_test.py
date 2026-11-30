"""Phase-2 warm-start test: fit the PINN to the 2-D reference's smooth cavity
band, then hold it with the PDE loss at the frozen (h, angle).

This isolates one question: can the network *stay* on the cavitating branch when
it is initialised there?  The earlier run failed because the lift put it on the
full-film branch and the loss had no drive across Phi = 0; this test starts from
outputs/ref2d_mean.npz (X-mean of the legal 2-D reference: cavity ~41%, p_f = 0
over y ~ 0.2..0.9) and then runs the code's own PDE loss with the unified gate.

Run:
    python warm_start_test.py --steps-fit 3000 --steps-pde 2000 --eps 0.02
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")

import pinn
from params import Config

FIELDS = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/step1_fields.npz"
REF = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/ref2d_mean.npz"
OUT_MODEL = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/warm_start_model.pt"


def load_targets(cfg: Config, device: torch.device, fit_nx: int = 4):
    ref = np.load(REF)
    X = ref["X"]
    Y = ref["Y"]
    phi_ref = ref["phi"]  # (n_y, n_x), X-uniform
    psi_ref = ref["psi"]
    th_ref = ref["theta"]
    nx = len(X)
    ny = len(Y)
    # The reference is X-uniform, so a few X columns are enough for the fit.
    xi = np.linspace(0.0, 1.0, fit_nx, endpoint=False)
    xx, yy = np.meshgrid(xi, Y, indexing="xy")
    phi_fit = np.repeat(phi_ref.mean(axis=1)[:, None], fit_nx, axis=1)
    x_t = torch.tensor(xx.reshape(-1, 1), dtype=torch.float64, device=device)
    y_t = torch.tensor(yy.reshape(-1, 1), dtype=torch.float64, device=device)
    phi_t = torch.tensor(phi_fit.reshape(-1, 1), dtype=torch.float64, device=device)
    return X, Y, x_t, y_t, phi_t, psi_ref, th_ref


def report_residual(model, cfg, h, angle, device, eps, tag):
    pack = pinn._stack(cfg, h, angle, device)
    total, parts, res, psi, theta = pinn._losses(model, pack, cfg, cfg.mu_ref, eps)
    xi6 = 6.0 * cfg.xi(cfg.mu_ref)
    res_scaled = float(torch.max(torch.abs(res)).item() / xi6)
    psi_np = psi.detach().cpu().numpy()
    th_np = theta.detach().cpu().numpy()
    print(f"[{tag}] res_scaled={res_scaled:.3e}  L_pde={float(parts['pde']):.3e}  "
          f"psi=[{psi_np.min():.4f},{psi_np.max():.4f}]  "
          f"theta=[{th_np.min():.4f},{th_np.max():.4f}]  "
          f"cav={100.0 * float((th_np < 0.5).mean()):.1f}%")
    return res_scaled, psi_np, th_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-fit", type=int, default=3000)
    ap.add_argument("--fit-nx", type=int, default=4)
    ap.add_argument("--only-fit", action="store_true")
    ap.add_argument("--use-base", action="store_true", default=True)
    ap.add_argument("--no-base", dest="use_base", action="store_false")
    ap.add_argument("--base2d", action="store_true")
    ap.add_argument("--ref", type=str, default=REF)
    ap.add_argument("--tex-depth", type=float, default=0.0, help="groove depth in um")
    ap.add_argument("--tex-duty", type=float, default=0.3)
    ap.add_argument("--tex-edge", type=float, default=0.04)
    ap.add_argument("--steps-pde", type=int, default=2000)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--lr-fit", type=float, default=1.0e-3)
    ap.add_argument("--steps-fit2", type=int, default=0)
    ap.add_argument("--lr-fit2", type=float, default=1.0e-4)
    ap.add_argument("--lr-pde", type=float, default=1.0e-4)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    cfg = Config()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    d = np.load(FIELDS)
    h = d["h"]
    angle = d["angle"]
    if args.tex_depth > 0.0:
        import ref2d_tex
        Xg = np.linspace(0.0, 1.0, cfg.n_x, endpoint=False)
        gro = ref2d_tex.groove_profile(Xg, args.tex_duty, args.tex_edge)
        h = h[:, None] + (args.tex_depth * 1.0e-6 / cfg.sigma) * gro[None, :]
        print(f"[tex] built 2-D h: depth={args.tex_depth}um shape={h.shape}")

    X, Y, x_t, y_t, phi_t, psi_ref, th_ref = load_targets(cfg, device, args.fit_nx)
    model = pinn.LipPINN(cfg.hidden, cfg.depth).double().to(device)
    model.set_bounds(cfg.phi_oil, cfg.phi_mud)

    # ---- 1) install the smooth cavity band ----------------------------------
    if args.use_base:
        refd = np.load(args.ref)
        if args.base2d:
            model.set_base(refd["phi"])
            print(f"[base] installed 2-D Phi(x,y) from {args.ref}, shape {refd['phi'].shape}")
        else:
            model.set_base(refd["phi"][:, 0])
            print("[base] installed X-mean Phi(y) as the fixed base")
        mse = 0.0
    else:
        opt = pinn._Adam(model.parameters(), lr=args.lr_fit)
        total_fit = args.steps_fit + args.steps_fit2
        for step in range(total_fit):
            opt.lr = args.lr_fit if step < args.steps_fit else args.lr_fit2
            opt.zero_grad()
            _, _, phi = model(x_t, y_t, args.eps)
            loss = torch.mean((phi - phi_t) ** 2)
            loss.backward()
            opt.step()
            if step == 0 or (step + 1) % 500 == 0 or step + 1 == args.steps_fit:
                print(f"[fit] step {step + 1}/{total_fit}  lr={opt.lr:.1e}  mse={float(loss):.3e}", flush=True)

        with torch.no_grad():
            _, _, phi_fit = model(x_t, y_t, args.eps)
            mse = float(torch.mean((phi_fit - phi_t) ** 2))
        print(f"[fit] final MSE(phi)={mse:.3e}")
    report_residual(model, cfg, h, angle, device, args.eps, "after fit")
    if args.only_fit:
        torch.save(model.state_dict(), OUT_MODEL)
        print(f"wrote {OUT_MODEL}")
        return

    # ---- 2) hold it with the PDE loss ---------------------------------------
    trained = pinn.train_inner(
        model, cfg, h, angle, mu=cfg.mu_ref,
        steps=args.steps_pde, device=str(device), label="warm",
        anneal=False, eps_from=args.eps, eps_to=args.eps,
        lr_from=args.lr_pde, lr_to=args.lr_pde, stop_res=cfg.res_tol,
    )
    rep = trained["report"]
    print("=" * 72)
    print("after PDE hold:")
    for k in ("res_scaled", "cav_scaled", "psi_max", "psi_std_x", "theta_min", "cav_frac", "steps_ran", "blew_up"):
        print(f"  {k:12s} = {rep[k]}")
    res_scaled, psi_np, th_np = report_residual(model, cfg, h, angle, device, args.eps, "after pde")

    # ---- 3) compare with the reference (X-mean) ------------------------------
    psi_mean = psi_np.reshape(len(Y), len(X)).mean(axis=1)
    th_mean = th_np.reshape(len(Y), len(X)).mean(axis=1)
    print(f"  vs reference: max|psi-psi_ref|={np.max(np.abs(psi_mean - psi_ref.mean(axis=1))):.4f}  "
          f"max|theta-theta_ref|={np.max(np.abs(th_mean - th_ref.mean(axis=1))):.4f}")
    print(f"  cavity: run {100.0 * float((th_np < 0.5).mean()):.1f}%  "
          f"ref {100.0 * float((th_ref < 0.5).mean()):.1f}%")

    torch.save(model.state_dict(), OUT_MODEL)
    print(f"wrote {OUT_MODEL}")


if __name__ == "__main__":
    main()
