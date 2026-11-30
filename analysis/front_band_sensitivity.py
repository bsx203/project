"""Initial-front-band sensitivity at the converged (h, angle, mu).

Question: does the PDE select the cavity extent, or is the 67% band inherited
from the front ansatz initialisation?

For each initial band (y1, y2), reset the front heads on the converged network
and retrain at fixed (h, angle, mu) with the same budget.  If all runs end at
the same cavity extent, the PDE selects it.  If each run stays near its initial
band, the extent is initialization-dominated.

Run (smoke): python analysis/front_band_sensitivity.py --device cpu --steps 100 --bands 0.45:0.55,0.999:0.9995
Run (full):  python analysis/front_band_sensitivity.py --device cuda --steps 3000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pinn
from params import Config
from physics import pumping_rate

DEFAULT_BANDS = "0.45:0.55,0.20:0.88,0.05:0.95,0.999:0.9995"


def run_case(model, cfg, h, angle, mu, y, y1, y2, steps, device, w=0.05,
             xi_stages=(0.25, 0.5, 1.0), hold_front=False):
    # A clean ansatz start: zero the head, keep the trained body as a feature
    # extractor.  Every case gets exactly the same xi/eps/lr schedule.
    model.set_front_init(y1, y2, w, p0=0.1)
    if hold_front:
        model.set_front_fixed(y1, y2, w)
    per = max(1, steps // len(xi_stages))
    eps_pairs = [(0.10, 0.02), (0.02, 0.01), (0.01, 1.0e-3)]
    trained = None
    for k, s in enumerate(xi_stages):
        eps_from, eps_to = eps_pairs[min(k, len(eps_pairs) - 1)]
        trained = pinn.train_inner(
            model, cfg, h, angle, mu=mu, steps=per, device=device,
            label=f"band {y1:g}-{y2:g} xi{s:g}", anneal=True,
            eps_from=eps_from, eps_to=eps_to,
            lr_from=cfg.lr_start, lr_to=cfg.lr_end,
            stop_res=cfg.res_tol, xi_scale=float(s),
        )
        print(f"  [band] {y1:g}-{y2:g} xi={s:g} res={trained['report']['res_scaled']:.3e} "
              f"cav={100*trained['report']['cav_frac']:.1f}% "
              f"theta_min={trained['report']['theta_min']:.4f}", flush=True)
    th = trained["theta"].mean(axis=1)
    cav = th < 0.5
    rep = trained["report"]
    Y = y / y[-1]
    # Reverse pumping rate at the frozen h/angle/mu (S2 normalisation).
    dpsi_dx, dpsi_dy, _ = pinn.axial_derivative_means(trained["psi"], cfg)
    flow = pumping_rate(cfg, h, angle, mu, dpsi_dx, dpsi_dy)
    q_ring = float(flow["q_ring"]) * 1e9
    return {
        "band": [y1, y2],
        "cav_frac": float(cav.mean()),
        "theta_min": float(th.min()),
        "cav_y_min": float(Y[cav].min()) if cav.any() else None,
        "cav_y_max": float(Y[cav].max()) if cav.any() else None,
        "q_ring_mm3s": q_ring,
        "res_scaled": float(rep["res_scaled"]),
        "psi_max": float(rep["psi_max"]),
        "steps_ran": int(rep.get("steps_ran", 0)),
        "blew_up": bool(rep.get("blew_up", False)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bands", default=DEFAULT_BANDS)
    ap.add_argument("--init", default=str(HERE.parent / "outputs" / "pinn_final.pt"))
    ap.add_argument("--state", default=str(HERE.parent / "outputs" / "step1_fields.npz"))
    ap.add_argument("--out", default=str(HERE.parent / "outputs" / "front_band_sensitivity.json"))
    ap.add_argument("--hold-front", dest="hold_front", action="store_true", default=False,
                    help="freeze the two fronts; only P is trained (controlled cavity extent)")
    args = ap.parse_args()

    cfg = Config()
    cfg.lbfgs_steps = 0
    d = np.load(args.state)
    h = np.asarray(d["h"], dtype=float).reshape(-1)
    angle = np.asarray(d["angle"], dtype=float).reshape(-1)
    mu = float(d["mu"])
    y = np.linspace(0.0, cfg.length_y, cfg.n_y)
    print(f"[band] state={args.state} mu={mu:.6f} h=[{h.min():.3f},{h.max():.3f}] "
          f"angle=[{np.degrees(angle.min()):.1f},{np.degrees(angle.max()):.1f}]deg")

    device = torch.device(args.device)
    bands = []
    for item in args.bands.split(","):
        a, b = item.split(":")
        bands.append((float(a), float(b)))

    rows = []
    for y1, y2 in bands:
        model = pinn.LipPINN(cfg.hidden, cfg.depth, front=True).double().to(device)
        model.set_bounds(cfg.phi_oil, cfg.phi_mud)
        model.load_state_dict(torch.load(args.init, map_location=device))
        print("=" * 72)
        print(f"[band] start y1={y1:g} y2={y2:g}  steps={args.steps}")
        rec = run_case(model, cfg, h, angle, mu, y, y1, y2, args.steps, args.device,
                       hold_front=args.hold_front)
        rows.append(rec)
        print(f"[band] y1={y1:g} y2={y2:g} -> cav={100*rec['cav_frac']:.1f}% "
              f"Y=[{rec['cav_y_min']},{rec['cav_y_max']}] "
              f"theta_min={rec['theta_min']:.4f} Q={rec['q_ring_mm3s']:.1f} mm3/s "
              f"res={rec['res_scaled']:.3e} "
              f"steps={rec['steps_ran']} blew={rec['blew_up']}", flush=True)
        Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
