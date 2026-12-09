"""Step-1 hierarchical iteration.

Order, matching section 2.1:

1. Build H0 from the linear fluid pressure and the Greenwood-Williamson inverse.
2. Train the fluid network on the frozen gap, angle and viscosity.
3. Check the axial load and the unrelaxed ‖ΔH‖_∞. If either fails, take a
   damped opening step H ← H + β ΔH, then cap that step at h_step_max, and
   return to step 2. Both checks use the undamped ΔH. A load that already
   passes is not a reason to skip a still-large shape correction, and the
   texture shear is computed only after both checks pass.
4. Update the texture angle from the lip traction and return to step 2 until
   the angle used in the flow factors matches the angle implied by the traction.
5. Update the viscosity from the bulk temperature using L_h and return to
   step 2 until |μ_new - μ| is below the tolerance.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from params import Config
from physics import (
    GreenwoodWilliamson,
    asperity_traction,
    friction_torque,
    initial_gap,
    kappa_from_displacement,
    lip_traction,
    load_ratio,
    fluid_gap,
    normal_matrix,
    pumping_rate,
    rotate_flow,
    tangential_matrix,
    temperature_rise,
    texture_angle,
)
from pinn import LipPINN, _Adam, _grad, axial_derivative_means, axial_pressure, train_inner
from jfo_seed import jfo_profile, jfo_summary
from ref2d_tex import groove_profile
from plots import save_figures


def load_psc(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Solver y grid and the FEM static pressure interpolated onto it.

    Psc.dat is the raw FEM export on its own uniform grid (cfg.psc_nodes nodes)
    and is never rewritten. The solver interpolates it onto its own grid, whose
    node count n_y is chosen for the discretisation rather than by the export.
    """
    psc = np.loadtxt(cfg.psc_path, dtype=float)
    if psc.size != cfg.psc_nodes:
        raise ValueError(
            f"Psc.dat has {psc.size} nodes, config expects psc_nodes={cfg.psc_nodes}"
        )
    y = np.linspace(0.0, cfg.length_y, cfg.n_y)
    if psc.size != cfg.n_y:
        y_src = np.linspace(0.0, cfg.length_y, psc.size)
        psc = np.interp(y, y_src, psc)
    return y, psc


def prepare(cfg: Config):
    y, psc = load_psc(cfg)
    gw = GreenwoodWilliamson(cfg)
    h0 = np.clip(initial_gap(cfg, psc, y, gw), gw.h_grid[0], cfg.h_max)
    demand = np.maximum(psc - cfg.p_oil, psc / 10000.0)
    saturated = int(np.sum(demand > gw.pressure_max * (1.0 - 1.0e-6)))
    below_fit = int(np.sum(h0 < cfg.flow_fit_h))
    on_floor = int(np.sum(h0 < cfg.h_min))
    return {
        "y": y,
        "psc": psc,
        "gw": gw,
        "h0": h0,
        "cn": normal_matrix(cfg, y),
        "ct": tangential_matrix(cfg, y),
        "saturated": saturated,
        "below_fit": below_fit,
        "on_floor": on_floor,
    }


def damped_film_step(delta_big_h: np.ndarray, beta: float, h_step_max: float) -> tuple[np.ndarray, bool]:
    """Opening step β ΔH, then scaled so its infinity norm is at most h_step_max.

    The sign is the elastic opening: positive (pf + pasp − psc) increases H.
    """
    step = float(beta) * np.asarray(delta_big_h, dtype=float)
    peak = float(np.max(np.abs(step))) if step.size else 0.0
    capped = peak > h_step_max > 0.0
    if capped:
        step = step * (h_step_max / peak)
    return step, capped


def film_subrelax(cfg: Config, case: dict, pf: np.ndarray, h: np.ndarray,
                  beta: float, steps: int) -> tuple[np.ndarray, float, float, bool, float, list]:
    """Fixed-pf contact sub-iterations for the film gap.

    Recompute pasp(h) and h <- h + beta*C(pf+pasp-psc)/sigma for `steps`
    sub-iterations, reusing the current fluid pressure.  This is the pure-h
    diagnostic loop; it is much faster than one damped step per outer.
    Returns (h, applied_max_step, final_residual_sigma, capped).
    """
    C = case["cn"]; gw = case["gw"]; psc = case["psc"]; sig = cfg.sigma
    h = np.asarray(h, dtype=float).copy()
    h_start = h.copy()
    applied = 0.0
    residual = float("inf")
    capped = False
    sub_trace = []
    for it in range(max(0, int(steps))):
        pasp = gw.pressure_of(h)
        d = C @ (pf + pasp - psc) / sig
        residual = float(np.max(np.abs(d)))
        step = float(beta) * d
        peak = float(np.max(np.abs(step)))
        if peak > cfg.h_step_max > 0.0:
            step = step * (cfg.h_step_max / peak)
            capped = True
            peak = cfg.h_step_max
        h = np.clip(h + step, gw.h_grid[0], cfg.h_max)
        applied = max(applied, peak)
        if it % 10 == 0 or it == int(steps) - 1:
            sub_trace.append((it + 1, residual))
        if residual <= cfg.film_sub_tol:
            break
    h_change = float(np.max(np.abs(h - h_start)))
    return h, applied, residual, capped, h_change, sub_trace


def tangential_update(cfg: Config, case: dict, h, angle, mu: float, dp_dx, pasp, ut, kappa):
    """One relaxed/limited u_t -> kappa -> angle update.

    Returns (ut_new, kappa_new, angle_new, kappa_err, pre_angle, delta_angle).
    The caller applies it only when kappa_err > cfg.kappa_tol.

    kappa_mode="local"     : pointwise du_t/dy (the raw material-line slope)
    kappa_mode="effective" : contact-averaged slope (u_t(1)-u_t(0))/L, applied
                             as a single texture angle.  He's Fig. (b) u_t has
                             a smooth 280->350 um rise with a small end drop;
                             the effective slope (~0.05) is the angle-relevant
                             quantity, while the pointwise max (~0.87 at the
                             asperity peak) is a local edge value that produced
                             the spurious 131 deg tilt.
    """
    tau_f, _ = lip_traction(cfg, h, angle, mu, dp_dx)
    tau_a = asperity_traction(cfg, pasp)
    ut_hat = case["ct"] @ (tau_f + tau_a)
    ut_new = ut_hat if cfg.omega_t >= 1.0 else (1.0 - cfg.omega_t) * ut + cfg.omega_t * ut_hat
    y = case["y"]
    mode = getattr(cfg, "kappa_mode", "local")
    if mode == "effective":
        def _eff(u):
            return float((u[-1] - u[0]) / (y[-1] - y[0]))

        kerr = abs(_eff(ut_hat) - float(np.mean(kappa)))
        keff = _eff(ut_new)
        kappa_used = np.full_like(y, keff)
    else:
        kappa_hat = kappa_from_displacement(ut_hat, y)
        kappa_used = kappa_from_displacement(ut_new, y)
        kerr = float(np.max(np.abs(kappa_hat - kappa)))
        # Local kappa is physical (He's kappa(Y) runs 0.14 -> 0.03 -> negative
        # at the mud side) but the compliance edge produces a spurious spike
        # (~0.87).  Smooth with edge padding, then optionally clip.
        n_sm = int(getattr(cfg, "kappa_smooth", 0))
        if n_sm > 1:
            k = np.ones(n_sm) / float(n_sm)
            pad = n_sm // 2
            kappa_used = np.convolve(np.pad(kappa_used, pad, mode="edge"), k, mode="valid")
        k_max = float(getattr(cfg, "kappa_max", 0.0))
        if k_max > 0.0:
            kappa_used = np.clip(kappa_used, -k_max, k_max)
    pre_angle = angle.copy()
    angle_new = texture_angle(kappa_used, cfg.theta0)
    delta = angle_new - angle
    cap = cfg.angle_step_max
    if cap > 0.0 and np.max(np.abs(delta)) > cap:
        delta = np.clip(delta, -cap, cap)
        angle_new = angle + delta
        kappa_used = np.tan(cfg.theta0 - angle_new)
    return ut_new, kappa_used, angle_new, kerr, pre_angle, delta



def textured_qy_spread(cfg, h_flow, angle, psi, mu: float) -> float:
    """X-mean axial-flux spread for the 2-D textured field.

    He S2: q_Y = -h^3(phi_yx dPsi/dX + phi_yy K dPsi/dY) + 6 xi phi_scy.
    Steady periodic continuity makes the X-mean of q_Y independent of Y; the
    X-derivative terms average out.  This is the textured counterpart of the
    1-D pumping_rate diagnostic, which is not valid once h depends on X.
    """
    ny, nx = psi.shape
    ang2 = (np.broadcast_to(np.asarray(angle, dtype=float)[:, None], h_flow.shape)
            if np.ndim(angle) == 1 else np.asarray(angle, dtype=float))
    hg = fluid_gap(h_flow, cfg)
    fac = rotate_flow(hg, ang2, cfg.gamma, cfg.sigma1, cfg.sigma2)
    h3 = hg ** 3
    kyy = fac["phi_yy"] * h3
    kxy = fac["phi_xy"] * h3
    dpsi_dy = np.gradient(psi, axis=0) * (ny - 1)
    dpsi_dx = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) * (0.5 * nx)
    qy = -(kyy * cfg.aspect * dpsi_dy + kxy * dpsi_dx) + 6.0 * cfg.xi(mu) * fac["phi_scy"]
    qm = qy.mean(axis=1)
    return float((qm.max() - qm.min()) / max(abs(qm.mean()), 1.0e-30))



def model_flux(cfg, model, h, angle, mu: float, device=None):
    """q_Y from the MODEL's autograd flux (same object as L_qy).

    The saved-field pumping_rate uses np.gradient of the sampled X-mean, which
    disagrees with the model's autograd flux (diag4: model L_qy~1e-8 but the
    saved q_spread=0.43).  Use the autograd flux for the q_spread gate and Q.
    """
    import torch
    import pinn as _p

    dev = device or next(model.parameters()).device
    pack = _p._stack(cfg, h, angle, dev)
    x, y, fields = pack["x"], pack["y"], pack["fields"]
    shape = pack["shape"]
    psi, theta, phi = model(x, y, cfg.eps_end)
    psi_y = _p._grad(psi, y).reshape(shape)
    psi_x = _p._grad(psi, x).reshape(shape)
    kyy = fields["kyy"].reshape(shape)
    kxy = fields["kxy"].reshape(shape)
    scy = fields["phi_scy"].reshape(shape)
    q_shear = 6.0 * cfg.xi(mu) * scy
    q_pres = -(kyy * cfg.aspect * psi_y + kxy * psi_x)
    q = q_pres + q_shear
    # He S2: Q_y = (σ³Δp/12μ) ∫_0^1 q_Y dX.  Integrate q_Y over the normalized
    # X ∈ [0,1] explicitly (trapezoidal rule).  X is periodic so q(1)=q(0); the
    # last sample is closed by appending q[:, 0] at X=1.
    q_np = q.detach().cpu().numpy()                     # (ny, nx)
    nx = q_np.shape[1]
    _x_int = np.linspace(0.0, 1.0, nx + 1)

    def _integrate_x(field):
        arr = field.detach().cpu().numpy()
        closed = np.concatenate([arr, arr[:, :1]], axis=1)
        return np.trapz(closed, _x_int, axis=1)         # ∫ f dX over one period

    qm = _integrate_x(q)
    qm_sh = _integrate_x(q_shear)
    qm_pr = _integrate_x(q_pres)
    scale_p = cfg.sigma ** 3 * cfg.delta_p / (12.0 * mu)
    scale_r = scale_p * cfg.periods
    i_max = int(np.argmax(np.abs(qm)))
    flow = {
        "q_y": qm,
        "q_shear": qm_sh,
        "q_pres": qm_pr,
        "q_ring_shear": float(qm_sh[0]) * scale_r,
        "q_ring_pres": float(qm_pr[0]) * scale_r,
        "q_period": qm * scale_p,
        "q_period_y": qm * scale_p,
        "q_period_oil": float(qm[0]) * scale_p,
        "q_period_contact": float(qm[i_max]) * scale_p,
        "q_ring": float(qm[0]) * scale_r,
        "q_ring_oil": float(qm[0]) * scale_r,
        "q_ring_mean": float(qm.mean()) * scale_r,
        "q_ring_contact": float(qm[i_max]) * scale_r,
        "q_contact_y": float(i_max / max(len(qm) - 1, 1)),
    }
    spread = float((qm.max() - qm.min()) / max(abs(qm.mean()), 1.0e-30))
    return flow, spread

def refresh_jfo_base(model, cfg, h, angle, mu: float, tag: str = "") -> None:
    """Anchor the F-Phi field on the cavitated JFO branch and reset its head.

    After the texture tilts, the exact X-uniform solution is largely cavitated
    (the full-film pressure goes negative).  The trained full-film raw output
    otherwise relaxes straight back to the full-film minimum.  set_base installs
    the clamped full-film JFO profile as a fixed base; zeroing the head makes the
    field start exactly at that base, so the next inner pass trains the
    correction on the cavitated branch instead of re-selecting the wrong one.
    """
    if getattr(model, "front", False):
        return True
    Y, psi, theta, phi_base, C = jfo_profile(cfg, h, angle, mu)
    model.set_base(phi_base)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
    cav, span = jfo_summary(Y, theta)
    print(
        f"[base] JFO anchor{(' ' + tag) if tag else ''}: cav={100 * cav:.1f}% "
        f"Y=[{span[0]:.3f},{span[1]:.3f}] C={C:+.3f}; base set, head reset",
        flush=True,
    )
    return True


def adapt_beta(beta: float, film_inc: float, previous: float | None, streak: int, beta_min: float, beta_max: float) -> tuple[float, int]:
    """Halve β when the unrelaxed ‖ΔH‖_∞ grows. After two smaller steps, raise it toward beta_max."""
    if previous is None:
        return beta, 0
    if film_inc > previous:
        return max(beta * 0.5, beta_min), 0
    if film_inc < previous:
        streak += 1
        if streak >= 2:
            beta = min(beta * 1.25, beta_max)
        return beta, streak
    return beta, 0


def film_beta_ladder(beta: float, beta_min: float, beta_max: float) -> np.ndarray:
    """Geometric β candidates around the current value, spanning beta_min..beta_max."""
    lo = max(float(beta_min), 1.0e-6)
    hi = max(float(beta_max), lo * 2.0)
    ladder = lo * (hi / lo) ** np.linspace(0.0, 1.0, 13)
    return np.unique(np.clip(np.append(ladder, [beta, beta * 0.5, beta * 2.0]), lo, hi))


def load_reducing_beta(
    cfg: Config,
    gw: GreenwoodWilliamson,
    y: np.ndarray,
    h: np.ndarray,
    pf: np.ndarray,
    pasp: np.ndarray,
    psc: np.ndarray,
    delta_big_h: np.ndarray,
    beta_ladder: np.ndarray,
    rel_now: float,
) -> tuple[float | None, float]:
    """Pick the candidate β whose damped step most reduces the load deficit.

    The elastic step H ← H + β ΔH is linear in the pressures, but p_asp(H) is
    strongly nonlinear inside the contact: at the current state dp_asp/dH is
    ~13× stiffer than 1/diag(C), so β = ω_h overshoots and turns a 2.9e-2 load
    deficit into 5.4e-2. Evaluating rel with the GW table alone (pf frozen) costs
    nothing next to a PINN pass, so search instead of guessing. Returns
    (None, rel_now) when no candidate beats the current deficit.
    """
    best_beta: float | None = None
    best_rel = float(rel_now)
    for b in beta_ladder:
        step = float(b) * delta_big_h
        hn = np.clip(h + step, gw.h_grid[0], cfg.h_max)
        r = load_ratio(pf, gw.pressure_of(hn), psc, y)
        if r < best_rel:
            best_rel = r
            best_beta = float(b)
    return best_beta, best_rel


def pretrain_soft_bc(model, cfg: Config, device: str, target_npz: str,
                     steps: int = 1000, lr: float = 1.0e-3,
                     ckpt: str = "") -> float:
    """Fit the soft-BC network to a hard-lift target field before the PDE phase.

    The soft-BC ansatz phi = phi_scale*tanh(raw) starts at phi=0, so on a small
    source it converges to the trivial near-constant solution.  Fitting the
    already-solved hard-lift psi field first puts the network on the O(1)
    baseline that the lift used to provide.

    If `ckpt` is given, the target is the *smooth network output* of that
    hard-lift checkpoint, not the sampled npz field: the sampled field carries
    grid-scale noise whose autograd second derivatives would explode the PDE
    residual (measured L_pde ~ 3.6e2 vs 2e-2 on the smooth target).
    """
    d = np.load(target_npz)
    psi_t = np.asarray(d["psi"], dtype=float)
    ny, nx = psi_t.shape
    xg = np.linspace(0.0, 1.0, nx, endpoint=False)
    yg = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(xg, yg, indexing="xy")
    xt = torch.tensor(xx.reshape(-1, 1), dtype=torch.float64, device=device).requires_grad_(True)
    yt = torch.tensor(yy.reshape(-1, 1), dtype=torch.float64, device=device).requires_grad_(True)
    tt = tyt = txt = tyyt = txxt = None
    if ckpt:
        tgt = LipPINN(cfg.hidden, cfg.depth, front=False,
                      y_features=getattr(cfg, "y_features", "fourier"),
                      y_modes=getattr(cfg, "y_modes", 4),
                      y_bl_scales=getattr(cfg, "y_bl_scales", ())).double()
        tgt.set_bounds(cfg.phi_oil, cfg.phi_mud)
        tgt.set_full_film(True)
        sd = torch.load(ckpt, map_location="cpu")
        if "q_flux" not in sd:
            sd["q_flux"] = torch.zeros(1, dtype=torch.float64)
        tgt.load_state_dict(sd, strict=False)
        tgt.to(device)
        tgt.eval()
        psi_s, _, _ = tgt(xt, yt, cfg.eps_end)
        dyt = _grad(psi_s, yt)
        dxt = _grad(psi_s, xt)
        dyyt = _grad(dyt, yt)
        dxxt = _grad(dxt, xt)
        tt, tyt, txt, tyyt, txxt = [t.detach() for t in (psi_s, dyt, dxt, dyyt, dxxt)]
        print(f"[pretrain] smooth value+derivative target from {ckpt}", flush=True)
    else:
        tt = torch.tensor(psi_t.reshape(-1, 1), dtype=torch.float64, device=device)
    model.to(device)
    opt = _Adam(model.parameters(), lr=lr)
    loss = None
    if tt is not None and tyt is not None:
        s0 = torch.mean(tt ** 2).clamp_min(1.0e-12)
        s1 = (torch.mean(tyt ** 2) + torch.mean(txt ** 2)).clamp_min(1.0e-12)
        s2 = (torch.mean(tyyt ** 2) + torch.mean(txxt ** 2)).clamp_min(1.0e-12)
        w1 = float(s0 / s1)
        w2 = float(s0 / s2)
        print(f"[pretrain] derivative weights w1={w1:.2e} w2={w2:.2e}", flush=True)
    else:
        w1 = w2 = 0.0
    for step in range(int(steps)):
        opt.zero_grad()
        psi_s, _, _ = model(xt, yt, cfg.eps_end)
        if w1 > 0.0:
            dy = _grad(psi_s, yt)
            dx = _grad(psi_s, xt)
            dyy = _grad(dy, yt)
            dxx = _grad(dx, xt)
            loss = (torch.mean((psi_s - tt) ** 2)
                    + w1 * (torch.mean((dy - tyt) ** 2) + torch.mean((dx - txt) ** 2))
                    + w2 * (torch.mean((dyy - tyyt) ** 2) + torch.mean((dxx - txxt) ** 2)))
        else:
            loss = torch.mean((psi_s - tt) ** 2)
        loss.backward()
        opt.step()
        if step == 0 or (step + 1) % 200 == 0:
            print(f"[pretrain] step {step + 1}/{steps} loss={float(loss):.3e}", flush=True)
    return 0.0 if loss is None else float(loss)


def pretrain_penalty_self(model, cfg: Config, device: str,
                          steps: int = 1000, lr: float = 1.0e-3) -> float:
    """Self-distillation for --bc-penalty (no reference solution needed).

    Removing the hard gate changes the ansatz from `lift + gate*raw` to
    `lift + raw`.  A checkpoint trained under the gate has raw ~= (solution -
    lift)/gate, which is O(1/gate) in the interior and unconstrained at the
    boundary rows, so the un-gated field blows up (measured L_pde 8.5e4 vs
    8.7e-5, psi_max 8.8 vs 1.9).

    Fix: freeze the CURRENT hard-gate output (value + first/second derivatives)
    as the target, then fit the penalty ansatz to it.  Step 0 therefore
    reproduces the existing baseline exactly, and the network transitions
    smoothly from the gate form to the penalty form.  Works in coupled runs
    (local kappa) where no reference npz exists.
    """
    ny = int(cfg.n_y)
    nx = int(getattr(cfg, "n_x", 64) or 64)
    xg = np.linspace(0.0, 1.0, nx, endpoint=False)
    yg = np.linspace(0.0, 1.0, ny)
    xx, yy = np.meshgrid(xg, yg, indexing="xy")
    xt = torch.tensor(xx.reshape(-1, 1), dtype=torch.float64, device=device).requires_grad_(True)
    yt = torch.tensor(yy.reshape(-1, 1), dtype=torch.float64, device=device).requires_grad_(True)
    model.to(device)
    model.bc_penalty = False                       # target from the gate form
    with torch.enable_grad():
        psi_t, _, _ = model(xt, yt, cfg.eps_end)
        dyt = _grad(psi_t, yt)
        dxt = _grad(psi_t, xt)
        dyyt = _grad(dyt, yt)
        dxxt = _grad(dxt, xt)
        tt, tyt, txt, tyyt, txxt = [t.detach() for t in (psi_t, dyt, dxt, dyyt, dxxt)]
    s0 = torch.mean(tt ** 2).clamp_min(1.0e-12)
    s1 = (torch.mean(tyt ** 2) + torch.mean(txt ** 2)).clamp_min(1.0e-12)
    s2 = (torch.mean(tyyt ** 2) + torch.mean(txxt ** 2)).clamp_min(1.0e-12)
    w1 = float(s0 / s1)
    w2 = float(s0 / s2)
    model.bc_penalty = True                        # fit the penalty ansatz
    opt = _Adam(model.parameters(), lr=lr)
    loss = None
    for step in range(int(steps)):
        opt.zero_grad()
        psi_s, _, _ = model(xt, yt, cfg.eps_end)
        dy = _grad(psi_s, yt)
        dx = _grad(psi_s, xt)
        dyy = _grad(dy, yt)
        dxx = _grad(dx, xt)
        loss = (torch.mean((psi_s - tt) ** 2)
                + w1 * (torch.mean((dy - tyt) ** 2) + torch.mean((dx - txt) ** 2))
                + w2 * (torch.mean((dyy - tyyt) ** 2) + torch.mean((dxx - txxt) ** 2)))
        loss.backward()
        opt.step()
        if step == 0 or (step + 1) % 200 == 0:
            print(f"[pretrain-penalty] step {step + 1}/{steps} loss={float(loss):.3e}", flush=True)
    model.bc_penalty = True
    return 0.0 if loss is None else float(loss)


def solve(cfg: Config, device: str = "cpu") -> dict:
    t_wall0 = time.perf_counter()
    case = prepare(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    front = getattr(cfg, "fluid_mode", "pinn") == "pinn-front"
    model = LipPINN(cfg.hidden, cfg.depth, front=front,
                    y_features=getattr(cfg, "y_features", "fourier"),
                    y_modes=getattr(cfg, "y_modes", 4),
                    y_bl_scales=getattr(cfg, "y_bl_scales", ()),
                    y_only=getattr(cfg, "y_only", False)).double()
    model.set_bounds(cfg.phi_oil, cfg.phi_mud)
    model.set_full_film(getattr(cfg, "full_film", False))
    model.soft_bc = bool(getattr(cfg, "soft_bc", False))
    model.phi_scale = float(getattr(cfg, "phi_scale", 6.0))
    model.bc_penalty = bool(getattr(cfg, "bc_penalty", False))
    if front and not getattr(cfg, "init_weights", ""):
        model.set_front_init(getattr(cfg, "front_y1", 0.20), getattr(cfg, "front_y2", 0.88),
                             getattr(cfg, "front_w", 0.05), 0.1)
    if getattr(cfg, "init_weights", ""):
        if getattr(cfg, "y_features", "fourier") != "fourier":
            raise ValueError(
                "--init-weights is incompatible with --y-features raw/hybrid: "
                "the checkpoint stores Fourier Y columns.  Omit --init-weights "
                "(use --init-state for h/angle/mu only) or use --y-features fourier."
            )
        sd = torch.load(cfg.init_weights, map_location="cpu")
        if "q_flux" not in sd:
            sd["q_flux"] = torch.zeros(1, dtype=torch.float64)
        try:
            model.load_state_dict(sd)
        except RuntimeError:
            w_old = sd.get("body.0.weight")
            w_new = model.body[0].weight.detach().clone()
            n_bl = len(getattr(model, "y_bl_scales", ()))
            if (w_old is not None and n_bl > 0
                    and w_old.shape[0] == w_new.shape[0]
                    and w_old.shape[1] == w_new.shape[1] - n_bl):
                # Same base features plus the new boundary-layer columns: keep
                # the learned base columns and zero-init the BL columns, so the
                # initial function equals the old checkpoint exactly.
                w_ext = w_new.clone()
                w_ext[:, :w_old.shape[1]] = w_old
                w_ext[:, w_old.shape[1]:] = 0.0
                sd["body.0.weight"] = w_ext
                model.load_state_dict(sd)
                print(f"[init] added {n_bl} boundary-layer feature columns "
                      f"(zero-init), kept {w_old.shape[1]} base columns", flush=True)
            else:
                # Architecture migration: x is now a raw coordinate (plain MLP),
                # while old checkpoints stored 12 integer-Fourier x columns before
                # the 33 Y-feature columns.  Keep the learned Y columns, zero the
                # new raw-x column (the old sin/cos x features average to zero over
                # a period), and leave every other layer untouched.
                if (w_old is None or w_old.shape[0] != w_new.shape[0]
                        or w_old.shape[1] < w_new.shape[1] - 1):
                    raise
                n_y = w_new.shape[1] - 1
                w_new[:, 1:] = w_old[:, -n_y:]
                w_new[:, 0] = 0.0
                sd["body.0.weight"] = w_new
                model.load_state_dict(sd)
                print(f"[init] migrated x-Fourier -> raw-x: kept {n_y} Y columns, x column zero",
                      flush=True)
        print(f"[init] weights from {cfg.init_weights}", flush=True)
    if front and getattr(cfg, "front_flooded", False):
        # He-baseline diagnostic: start from a (nearly) full film instead of the
        # cavitated front heads carried by the saved weights.  C is ~0 everywhere
        # except a sliver at the mud-side edge; the PDE then decides whether a
        # cavity is actually selected.
        model.set_front_init(0.999, 0.9995, 0.02, p0=0.1)
        print("[init] front flooded: y1=0.999 y2=0.9995 (C~0)", flush=True)
    h = case["h0"].copy()
    h_solved = h.copy()
    kappa = np.zeros_like(h)
    angle = np.full_like(h, cfg.theta0)
    mu = cfg.mu_ref
    ut = np.zeros_like(h)
    if getattr(cfg, "init_state", ""):
        ds = np.load(cfg.init_state)
        h = np.clip(np.asarray(ds["h"], dtype=float).reshape(-1), case["gw"].h_grid[0], cfg.h_max)
        if h.size != len(case["y"]):
            raise ValueError(f"init_state h has {h.size} nodes, expected {len(case['y'])}")
        h_solved = h.copy()
        angle = np.asarray(ds["angle"], dtype=float).reshape(-1)
        if "kappa" in ds:
            kappa = np.asarray(ds["kappa"], dtype=float).reshape(-1)
        if "ut" in ds:
            ut = np.asarray(ds["ut"], dtype=float).reshape(-1)
        if "mu" in ds:
            mu = float(ds["mu"])
        # The 10-outer baseline stored the terminal *target* mu (mu_ref·exp(-β·rise)),
        # not the mu the field was solved at. Allow an explicit override so a thermal
        # continuation starts from the viscosity that actually produced h/angle/psi.
        if getattr(cfg, "init_mu", None) is not None:
            mu = float(cfg.init_mu)
        print(f"[init] state from {cfg.init_state}: h[{h.min():.3f},{h.max():.3f}] "
              f"angle[{np.degrees(angle.min()):.1f},{np.degrees(angle.max()):.1f}]deg mu={mu}", flush=True)
    kappa_uniform = getattr(cfg, "kappa_uniform", None)
    if kappa_uniform is not None:
        # He-level fixed tilt: kappa = du_t/dy constant (~0.006-0.03 in He Fig 9b/13a),
        # angle = theta0 - arctan(kappa), tangential feedback OFF.
        kappa = np.full_like(h, float(kappa_uniform))
        ut = np.zeros_like(h)
        ut[1:] = np.cumsum(0.5 * (kappa[1:] + kappa[:-1]) * np.diff(case["y"]))
        angle = cfg.theta0 - np.arctan(kappa)
        print(f"[init] fixed kappa={kappa_uniform:g} -> angle {np.degrees(angle[0]):.3f} deg; "
              f"tangential feedback OFF", flush=True)
    elif getattr(cfg, "freeze_angle", False):
        # He-baseline diagnostic: keep the asperity texture axial (a0=90 deg, kappa=0)
        # and remove the traction -> u_t -> kappa -> theta feedback.  u_t is still
        # reported (it is the quantity in He Fig. 9b/13a), but it does not rotate
        # the flow factors.  This isolates how much of the cavity is sustained by
        # the dynamic orientation.
        kappa = np.zeros_like(h)
        ut = np.zeros_like(h)
        angle = np.full_like(h, cfg.theta0)
        print("[init] freeze-angle: kappa=0, angle=90deg, tangential feedback OFF", flush=True)
    history = []
    h_hist = []
    pf = pasp = None
    tau_f = tau_a = None
    q_y = None
    torque = q_ring = temperature = mu_target = None
    beta = cfg.omega_h
    beta_max = cfg.beta_max
    prev_film_inc = None
    shrink_streak = 0
    film_gate_steps = 0  # load-reducing film steps taken while the residual gate is closed
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    # Provenance: the qy loss no longer exists in pinn.py.  Old scripts still
    # pass --qy-weight (accepted but ignored); record that explicitly so a run
    # can never be mistaken for one that optimised q_spread.
    (cfg.out_dir / "run_config.json").write_text(json.dumps({
        "qy_weight": "IGNORED",
        "qy_note": ("qy loss physically removed from pinn.py on 2026-12-08; "
                    "q_spread is diagnostic only and never enters the objective "
                    "or the angle gate"),
        "mu_beta": float(cfg.beta),
        "init_mu": getattr(cfg, "init_mu", None),
        "res_tol": float(cfg.res_tol),
        "post_tilt_res_gate": float(cfg.post_tilt_res_gate),
        "kappa_uniform": getattr(cfg, "kappa_uniform", None),
    }, indent=2, default=str), encoding="utf-8")

    p_at_zero = float(case["gw"].pressure_of(0.0))
    print(
        f"H0 in [{h.min():.3f}, {h.max():.3f}] "
        f"({case['below_fit']} of {cfg.n_y} nodes have H<{cfg.flow_fit_h:g}, "
        f"outside the flow-factor fit; {case['on_floor']} sit under the fluid floor "
        f"H={cfg.h_min:g}). "
        f"p_asp(H=0) = {p_at_zero/1e6:.3f} MPa, "
        f"p_asp(H={case['gw'].h_grid[0]:.1f}) = {case['gw'].pressure_max/1e6:.3f} MPa, "
        f"psc peak {case['psc'].max()/1e6:.3f} MPa, "
        f"nodes pinned at the contact-table floor: {case['saturated']}. "
        f"GW keeps nominal H (table down to {case['gw'].h_grid[0]:g}, interference OK); "
        f"Reynolds/Patir–Cheng use clip(H, {cfg.h_min:g}, {cfg.h_max:g}) so φ_x/φ_fp "
        f"stay positive (zeros ≈ 0.39 / 0.66). Nodes under the fluid floor are "
        f"contact-dominated — average-flow φ is a flat model assumption there, not "
        f"extrapolated physical Patir–Cheng."
    )
    if cfg.heat_length is None:
        print("L_h is not set: the thermal update is skipped and viscosity stays at mu_ref.")
    else:
        print(f"L_h = {cfg.heat_length * 1e3:.1f} mm; viscosity follows the bulk temperature.")
    # Report the device actually in use and refuse a silent CPU fallback. The
    # model runs in float64, so a GPU request that quietly landed on the CPU is
    # invisible in the log but changes the runtime by an order of magnitude.
    if device != "cpu":
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"device='{device}' was requested but torch.cuda.is_available() is False. "
                "Refusing to silently fall back to the CPU (float64 training is ~20x slower). "
                "Fix the CUDA setup or pass --device cpu explicitly."
            )
        print(f"device: {device} ({torch.cuda.get_device_name(0) if device.startswith('cuda') else device})", flush=True)
    else:
        print(f"device: cpu ({torch.get_num_threads()} torch threads)", flush=True)
    print(
        f"film step β starts at {cfg.omega_h:g}, search ceiling {beta_max:g} "
        f"(linear-stability limit 2/|λ|max ≈ {2.0 / 327.0:.4f}), "
        f"applied ||ΔH||_∞ ≤ {cfg.h_step_max:g}; "
        f"the load and ||ΔH||_∞ checks use the undamped step."
    )

    # After a texture tilt the shear source is O(0.5) for a ~2° step. Harden ε by a
    # gentle ladder: open → mid, hold until under soft_floor, then ×0.75 each descend.
    # Hold/descend success must be a real pass (not an early blow-up restore).
    settled = False
    reopen = False
    soft_tilt = False
    soft_descend = False
    eps_mid = 2.0e-2
    eps_soft = eps_mid
    eps_freeze = None  # if the ladder cannot reach eps_end, keep training at this ε
    soft_floor = cfg.post_tilt_res_gate  # single source of truth with the outer gate
    eps_descend_factor = 0.75
    descend_fails = 0
    hold_blows = 0
    film_unlock = False
    stall_best = float("inf")
    stall_count = 0
    # Stall exit for the *post-load* tail. Once the integrated load is balanced the
    # only thing left is the slow geometric sweep of film_inc (ratio ≈0.90/outer),
    # and a plateau there means the sweep has stalled on the elastic-kernel edge
    # effect rather than converging. Without this, raising outer_max to 150 would
    # just turn a 25 h crawl into a ~70 h one.
    tail_prev_inc = None
    tail_stall_count = 0
    last_res = float("inf")
    prev_psi = None
    # Applied film step from the previous outer (inf before the first step).
    # The film branch is driven by the actual applied step, not by the unrelaxed
    # film_inc: the latter is dominated by the compliance kernel and stays far
    # above film_tol, so it can never be the branch gate.
    applied = float("inf")
    # Thermal-viscosity cycle state (step 5 of the module docstring).
    thermal_iters = 0
    thermal_converged = False
    trace = []
    global_base = 0
    # Shear-source continuation state across outers. shear_ramp = 1.0 means the
    # post-tilt source 6ξ k ∂φ_scy/∂Y is fully committed; the opening pass after an
    # angle update ramps it in from 0. angle_prev_full is the angle field the
    # network was last trained on, i.e. the ramp's start point.
    shear_ramp = 1.0
    angle_prev_full = angle.copy()
    # The first angle update installs the JFO cavity base; only later updates are
    # gated on q_spread (the pre-tilt full-film field has a large spread by
    # construction, so gating the first one would deadlock the branch switch).
    jfo_base_on = False
    if getattr(cfg, "q_flux_init", None) is not None and hasattr(model, "q_flux"):
        with torch.no_grad():
            model.q_flux.fill_(float(cfg.q_flux_init))
        if getattr(cfg, "q_flux_freeze", False):
            model.q_flux.requires_grad_(False)
        print(f"[init] q_flux = {float(model.q_flux):.4f} "
              f"(freeze={bool(getattr(cfg, 'q_flux_freeze', False))})", flush=True)
    if getattr(cfg, "jfo_base", False) and not front:
        jfo_base_on = refresh_jfo_base(model, cfg, h, angle, mu, "init")
    if getattr(cfg, "init_psi", ""):
        # Warm start the pressure at a prescribed profile (e.g. the reduced ODE
        # solution for a prescribed kappa(Y)).  set_base + zeroed head makes the
        # first evaluation equal to the profile exactly.  A 2-D array goes
        # through the smooth Fourier base; a 1-D array is interpolated in Y.
        _p = np.load(cfg.init_psi)
        if _p.ndim == 1:
            _yg = np.linspace(0.0, 1.0, len(case["y"]))
            if _p.size != _yg.size:
                _p = np.interp(_yg, np.linspace(0.0, 1.0, _p.size), _p)
        model.set_base(_p)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.zero_()
        print(f"[init] psi base from {cfg.init_psi}: "
              f"[{float(np.min(_p)):.3f},{float(np.max(_p)):.3f}], head reset", flush=True)
    if getattr(cfg, "pretrain_softbc", "") and getattr(model, "soft_bc", False):
        mse = pretrain_soft_bc(
            model, cfg, device, cfg.pretrain_softbc,
            steps=int(getattr(cfg, "pretrain_steps", 1000)),
            lr=float(getattr(cfg, "pretrain_lr", 1.0e-3)),
            ckpt=getattr(cfg, "pretrain_ckpt", ""))
        print(f"[pretrain] soft-BC fit done: mse={mse:.3e}", flush=True)
    if getattr(model, "bc_penalty", False) and int(getattr(cfg, "pretrain_penalty_steps", 0)) > 0:
        mse = pretrain_penalty_self(
            model, cfg, device,
            steps=int(cfg.pretrain_penalty_steps),
            lr=float(getattr(cfg, "pretrain_penalty_lr", 1.0e-3)))
        print(f"[pretrain-penalty] self-distill done: loss={mse:.3e}", flush=True)
    for outer in range(cfg.outer_max):
        h_hist.append(h.copy())
        if getattr(cfg, "textured", False) and getattr(cfg, "texture_ramp", False):
            _ramp = max(int(getattr(cfg, "texture_ramp_outers", 10)), 1)
            _hold = max(int(getattr(cfg, "texture_ramp_hold", 2)), 0)
            texture_depth_now = cfg.texture_depth_um * min(1.0, max(outer - _hold, 0) / _ramp)
        else:
            texture_depth_now = cfg.texture_depth_um
        h_solved = h.copy()
        # Whether the texture has tilted yet. Before the tilt the residual can
        # reach the tight res_tol, so keep demanding it; after the tilt it plateaus
        # around 1e-2 and post_tilt_res_gate is the residual we act on.
        tilted_now = float(np.max(np.abs(kappa))) > 0.0
        trained = None
        best_outer_res = float("inf")
        best_outer_snap = None
        best_outer_trained = None
        for attempt in range(cfg.inner_passes):
            steps = cfg.inner_steps if outer == 0 else cfg.warm_steps
            opening = reopen and attempt == 0
            eps_from = None
            eps_to = None
            lr_from = None
            lr_to = None
            did_descend = False
            did_hold = False
            eps_descend_to = None
            res_before_descend = None
            # Shear-source continuation state. angle_prev_full is the angle the
            # network was last trained on; ramp_from is the fraction of the
            # angle_prev_full -> angle source change already committed. On the
            # opening pass after an angle update these are (old angle, 0), so the
            # new 6ξ k ∂φ_scy/∂Y grows in from nothing instead of appearing as a
            # step (see pinn.residual()). A blown-up opening pass resumes from the
            # fraction it reached rather than re-stepping the source from 0.
            angle_prev = angle_prev_full
            ramp_from = shear_ramp
            ramp_to = 1.0
            if opening:
                # Stage 1: open cavitation switch, stop at eps_mid (not eps_end).
                steps = max(steps, cfg.open_steps)
                settled = False
                soft_tilt = True
                soft_descend = False
                eps_soft = eps_mid
                eps_freeze = None
                descend_fails = 0
                hold_blows = 0
                film_unlock = False
                stall_best = float("inf")
                stall_count = 0
                eps_from = cfg.eps_open
                eps_to = eps_mid
                print(
                    f"[{outer:02d}] texture just changed; shear source appears so "
                    f"L_pde jumps (expected). Anneal eps {cfg.eps_open:g} -> {eps_mid:g} "
                    f"for {steps} steps (ω_t={cfg.omega_t:g})",
                    flush=True,
                )
                reopen = False
            elif soft_tilt:
                # Stage 2: hold ε and the learning rate. Restarting Adam at lr_start
                # after L-BFGS blew every hold at step 2 and left H frozen.
                steps = max(steps, cfg.open_steps)
                eps_from = eps_soft
                eps_to = eps_soft
                did_hold = True
                lr_from = cfg.lr_settle if hold_blows else cfg.lr_end
                lr_to = lr_from
                print(
                    f"[{outer:02d}] soft-tilt hold eps={eps_soft:g} lr={lr_from:g} "
                    f"for {steps} steps (target res < {soft_floor:g})",
                    flush=True,
                )
            elif soft_descend:
                # Stage 3: one ladder step eps_soft → max(eps_end, factor·eps_soft).
                steps = max(steps, cfg.open_steps)
                eps_descend_to = max(cfg.eps_end, eps_descend_factor * eps_soft)
                # Avoid a no-op when factor·eps_soft rounds to the same value.
                if eps_descend_to >= eps_soft * 0.999 and eps_soft > cfg.eps_end * 1.01:
                    eps_descend_to = max(cfg.eps_end, eps_soft * 0.9)
                eps_from = eps_soft
                eps_to = eps_descend_to
                # Steepening ε (denser sigmoid) is stiff: drive it at a low, stable
                # learning rate instead of the full 1e-3 Adam start, which used to
                # blow up at step 2. The preceding hold ends at lr_end=1e-4, so the
                # descend holds the same 1e-4 and only steepens ε.
                lr_from = cfg.lr_descend_start
                lr_to = cfg.lr_end
                did_descend = True
                soft_descend = False
                res_before_descend = (
                    best_outer_res if best_outer_res < float("inf") else last_res
                )
                print(
                    f"[{outer:02d}] soft-tilt descend: anneal eps {eps_soft:g} -> {eps_descend_to:g} "
                    f"for {steps} steps (lr {lr_from:g}->{lr_to:g})",
                    flush=True,
                )
            elif eps_freeze is not None:
                # Ladder or hold could not harden ε. Keep training at this ε and a low lr.
                eps_from = None
                eps_to = eps_freeze
                lr_to = cfg.lr_settle
            # soft_tilt hold uses anneal=True with eps_from=eps_to and a fixed lr.
            anneal = (outer == 0 and attempt == 0) or opening or soft_tilt or did_descend
            # Relax the pass-level early stop to the residual the outer loop itself
            # acts on, but ONLY for plain post-tilt passes. The ε-ladder passes
            # (opening / hold / descend) must keep training for real: their success
            # test below requires steps_done >= min_steps, and stopping them at step
            # 1 would mark the ladder stalled on every pass.
            #
            # did_descend is part of ladder_pass, and that is not cosmetic: a
            # descend pass sets soft_descend=False at the top of the branch, so
            # `opening or soft_tilt or soft_descend` was False for exactly the pass
            # that needed to move. stop_res then became post_tilt_res_gate=2e-2,
            # which a descend pass starting from a residual already under 2e-2 met
            # on its first evaluation — it trained 1 step and reported
            # "descend failed". Measured on the last 50-outer run:
            # steps_ran == 1 for 42 of 50 outers, 5 of 5 descends logged
            # "steps=1/4000", and the held residual never moved off the value an
            # earlier full pass had left it at. That bug, not the F-Φ form, is why
            # the network "looked stuck".
            ladder_pass = opening or soft_tilt or soft_descend or did_descend
            stop_res = None
            if tilted_now and not ladder_pass:
                stop_res = cfg.front_pass_res if front else cfg.post_tilt_res_gate
            h_flow = h
            if getattr(cfg, "textured", False):
                _gro = groove_profile(np.arange(cfg.n_x) / cfg.n_x,
                                      cfg.texture_duty, cfg.texture_edge)
                h_flow = h[:, None] + (texture_depth_now * 1.0e-6 / cfg.sigma) * _gro[None, :]
            trained = train_inner(
                model, cfg, h_flow, angle, mu, steps, device,
                label=f"outer {outer + 1}/{cfg.outer_max} pass {attempt + 1}/{cfg.inner_passes}",
                anneal=anneal,
                lr_fixed=None if anneal or not settled else cfg.lr_settle,
                eps_from=eps_from,
                eps_to=eps_to,
                lr_from=lr_from,
                lr_to=lr_to,
                stop_res=stop_res,
                angle_prev=angle_prev,
                ramp_from=ramp_from,
                ramp_to=ramp_to,
            )
            # Advance the continuation state. While the source is still being
            # committed, angle_prev_full stays at the angle the network was trained
            # on before the change so the ramp keeps interpolating the same pair;
            # once it is fully in, it adopts the current angle (the ramp is then a
            # no-op and every later pass is bit-for-bit the old residual).
            shear_ramp = float(trained["report"].get("shear_ramp", ramp_to))
            if shear_ramp >= 1.0:
                angle_prev_full = angle.copy()
            if outer % 5 == 0 and attempt == 0:
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                           cfg.out_dir / f"pinn_outer{outer:03d}.pt")
            steps_done = int(trained["report"].get("steps_ran", 0)) or (
                int(trained["trace"][-1]["step"]) if trained["trace"] else 0
            )
            for row in trained["trace"]:
                item = dict(row)
                item["outer"] = outer
                item["pass"] = attempt + 1
                item["global_step"] = global_base + row["step"]
                trace.append(item)
            # Count only steps that actually ran (early res_tol stop must not pad the plot).
            global_base += max(steps_done, 1)
            res_now = trained["report"]["res_scaled"]
            last_res = res_now
            blew = bool(trained["report"].get("blew_up", False))
            min_steps = max(20, steps // 20)
            if did_hold:
                if (
                    not blew
                    and steps_done >= min_steps
                    and res_now < soft_floor
                ):
                    soft_tilt = False
                    soft_descend = True
                    hold_blows = 0
                    print(
                        f"[{outer:02d}] soft-tilt hold ok at eps={eps_soft:g} res={res_now:.3e}; "
                        f"next pass descends toward {cfg.eps_end:g}",
                        flush=True,
                    )
                elif blew:
                    hold_blows += 1
                    print(
                        f"[{outer:02d}] soft-tilt hold blew (steps={steps_done}/{steps}, "
                        f"blows={hold_blows}); keep eps={eps_soft:g}",
                        flush=True,
                    )
                    if hold_blows >= 2:
                        # Training cannot move this texture. Freeze ε and let the
                        # outer film step run; otherwise H stays at the pre-tilt shape.
                        eps_freeze = eps_soft
                        soft_tilt = False
                        soft_descend = False
                        film_unlock = True
                        print(
                            f"[{outer:02d}] hold stuck; freeze eps={eps_freeze:g} "
                            f"and allow one damped film step",
                            flush=True,
                        )
                        break
            elif did_descend:
                # Success needs a real run: not an early blow-up restore that still
                # sits under soft_floor by accident.
                improved = res_before_descend < float("inf") and res_now < 0.98 * res_before_descend
                # Early blow-up restores the pre-descend residual; that must count as fail
                # even when the restored value is still under soft_floor.
                ok = (
                    not blew
                    and steps_done >= min_steps
                    and res_now < soft_floor
                    and (improved or res_before_descend >= float("inf"))
                )
                if ok:
                    eps_soft = float(eps_descend_to)
                    descend_fails = 0
                    if eps_soft > cfg.eps_end * 1.01:
                        soft_descend = True
                        print(
                            f"[{outer:02d}] soft-tilt descend ok at res={res_now:.3e}; "
                            f"eps_soft={eps_soft:g}, continue ladder",
                            flush=True,
                        )
                    else:
                        print(
                            f"[{outer:02d}] soft-tilt ladder done at res={res_now:.3e}; "
                            f"later passes hold eps_end",
                            flush=True,
                        )
                else:
                    soft_tilt = True
                    soft_descend = False
                    descend_fails += 1
                    print(
                        f"[{outer:02d}] soft-tilt descend failed "
                        f"(blew={blew} steps={steps_done}/{steps} res={res_now:.3e}); "
                        f"resume hold at eps={eps_soft:g} (fails={descend_fails})",
                        flush=True,
                    )
                    if descend_fails >= 3:
                        eps_freeze = eps_soft
                        soft_tilt = False
                        soft_descend = False
                        print(
                            f"[{outer:02d}] soft-tilt ladder stalled; freeze eps={eps_freeze:g} "
                            f"(film/angle gate {cfg.post_tilt_res_gate:g} until ε recovers)",
                            flush=True,
                        )
            if res_now < best_outer_res:
                best_outer_res = res_now
                best_outer_snap = {
                    key: value.detach().clone() for key, value in model.state_dict().items()
                }
                best_outer_trained = trained
            elif best_outer_snap is not None and res_now > 1.25 * best_outer_res:
                # Keep the best weights of this outer. The old 5× / max(1,...) gate
                # let a 0.20 → 0.41 regression through and froze the solve there.
                model.load_state_dict(best_outer_snap)
                trained = best_outer_trained
                shear_ramp = float(best_outer_trained["report"].get("shear_ramp", ramp_to))
                print(
                    f"[{outer:02d}] pass {attempt + 1} residual {res_now:.3e} "
                    f"> 1.25× best {best_outer_res:.3e}; restore best and stop further passes",
                    flush=True,
                )
                break
            if not anneal and res_now < cfg.settle_res:
                settled = True
            if res_now <= cfg.res_tol:
                break
            print(
                f"[{outer:02d}] inner res={res_now:.3e} > {cfg.res_tol:.3e} "
                f"psi_max={trained['report']['psi_max']:.3e} "
                f"psi_std_x={trained['report']['psi_std_x']:.3e} "
                f"theta_min={trained['report']['theta_min']:.4f} "
                f"cav={trained['report']['cav_frac'] * 100:.1f}%; "
                f"keep training on the same film and angle",
                flush=True,
            )
        if (
            best_outer_snap is not None
            and trained is not None
            and trained["report"]["res_scaled"] > best_outer_res * 1.01
        ):
            model.load_state_dict(best_outer_snap)
            trained = best_outer_trained
            print(
                f"[{outer:02d}] end-of-outer restore best res={best_outer_res:.3e}",
                flush=True,
            )
        psi = trained["psi"]
        # First outer has no predecessor; treat ΔΨ as 0 so a lucky early stop is allowed.
        press_inc = 0.0 if prev_psi is None else float(np.max(np.abs(psi - prev_psi)))
        prev_psi = psi.copy()
        pf = axial_pressure(psi, cfg)
        pasp = case["gw"].pressure_of(h)
        rel = load_ratio(pf, pasp, case["psc"], case["y"])
        delta_h = case["cn"] @ (pf + pasp - case["psc"])
        delta_big_h = delta_h / cfg.sigma
        film_inc = float(np.max(np.abs(delta_big_h)))
        below_fit = int(np.sum(h < cfg.flow_fit_h))
        on_floor = int(np.sum(h < cfg.h_min))
        # Circumferential-mean ∂p/∂x for the φ_fp traction term (§7.3).
        dpsi_dx, dpsi_dy, _ = axial_derivative_means(psi, cfg)
        dp_dx = dpsi_dx * cfg.delta_p / cfg.length_x
        record = {
            "outer": outer,
            "load": rel,
            "film_inc": film_inc,
            "residual_H_mm": film_inc * cfg.sigma * 1.0e3,
            "h_def_mm": float(np.max(np.abs(h - case["h0"]))) * cfg.sigma * 1.0e3,
            "h_def_inc_mm": (float(applied) * cfg.sigma * 1.0e3
                             if np.isfinite(applied) else float("inf")),
            "press_inc": press_inc,
            "mu": mu,
            "kappa": float(np.max(np.abs(kappa))),
            "below_fit": below_fit,
            "on_floor": on_floor,
            "h_nom_min": float(np.min(h)),
            "h_nom_max": float(np.max(h)),
            **trained["report"],
        }
        # Trace: peak pressure in MPa (psi is p/Δp) so p_max/Q can be tracked
        # independent of Q itself.
        record["p_max_MPa"] = float(record.get("psi_max", float("nan"))) * cfg.delta_p / 1.0e6
        # Periodicity monitor (not a loss term): actual seam jumps, reported the
        # same way as max|psi_bc - target| instead of only w_per.
        record["per_psi_max"] = float(getattr(model, "_per_psi_max", float("nan")))
        record["per_dpsi_max"] = float(getattr(model, "_per_dpsi_max", float("nan")))
        # Steady periodic continuity: the X-mean axial flux must be independent
        # of Y.  res<=2e-2 alone does not enforce this (6xi ~ 1e3 admits an O(1)
        # first-integral error), so log it and gate angle updates on it.
        if getattr(cfg, "full_film", False):
            _flow_m, _spread_m = model_flux(cfg, model, h_solved, angle, mu)
            record["q_spread"] = _spread_m
        elif getattr(cfg, "textured", False):
            record["q_spread"] = textured_qy_spread(cfg, h_flow, angle, psi, mu)
        else:
            flow_now = pumping_rate(cfg, h_solved, angle, mu, dpsi_dx, dpsi_dy)
            qy_now = np.asarray(flow_now["q_y"], dtype=float)
            record["q_spread"] = float(
                (qy_now.max() - qy_now.min()) / max(abs(qy_now.mean()), 1.0e-30)
            )
        print(
            f"[{outer:02d}] q_spread={record['q_spread']:.3e} "
            f"(tol {cfg.qy_spread_tol:g})",
            flush=True,
        )
        recorded = False
        res_now = trained["report"]["res_scaled"]
        cav_now = trained["report"]["cav_scaled"]
        if getattr(cfg, "hold_film", False):
            # Fluid-only convergence test: keep h/mu/angle fixed while the 2-D
            # texture depth ramps.  This must run BEFORE the gate-decoupled
            # film branch below, otherwise that branch moves h whenever the
            # residual is above the gate and the base is lost.
            record["action"] = "held"
            history.append(record)
            print(
                f"[{outer:02d}] film held (fluid-only): load={rel:.3e} "
                f"res={record['res_scaled']:.3e} q_spread={record['q_spread']:.3e} "
                f"depth={texture_depth_now:g}um; h/mu frozen",
                flush=True,
            )
            continue
        # Gate film/angle on the Reynolds residual. Before any texture tilt (κ≡0)
        # the axial flow has no shear-pumping source and the residual can reach
        # res_tol, so we require the tight gate. After the texture has tilted the
        # source 6ξ k ∂φ_scy/∂Y is physically present and the inner residual cannot
        # return to res_tol; then the outer coupling must be allowed to correct the
        # post-tilt load imbalance (load≈0.05, ‖ΔH‖≈30) once res ≤ post_tilt_res_gate.
        tilted = float(np.max(np.abs(kappa))) > 0.0
        if front:
            # The front ansatz has a residual floor (~1e-2) even with an axial
            # texture (kappa=0): the tanh/P parameterisation cannot reach res_tol.
            # Use the outer gate for every front-ansatz run; `tilted` only matters
            # for the original F-Phi model.  (Without this, --freeze-angle runs
            # sit at res~1.5e-2, never reach the film/thermal block, and stop on
            # the residual-stall exit.)
            film_res_gate = cfg.front_stop_res
            angle_res_gate = cfg.front_stop_res
        else:
            # Two different gates.  H is allowed to move once the PDE is at the
            # ordinary residual tolerance; only the *angle* needs the tight
            # post-tilt gate.  Using post_tilt_res_gate for both (the old
            # behaviour) froze the film branch forever whenever that gate was
            # set below the attainable residual floor (e.g. 1e-3), so the
            # mechanical/thermal block was never reached and mu never updated.
            film_res_gate = cfg.res_tol
            angle_res_gate = cfg.res_tol if not tilted else cfg.post_tilt_res_gate
        res_gate = film_res_gate
        angle_gate_ok = res_now <= angle_res_gate
        # Decouple the film/angle gate from the inner residual. The residual is a
        # function of H through the flow factors (A = φ_yy k² H³) and the shear
        # source 6ξ k ∂φ_scy/∂Y, so freezing H while waiting for res to fall below
        # the gate is a closed loop that can never open: the run spent outer 7-14
        # grinding the PINN on a frozen film (res 0.135 → 0.031, then stalled).
        # Only the *angle* stays gated (a κ change injects a whole new source term,
        # so it must wait for res to settle). H is allowed to take a *load-reducing*
        # small step, and β is searched against the GW table instead of assumed.
        if res_now > res_gate and not film_unlock:
            best_beta = None
            best_rel = float(rel)
            budget = cfg.inner_passes + outer  # more passes ⇒ more calibration effort
            if film_gate_steps < budget:
                beta_hat, rel_hat = load_reducing_beta(
                    cfg, case["gw"], case["y"], h, pf, pasp, case["psc"],
                    delta_big_h, film_beta_ladder(beta, cfg.beta_min, beta_max),
                    rel,
                )
                if beta_hat is not None:
                    best_beta = beta_hat
                    best_rel = rel_hat
            if best_beta is None:
                record["action"] = "inner"
                history.append(record)
                print(
                    f"[{outer:02d}] inner res={res_now:.3e} > {res_gate:.3e} "
                    f"(cav={cav_now:.3e}, load={rel:.3e}); film and angle were not updated"
                    + (f" [post-tilt gate, eps_freeze={eps_freeze:g}]" if eps_freeze is not None else ""),
                    flush=True,
                )
                # Count a stall even while soft_tilt is stuck, otherwise a hold that
                # never blows still burns outer_max without moving H.
                if res_now < 0.95 * stall_best:
                    stall_best = res_now
                    stall_count = 0
                else:
                    stall_count += 1
                if stall_count >= 3 and not soft_descend:
                    print(
                        f"[{outer:02d}] residual stalled near {res_now:.3e} "
                        f"(no 5% improvement for {stall_count} outers); stop outer loop",
                        flush=True,
                    )
                    break
                continue
            # A load-reducing film step exists: take it without waiting for the
            # residual, so H and Ψ can relax together instead of H being frozen.
            film_gate_steps += 1
            beta = best_beta
            shrink_streak = 0
            if cfg.film_substeps > 0:
                h, applied, residual_sub, capped, h_change_sub, sub_trace = film_subrelax(
                    cfg, case, pf, h, cfg.film_sub_beta, cfg.film_substeps)
                record["sub_residual"] = residual_sub
                record["sub_h_change_mm"] = h_change_sub * cfg.sigma * 1.0e3
                record["sub_trace"] = sub_trace
                film_inc = residual_sub
            else:
                step = beta * delta_big_h
                peak = float(np.max(np.abs(step)))
                capped = peak > cfg.h_step_max > 0.0
                if capped:
                    step = step * (cfg.h_step_max / peak)
                h = np.clip(h + step, case["gw"].h_grid[0], cfg.h_max)
                applied = float(np.max(np.abs(step)))
            record["action"] = "film_gate"
            record["residual_H_mm"] = film_inc * cfg.sigma * 1.0e3
            record["h_def_mm"] = float(np.max(np.abs(h - case["h0"]))) * cfg.sigma * 1.0e3
            record["h_def_inc_mm"] = applied * cfg.sigma * 1.0e3
            record["beta"] = beta
            record["applied"] = applied
            record["trust"] = capped
            record["h_min"] = float(h.min())
            record["h_max"] = float(h.max())
            record["res_before"] = res_now
            pasp_new = case["gw"].pressure_of(h)
            record["load_after"] = load_ratio(pf, pasp_new, case["psc"], case["y"])
            history.append(record)
            print(
                f"[{outer:02d}] film (gate decoupled) load {rel:.3e} -> {best_rel:.3e} "
                f"|ΔH|={film_inc:.3e} applied={applied:.3e} β={beta:.3e} "
                f"res={res_now:.3e} H[{h.min():.2f}, {h.max():.2f}]"
                + (" trust" if capped else ""),
                flush=True,
            )
            continue
        if film_unlock and res_now > res_gate:
            print(
                f"[{outer:02d}] res={res_now:.3e} > {res_gate:.3e} but hold is stuck; "
                f"take one damped film step so H is not frozen",
                flush=True,
            )
            film_unlock = False
        if eps_freeze is not None and res_now > cfg.res_tol:
            print(
                f"[{outer:02d}] note res={res_now:.3e} > res_tol={cfg.res_tol:.3e} "
                f"but ≤ post-tilt gate {res_gate:.3e}; film/angle allowed at eps_freeze={eps_freeze:g}",
                flush=True,
            )
        if cav_now > cfg.cav_tol:
            print(
                f"[{outer:02d}] note cav={cav_now:.3e} > {cfg.cav_tol:.3e}; "
                f"res ok so film/angle still allowed",
                flush=True,
            )

        # Three distinct quantities (do not conflate them):
        #   residual_H = film_inc            unrelaxed C(pf+pasp-psc)/sigma
        #   h_def      = max|h-h0|*sigma     accumulated normal deformation
        #   h_def_inc  = applied*sigma       actual film change in the last outer
        # He's 0.01 mm h_def threshold applies to residual_H (the unrelaxed
        # compliance response).  h_def/h_def_inc are recorded diagnostics only;
        # an optional stricter residual gate may be set separately.
        h_def_m = float(np.max(np.abs(h - case["h0"]))) * cfg.sigma
        h_def_inc_m = float(applied) * cfg.sigma if np.isfinite(applied) else float("inf")
        residual_m = film_inc * cfg.sigma
        # He's h_def is exactly this unrelaxed compliance response.
        hdef_ok = residual_m <= cfg.hdef_tol_m
        strict_ok = (cfg.strict_residual_tol_m is None
                     or residual_m <= cfg.strict_residual_tol_m)
        film_ok = rel <= cfg.load_tol and hdef_ok and strict_ok
        film_branch_ran = not film_ok
        if film_branch_ran:
            if rel <= cfg.load_tol:
                # Load is already balanced, so only the film sweep remains. Watch it
                # for a plateau: healthy decay is ~10%/outer, so five consecutive
                # outers within ±2% means the sweep has stalled. Use the relative
                # change, not a running minimum, so the post-tilt jump (0.03 -> 14)
                # resets the counter instead of looking like a stall.
                # A plateau only *stops* the run when film_inc is already near its
                # target; far above it the flatness is a β artefact, so re-open β
                # and restart the counter instead of aborting (see
                # cfg.tail_stall_horizon). Without this guard the run died at outer 6
                # with film_inc = 1.30 (26× film_tol), before the texture tilted.
                near_target = film_inc <= cfg.tail_stall_horizon * cfg.film_tol
                if tail_prev_inc is not None and abs(film_inc - tail_prev_inc) <= 0.02 * tail_prev_inc:
                    tail_stall_count += 1
                else:
                    tail_stall_count = 0
                tail_prev_inc = film_inc
                if tail_stall_count >= 5:
                    if near_target:
                        print(
                            f"[{outer:02d}] load tail stalled: load={rel:.3e} ≤ {cfg.load_tol:g} "
                            f"but film_inc={film_inc:.3e} is flat (≤2%/outer over "
                            f"{tail_stall_count} outers) and within "
                            f"{cfg.tail_stall_horizon:g}×film_tol. The thermal-viscosity "
                            f"layer is not closed yet, so keep the outer loop instead "
                            f"of stopping",
                            flush=True,
                        )
                        tail_stall_count = 0
                    elif beta < beta_max:
                        beta = beta_max
                        shrink_streak = 0
                        prev_film_inc = None
                        tail_stall_count = 0
                        print(
                            f"[{outer:02d}] film_inc={film_inc:.3e} is flat while load is "
                            f"balanced, but it is {film_inc / cfg.film_tol:.1f}× film_tol "
                            f"(> {cfg.tail_stall_horizon:g}×) and β had decayed to "
                            f"{beta:.3e} — the step size, not the physics, stalled. "
                            f"Re-open β to {beta_max:g} and keep sweeping",
                            flush=True,
                        )
                    else:
                        # β is already at the ceiling. This used to stop the run, but
                        # the thermal layer has not been checked yet; keep sweeping at
                        # a tiny step and let outer_max / the thermal convergence test
                        # decide. Resetting the counter prevents a silent spin report.
                        print(
                            f"[{outer:02d}] film_inc={film_inc:.3e} is flat while load is "
                            f"balanced and β is already at the {beta_max:g} ceiling; "
                            f"thermal-viscosity is not closed yet — keep the outer loop",
                            flush=True,
                        )
                        tail_stall_count = 0
            else:
                tail_prev_inc = None
                tail_stall_count = 0
            beta, shrink_streak = adapt_beta(
                beta, film_inc, prev_film_inc, shrink_streak, cfg.beta_min, beta_max
            )
            # The trust-region step is linear in the pressures, but p_asp(H) is not:
            # at the current state dp_asp/dH is ~13× stiffer than 1/diag(C), so a
            # β = ω_h step can *increase* the deficit (0.030 → 0.054). Re-search β on
            # the GW table and keep the candidate that actually lowers the load.
            # Only do this while there IS a load deficit to correct: once the load is
            # balanced (rel ≤ load_tol) every candidate β ties at rel≈0 and the
            # argmin degenerates to noise, pinning β at beta_min and freezing H
            # (~1%/outer decay instead of the healthy ~10%). Let adapt_beta drive β
            # back toward beta_max in that regime.
            if rel > cfg.load_tol:
                beta_hat, rel_hat = load_reducing_beta(
                    cfg, case["gw"], case["y"], h, pf, pasp, case["psc"],
                    delta_big_h, film_beta_ladder(beta, cfg.beta_min, beta_max), rel,
                )
                if beta_hat is not None:
                    beta = beta_hat
                    record["load_after"] = rel_hat
            prev_film_inc = film_inc
            if cfg.film_substeps > 0:
                h, applied, residual_sub, capped, h_change_sub, sub_trace = film_subrelax(
                    cfg, case, pf, h, cfg.film_sub_beta, cfg.film_substeps)
                record["sub_residual"] = residual_sub
                record["sub_h_change_mm"] = h_change_sub * cfg.sigma * 1.0e3
                record["sub_trace"] = sub_trace
                film_inc = residual_sub
            else:
                step, capped = damped_film_step(delta_big_h, beta, cfg.h_step_max)
                h = np.clip(h + step, case["gw"].h_grid[0], cfg.h_max)
                applied = float(np.max(np.abs(step)))
            record["action"] = "film"
            record["residual_H_mm"] = film_inc * cfg.sigma * 1.0e3
            record["h_def_mm"] = float(np.max(np.abs(h - case["h0"]))) * cfg.sigma * 1.0e3
            record["h_def_inc_mm"] = applied * cfg.sigma * 1.0e3
            record["beta"] = beta
            record["applied"] = applied
            record["trust"] = capped
            record["h_min"] = float(h.min())
            record["h_max"] = float(h.max())
            history.append(record)
            recorded = True
            print(
                f"[{outer:02d}] film  load={rel:.3e} -> {record.get('load_after', rel):.3e} "
                f"|ΔH|={film_inc:.3e} "
                f"applied={applied:.3e} β={beta:.3e} "
                f"res={record['res_scaled']:.3e} "
                f"H[{h.min():.2f}, {h.max():.2f}]"
                + (" trust" if capped else ""),
                flush=True,
            )
            if (getattr(cfg, "update_angle_every", False)
                    and not getattr(cfg, "freeze_angle", False)
                    and angle_gate_ok):
                ut_n, kappa_n, angle_n, kerr, pre_a, dlt = tangential_update(
                    cfg, case, h, angle, mu, dp_dx, pasp, ut, kappa
                )
                # q_spread is diagnostic only (the qy loss was removed).  It
                # degenerates when the net Q is near zero, so it must not gate κ.
                if kerr > cfg.kappa_tol:
                    ut, kappa, angle = ut_n, kappa_n, angle_n
                    angle_prev_full = pre_a
                    # The angle just changed by a finite amount: the new shear
                    # source 6ξ k ∂φ_scy/∂Y must be ramped in by the next opening
                    # pass, exactly as in the non-update-every path below. Setting
                    # shear_ramp=1 here committed the source as a step; measured on
                    # this case res_scaled went 1.0e-3 -> 3.9e0 on step 1 and the
                    # F-Φ pass never recovered.
                    shear_ramp = 0.0
                    reopen = True
                    if getattr(cfg, "jfo_base", False):
                        jfo_base_on = refresh_jfo_base(model, cfg, h, angle, mu,
                                                       tag=f"film+angle outer {outer}")
                    else:
                        jfo_base_on = True
                    record["action"] = "film+angle"
                    record["kappa_err"] = kerr
                    record["d_angle"] = float(np.max(np.abs(dlt)))
                    print(
                        f"[{outer:02d}] film+angle |Δκ|={kerr:.3e} "
                        f"|Δθ|_∞={float(np.max(np.abs(dlt))):.3e} "
                        f"θ in [{angle.min():.3f},{angle.max():.3f}]",
                        flush=True,
                    )
            rel_after = record.get("load_after", rel)
            dh = float("inf")
            if len(h_hist) > cfg.dh_window:
                dh = float(np.max(np.abs(h - h_hist[-1 - cfg.dh_window])))
            record["dh_window"] = dh
            if rel_after <= cfg.load_tol and applied <= cfg.applied_tol:
                record["film_converged"] = True
                print(
                    f"[{outer:02d}] film converged: load={rel_after:.2e} "
                    f"applied={applied:.2e} dh({cfg.dh_window})={dh:.3e} "
                    f"film_inc={film_inc:.2e} "
                    f"H[{h.min():.2f},{h.max():.2f}] κmax={np.max(np.abs(kappa)):.3f}; "
                    f"evaluate mechanical/thermal",
                    flush=True,
                )
                # Fall through to the mechanical/thermal block: the viscosity has
                # not been checked against the bulk temperature yet. `record` is
                # already in `history` (appended above); the thermal block mutates
                # the same dict instead of appending a second row.
            else:
                on_rail = np.all(h <= case["gw"].h_grid[0] + 1e-8) or np.all(h >= cfg.h_max - 1e-8)
                if on_rail and applied > 0.5 * cfg.h_step_max:
                    print(
                        "阻尼步之后膜厚仍然整条贴在边界上。停止并保存当前场。",
                        flush=True,
                    )
                    break
                continue

        if not recorded:
            history.append(record)
            recorded = True
        # If the film branch was skipped (h_def already <= 0.01 mm), the stored
        # `applied` is a stale value from an earlier outer; the h is stationary,
        # so treat the applied step as zero for the strict stop test.
        if not film_branch_ran:
            applied = 0.0
        rel_after = record.get("load_after", rel)
        dh = record.get("dh_window")
        if dh is None:
            dh = float("inf")
            if len(h_hist) > cfg.dh_window:
                dh = float(np.max(np.abs(h - h_hist[-1 - cfg.dh_window])))
            record["dh_window"] = dh
        # Evaluate traction/flow on the solved state (h_solved + psi) so the bulk
        # temperature corresponds to the field the network actually solved.
        tau_f, _ = lip_traction(cfg, h_solved, angle, mu, dp_dx)
        tau_a = asperity_traction(cfg, pasp)
        ut_hat = case["ct"] @ (tau_f + tau_a)
        record["dp_dx_absmax"] = float(np.max(np.abs(dp_dx)))
        if getattr(cfg, "freeze_angle", False):
            record["kappa_err"] = 0.0
        elif not getattr(cfg, "update_angle_every", False):
            ut = (1.0 - cfg.omega_t) * ut + cfg.omega_t * ut_hat if cfg.omega_t < 1.0 else ut_hat
            kappa_hat = kappa_from_displacement(ut_hat, case["y"])
            kappa_used = kappa_from_displacement(ut, case["y"])
            # Stop on the undamped traction. The stored κ is the one that defines the angle.
            kappa_err = float(np.max(np.abs(kappa_hat - kappa)))
            record["kappa_err"] = kappa_err
            pre_angle = angle.copy()
            angle_new = texture_angle(kappa_used, cfg.theta0)
            # q_spread is diagnostic only (see the note in the film branch).
            if kappa_err > cfg.kappa_tol:
                delta = angle_new - angle
                cap = cfg.angle_step_max
                if cap > 0.0 and np.max(np.abs(delta)) > cap:
                    delta = np.clip(delta, -cap, cap)
                    angle_new = angle + delta
                    kappa_used = np.tan(cfg.theta0 - angle_new)
                kappa = kappa_used
                angle = angle_new
                record["action"] = "angle"
                # The source is about to change by a finite amount (a.k.a. the old
                # "L_pde jumps (expected)"). Reset the continuation: the next opening
                # pass starts from the *old* angle field with ramp 0 and ramps the new
                # source in over its 4000 steps.
                angle_prev_full = pre_angle.copy()
                shear_ramp = 0.0
                if getattr(cfg, "jfo_base", False):
                    jfo_base_on = refresh_jfo_base(model, cfg, h, angle, mu,
                                                   tag=f"angle outer {outer}")
                else:
                    jfo_base_on = True
                print(
                    f"[{outer:02d}] angle load={rel:.3e} |Δκ|={kappa_err:.3e} "
                    f"ω_t={cfg.omega_t:g} |Δθ|_∞={float(np.max(np.abs(delta))):.3e} "
                    f"θ in [{angle.min():.3f}, {angle.max():.3f}]"
                )
                reopen = True
                # Post-tilt film_inc jumps for pressure, not geometry; do not let adapt_beta
                # treat that jump as growth vs the pre-tilt film_inc, and restore β headroom.
                prev_film_inc = None
                shrink_streak = 0
                beta = beta_max
                continue
        else:
            # The film branch already applied tangential_update for this outer.
            # If the film was already converged (branch skipped), do it here so a
            # viscosity change can still move κ.
            if not film_branch_ran and angle_gate_ok:
                ut_n, kappa_n, angle_n, kerr, pre_a, dlt = tangential_update(
                    cfg, case, h, angle, mu, dp_dx, pasp, ut, kappa
                )
                record["kappa_err"] = kerr
                # q_spread is diagnostic only (the qy loss was removed).  It
                # degenerates when the net Q is near zero, so it must not gate κ.
                if kerr > cfg.kappa_tol:
                    ut, kappa, angle = ut_n, kappa_n, angle_n
                    angle_prev_full = pre_a
                    # Reset the shear-source continuation: the next opening pass
                    # ramps the new source in from the old angle (see pinn.residual).
                    shear_ramp = 0.0
                    reopen = True
                    if getattr(cfg, "jfo_base", False):
                        jfo_base_on = refresh_jfo_base(model, cfg, h, angle, mu,
                                                       tag=f"angle outer {outer}")
                    else:
                        jfo_base_on = True
                    record["action"] = "angle"
                    record["d_angle"] = float(np.max(np.abs(dlt)))
                    print(
                        f"[{outer:02d}] angle |Δκ|={kerr:.3e} "
                        f"|Δθ|_∞={float(np.max(np.abs(dlt))):.3e} "
                        f"θ in [{angle.min():.3f},{angle.max():.3f}]",
                        flush=True,
                    )
                    continue
            else:
                kappa_hat = kappa_from_displacement(ut_hat, case["y"])
                record["kappa_err"] = float(np.max(np.abs(kappa_hat - kappa)))

        if getattr(cfg, "full_film", False):
            flow, _ = model_flux(cfg, model, h_solved, angle, mu)
        else:
            flow = pumping_rate(cfg, h_solved, angle, mu, dpsi_dx, dpsi_dy)
        q_y = flow["q_y"]
        torque = friction_torque(cfg, tau_f + tau_a, case["y"])
        q_ring = flow["q_ring"]
        # q_spread is the conserved-quantity metric.  When it exceeds the
        # tolerance (always the case once the qy constraint is removed and the
        # net Q is a small residual of two large terms) the oil-side q_Y(0) is
        # contaminated by the boundary layer; report the conserved Y-mean flux.
        q_spread_now = float(record.get("q_spread", 0.0))
        q_ring_mean = float(flow.get("q_ring_mean", q_ring))
        record["q_ring_Y0_mm3s"] = q_ring * 1.0e9
        if q_spread_now > cfg.qy_spread_tol:
            print(
                f"[{outer:02d}] [warn] q_spread={q_spread_now:.3e} > "
                f"{cfg.qy_spread_tol:g}: Q uses the conserved Y-mean "
                f"({q_ring_mean * 1.0e9:.2f}) not the oil-side "
                f"({q_ring * 1.0e9:.2f}) mm^3/s",
                flush=True,
            )
            q_ring = q_ring_mean
        power = torque * cfg.speed / cfg.radius
        rise = temperature_rise(cfg, power, q_ring)
        record["q_ring_mm3s"] = q_ring * 1.0e9
        record["torque"] = torque
        record["action"] = "mechanical"
        # Trace: split the ring flow into its Couette (μ-independent) and
        # Poiseuille (∝1/μ) parts, and record p_max/Q with h_min / floor count.
        record["Q_shear_mm3s"] = float(flow.get("q_ring_shear", float("nan"))) * 1.0e9
        record["Q_pres_mm3s"] = float(flow.get("q_ring_pres", float("nan"))) * 1.0e9
        record["p_max_over_Q"] = (float(record.get("p_max_MPa", float("nan")))
                                  / max(abs(record["q_ring_mm3s"]), 1.0e-30))
        print(
            f"[{outer:02d}] trace p_max={record.get('p_max_MPa', float('nan')):.3f} MPa "
            f"Q={record['q_ring_mm3s']:.2f} p_max/Q={record['p_max_over_Q']:.3e} MPa·s/mm3 "
            f"h_min={record.get('h_nom_min', float('nan')):.3f} "
            f"n_floor={record.get('on_floor', -1)} "
            f"Q_sh={record['Q_shear_mm3s']:.1f} Q_pr={record['Q_pres_mm3s']:.1f} mm3/s",
            flush=True,
        )
        if rise is None:
            if press_inc > cfg.press_tol:
                print(
                    f"[{outer:02d}] pressure ‖ΔΨ‖_∞={press_inc:.3e} > {cfg.press_tol:g}; "
                    f"keep outer loop (Q={record['q_ring_mm3s']:.2f} mm^3/s)",
                    flush=True,
                )
                continue
            print(
                f"[{outer:02d}] mechanical  Q={record['q_ring_mm3s']:.2f} mm^3/s  "
                f"M={torque:.3e} N·m"
            )
            break
        mu_target = cfg.mu_ref * math_exp(-cfg.beta * rise)
        temperature = cfg.t_ref + rise
        record["mu_target"] = mu_target
        record["temperature"] = temperature
        record["delta_mu"] = abs(mu_target - mu)
        dT_eq = abs(mu_target - mu) / max(cfg.beta * mu, 1.0e-30)
        film_inc_mm = film_inc * cfg.sigma * 1.0e3
        h_def_mm = float(np.max(np.abs(h - case["h0"]))) * cfg.sigma * 1.0e3
        h_def_inc_mm = float(applied) * cfg.sigma * 1.0e3 if np.isfinite(applied) else float("inf")
        record["dT_eq"] = dT_eq
        record["film_inc_mm"] = film_inc_mm
        record["h_def_mm"] = h_def_mm
        record["h_def_inc_mm"] = h_def_inc_mm
        record["residual_H_mm"] = film_inc_mm
        mu_new = float(np.clip(
            (1.0 - cfg.mu_relax) * mu + cfg.mu_relax * mu_target,
            cfg.mu_min, cfg.mu_ref,
        ))
        # He et al. step (4): temperature error <= 1 C.  Convert the viscosity
        # residual to an equivalent temperature error through mu = mu0 exp(-a dT).
        heat_due = dT_eq >= cfg.temperature_tol_C
        if cfg.strict_stop:
            heat_due = heat_due or (abs(mu_target - mu) >= cfg.mu_tol)
        if heat_due:
            thermal_iters += 1
            if thermal_iters > cfg.thermal_max:
                record["action"] = "thermal_cap"
                print(
                    f"[{outer:02d}] thermal iteration cap reached "
                    f"(mu={mu:.4f}, target={mu_target:.4f}); stop with the current state",
                    flush=True,
                )
                break
            mu_old = mu
            mu = mu_new
            record["mu"] = mu
            record["action"] = "heat"
            print(
                f"[{outer:02d}] heat  T={temperature:.2f} C  "
                f"mu {mu_old:.4f} -> {mu:.4f}  "
                f"(target {mu_target:.4f}, |Δμ|={record['delta_mu']:.2e}, "
                f"dT={dT_eq:.2f} C)",
                flush=True,
            )
            continue
        # He et al. step (3): stop when the actual deformation increment
        # h_def_inc <= 0.01 mm; the unrelaxed residual_H is required separately.
        he_ok = (dT_eq <= cfg.temperature_tol_C
                 and film_inc_mm <= cfg.hdef_tol_m * 1.0e3
                 and (cfg.strict_residual_tol_m is None
                      or film_inc_mm <= cfg.strict_residual_tol_m * 1.0e3)
                 and rel_after <= cfg.load_tol)
        strict_ok = (press_inc <= cfg.press_tol
                     and dh <= cfg.dh_tol
                     and applied <= cfg.applied_tol
                     and abs(mu_target - mu) <= cfg.mu_tol
                     and record.get("kappa_err", 0.0) <= cfg.kappa_tol)
        if he_ok and (not cfg.strict_stop or strict_ok):
            record["action"] = "thermal"
            thermal_converged = True
            suffix = " + strict)" if cfg.strict_stop else ")"
            print(
                f"[{outer:02d}] thermal converged (He criteria{suffix}: "
                f"h_def(residual_H)={film_inc_mm:.4f} mm <= {cfg.hdef_tol_m * 1e3:g} mm, "
                f"dT={dT_eq:.3f} C <= {cfg.temperature_tol_C:g} C, "
                f"T={temperature:.2f} C, mu={mu:.4f}, load={rel_after:.2e}, "
                f"Q={record['q_ring_mm3s']:.1f} mm3/s",
                flush=True,
            )
            break
        if press_inc > cfg.press_tol:
            record["action"] = "pressure"
            print(
                f"[{outer:02d}] pressure ‖ΔΨ‖_∞={press_inc:.3e} > {cfg.press_tol:g}; "
                f"keep outer loop (T={temperature:.2f} C)",
                flush=True,
            )
            continue
        if dh > cfg.dh_tol:
            record["action"] = "film_tail"
            print(
                f"[{outer:02d}] thermal target met (T={temperature:.2f} C, "
                f"mu={mu:.4f}) but dh({cfg.dh_window})={dh:.3e} > {cfg.dh_tol:g}; "
                f"keep the outer loop",
                flush=True,
            )
            continue
        record["action"] = "thermal"
        thermal_converged = True
        print(
            f"[{outer:02d}] thermal converged (strict): T={temperature:.2f} C  "
            f"mu={mu:.4f} (target {mu_target:.4f}, |Δμ|={record['delta_mu']:.2e}, "
            f"dT={dT_eq:.2f} C)  "
            f"load={rel_after:.2e} applied={applied:.2e} "
            f"dh({cfg.dh_window})={dh:.3e} h_def={film_inc_mm:.3f} mm "
            f"H[{h.min():.2f},{h.max():.2f}] κmax={np.max(np.abs(kappa)):.3f}",
            flush=True,
        )
        break
    else:
        print("outer iteration reached outer_max before the stopping tests were all met")

    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               cfg.out_dir / "pinn_final.pt")
    if q_y is None or not thermal_converged:
        # Recompute the mechanical/thermal quantities at the final solved state.
        # q_y may have been set in an earlier outer (e.g. before a heat update),
        # and the loop can also exit via outer_max or a stall; recomputing keeps
        # mu, T, Q and M mutually consistent. On a thermal-converged exit the
        # last mechanical block already evaluated this state, so it is skipped.
        pasp = case["gw"].pressure_of(h_solved)
        if pf is None:
            pf = axial_pressure(trained["psi"], cfg)
        dpsi_dx2, dpsi_dy2, _ = axial_derivative_means(trained["psi"], cfg)
        dp_dx2 = dpsi_dx2 * cfg.delta_p / cfg.length_x
        tau_f, _ = lip_traction(cfg, h_solved, angle, mu, dp_dx2)
        tau_a = asperity_traction(cfg, pasp)
        if getattr(cfg, "full_film", False):
            flow, _ = model_flux(cfg, model, h_solved, angle, mu)
        else:
            flow = pumping_rate(cfg, h_solved, angle, mu, dpsi_dx2, dpsi_dy2)
        q_y = flow["q_y"]
        q_ring = flow["q_ring"]
        torque = friction_torque(cfg, tau_f + tau_a, case["y"])
        power = torque * cfg.speed / cfg.radius
        q_spread_now = float((history[-1].get("q_spread", 0.0)) if history else 0.0)
        q_ring_mean = float(flow.get("q_ring_mean", q_ring))
        if q_spread_now > cfg.qy_spread_tol:
            print(
                f"[final] [warn] q_spread={q_spread_now:.3e} > {cfg.qy_spread_tol:g}: "
                f"Q uses the conserved Y-mean ({q_ring_mean * 1.0e9:.2f}) not the "
                f"oil-side ({q_ring * 1.0e9:.2f}) mm^3/s",
                flush=True,
            )
            q_ring = q_ring_mean
        rise = temperature_rise(cfg, power, q_ring)
        if history:
            _rec = history[-1]
            _rec["q_ring_Y0_mm3s"] = float(flow["q_ring"]) * 1.0e9
            _rec["q_ring_mm3s"] = q_ring * 1.0e9
            _rec["Q_shear_mm3s"] = float(flow.get("q_ring_shear", float("nan"))) * 1.0e9
            _rec["Q_pres_mm3s"] = float(flow.get("q_ring_pres", float("nan"))) * 1.0e9
            _rec["p_max_MPa"] = float(_rec.get("psi_max", float("nan"))) * cfg.delta_p / 1.0e6
            _rec["p_max_over_Q"] = (_rec["p_max_MPa"]
                                    / max(abs(_rec["q_ring_mm3s"]), 1.0e-30))
            print(
                f"[final] trace p_max={_rec['p_max_MPa']:.3f} MPa "
                f"Q={_rec['q_ring_mm3s']:.2f} p_max/Q={_rec['p_max_over_Q']:.3e} "
                f"h_min={_rec.get('h_nom_min', float('nan')):.3f} "
                f"n_floor={_rec.get('on_floor', -1)} "
                f"Q_sh={_rec['Q_shear_mm3s']:.1f} Q_pr={_rec['Q_pres_mm3s']:.1f} mm3/s",
                flush=True,
            )
        if rise is not None:
            temperature = cfg.t_ref + rise
            mu_target = cfg.mu_ref * math_exp(-cfg.beta * rise)
        status = "thermally converged" if thermal_converged else (
            f"thermal NOT converged (mu_target={mu_target:.4f})"
            if mu_target is not None else "thermal not evaluated"
        )
        print(f"[final] flow/torque/heat computed at the stopped state: "
              f"Q={q_ring*1e9:.3f} mm^3/s M={torque:.3e} N·m "
              f"T={temperature if temperature is None else round(temperature, 2)} C "
              f"mu_solved={mu:.4f} | {status}", flush=True)
    payload = {
        "y": case["y"],
        "x": np.linspace(0.0, cfg.length_x, trained["psi"].shape[1], endpoint=False),
        "psc": case["psc"],
        "h0": case["h0"],
        "h": h_solved,
        "h_next": h,
        "angle": angle,
        "kappa": kappa,
        "ut": ut,
        "psi": trained["psi"],
        "theta": trained["theta"],
        "mu": np.array(mu),
        "heat_length": np.array(cfg.heat_length if cfg.heat_length is not None else np.nan),
        "history": history,
        "trace": trace,
    }
    if pf is not None:
        payload["pf"] = pf
        payload["pasp"] = pasp
    if tau_f is not None:
        payload["tau_f"] = tau_f
        payload["tau_asp"] = tau_a
    if q_y is not None:
        payload["q_y"] = q_y
    if torque is not None:
        payload["torque"] = np.array(torque)
        payload["q_ring"] = np.array(q_ring)
        if flow is not None and "q_ring_mean" in flow:
            payload["q_ring_mean"] = np.array(flow["q_ring_mean"])
            payload["q_ring_contact"] = np.array(flow["q_ring_contact"])
            payload["q_period_y"] = np.asarray(flow.get("q_period", flow.get("q_period_y", q_y)))
    if temperature is not None:
        payload["temperature"] = np.array(temperature)
    if mu_target is not None:
        payload["mu_target"] = np.array(mu_target)
    payload["thermal_converged"] = np.array(bool(thermal_converged))
    np.savez(cfg.out_dir / "step1_fields.npz", **{k: v for k, v in payload.items() if k not in ("history", "trace")})
    (cfg.out_dir / "step1_history.json").write_text(json.dumps(history, indent=2))
    (cfg.out_dir / "inner_trace.json").write_text(json.dumps(trace))
    written = save_figures(payload, cfg.out_dir / "figures")
    print(f"图已写入 {cfg.out_dir / 'figures'}")
    print(f"CSV 已写入 {cfg.out_dir / 'csv'}")
    for path in written:
        print(f"  {path.name}")
    elapsed = time.perf_counter() - t_wall0
    hours, rem = divmod(elapsed, 3600.0)
    minutes, seconds = divmod(rem, 60.0)
    print(
        f"训练总时间: {elapsed:.1f} s "
        f"({int(hours):d}h {int(minutes):02d}m {seconds:04.1f}s)",
        flush=True,
    )
    return payload


def math_exp(x: float) -> float:
    return float(np.exp(x))


def build_config(args) -> Config:
    cfg = Config()
    cfg.n_x = args.nx
    if getattr(args, "y_features", None) is not None:
        cfg.y_features = args.y_features
    if getattr(args, "y_modes", None) is not None:
        cfg.y_modes = int(args.y_modes)
    _bl = getattr(args, "y_bl_scales", "") or ""
    cfg.y_bl_scales = tuple(float(s) for s in _bl.split(",") if s.strip())
    cfg.flux_form = getattr(args, "flux_form", False)
    cfg.q_flux_init = getattr(args, "q_flux_init", None)
    cfg.q_flux_freeze = getattr(args, "q_flux_freeze", False)
    cfg.grad_clip = getattr(args, "grad_clip", 0.0)
    cfg.y_only = getattr(args, "y_only", False)
    cfg.focus_clamp = getattr(args, "focus_clamp", 5.0)
    # BC form is fixed to the HARD constraint (Xi 2024 Eq.7:
    # phi = lift + l(x)*N, l=y(1-y)), which enforces psi(0)=phi_oil,
    # psi(1)=phi_mud exactly.  The soft (tanh) and penalty BC variants are
    # disabled project-wide so the loss never carries a BC term.
    if getattr(args, "soft_bc", False) or getattr(args, "bc_penalty", False):
        print("[warn] --soft-bc / --bc-penalty are disabled; the project uses the "
              "hard-BC form phi = lift + gate*raw (Xi 2024). Forcing hard BC.",
              flush=True)
    cfg.soft_bc = False
    cfg.bc_penalty = False
    cfg.phi_scale = getattr(args, "phi_scale", 6.0)
    cfg.pretrain_penalty_steps = int(getattr(args, "pretrain_penalty_steps", 1000) or 0)
    cfg.pretrain_penalty_lr = float(getattr(args, "pretrain_penalty_lr", 1.0e-3))
    cfg.pretrain_softbc = getattr(args, "pretrain_softbc", "")
    cfg.pretrain_steps = getattr(args, "pretrain_steps", 1000)
    cfg.pretrain_lr = getattr(args, "pretrain_lr", 1.0e-3)
    cfg.pretrain_ckpt = getattr(args, "pretrain_ckpt", "")
    cfg.balance_zero_ratio = getattr(args, "balance_zero_ratio", 0.0)
    cfg.balance_zero_floor = getattr(args, "balance_zero_floor", 0.0)
    cfg.rebalance_every = getattr(args, "rebalance_every", 0)
    cfg.blow_min_steps = getattr(args, "blow_min_steps", 50)
    cfg.blow_factor = getattr(args, "blow_factor", 30.0)
    cfg.inner_steps = args.inner_steps
    cfg.warm_steps = args.warm_steps
    cfg.inner_passes = args.inner_passes
    cfg.log_every = args.log_every
    cfg.outer_max = args.outer_max
    cfg.lbfgs_steps = args.lbfgs_steps
    cfg.omega_h = args.omega_h
    cfg.beta_max = args.beta_max
    cfg.beta_min = getattr(args, "beta_min", cfg.beta_min)
    cfg.h_step_max = args.h_step_max
    cfg.film_substeps = getattr(args, "film_substeps", cfg.film_substeps)
    cfg.film_sub_beta = getattr(args, "film_sub_beta", cfg.film_sub_beta)
    cfg.omega_t = args.omega_t
    cfg.angle_step_max = args.angle_step_max
    cfg.press_tol = args.press_tol
    cfg.fluid_mode = getattr(args, "fluid_mode", "pinn")
    cfg.init_weights = getattr(args, "init_weights", "")
    cfg.init_state = getattr(args, "init_state", "")
    cfg.init_mu = getattr(args, "init_mu", None)
    cfg.init_psi = getattr(args, "init_psi", "")
    if getattr(args, "mu_beta", None) == 0 and cfg.init_mu is not None:
        # Isothermal: keep mu at the initial value; otherwise mu_target would
        # snap back to mu_ref and the thermal block would "heat" for no reason.
        cfg.mu_ref = float(cfg.init_mu)
    if getattr(args, "mu_beta", None) is not None:
        cfg.beta = args.mu_beta
    cfg.freeze_angle = getattr(args, "freeze_angle", False)
    cfg.front_flooded = getattr(args, "front_flooded", False)
    cfg.kappa_uniform = getattr(args, "kappa_uniform", None)
    if cfg.kappa_uniform is not None:
        cfg.freeze_angle = True
    cfg.normal_scale = getattr(args, "normal_scale", cfg.normal_scale)
    cfg.tangential_scale = getattr(args, "tangential_scale", cfg.tangential_scale)
    cfg.temperature_tol_C = getattr(args, "temp_tol_c", cfg.temperature_tol_C)
    cfg.strict_stop = getattr(args, "strict_stop", False)
    cfg.hdef_tol_m = getattr(args, "hdef_tol_mm", cfg.hdef_tol_m * 1e3) * 1e-3
    if getattr(args, "strict_residual_tol_mm", None) is not None:
        cfg.strict_residual_tol_m = float(args.strict_residual_tol_mm) * 1e-3
    cfg.front_y1 = getattr(args, "front_y1", 0.20)
    cfg.front_y2 = getattr(args, "front_y2", 0.88)
    cfg.front_w = getattr(args, "front_w", 0.05)
    cfg.front_stop_res = getattr(args, "front_stop_res", 1.0e-2)
    cfg.front_pass_res = getattr(args, "front_pass_res", 2.0e-3)
    cfg.dh_tol = getattr(args, "dh_tol", 0.05)
    cfg.dh_window = getattr(args, "dh_window", 5)
    cfg.film_stop_tol = getattr(args, "film_stop_tol", 0.5)
    cfg.applied_tol = getattr(args, "applied_tol", 2.0e-3)
    cfg.update_angle_every = getattr(args, "update_angle_every", True)
    cfg.kappa_tol = getattr(args, "kappa_tol", cfg.kappa_tol)
    cfg.kappa_mode = getattr(args, "kappa_mode", cfg.kappa_mode)
    cfg.kappa_smooth = getattr(args, "kappa_smooth", 0)
    cfg.kappa_max = getattr(args, "kappa_max", 0.0)
    cfg.mu_relax = getattr(args, "mu_relax", cfg.mu_relax)
    cfg.mu_min = getattr(args, "mu_min", cfg.mu_min)
    cfg.mu_tol = getattr(args, "mu_tol", cfg.mu_tol)
    cfg.thermal_max = getattr(args, "thermal_max", cfg.thermal_max)
    cfg.qy_spread_tol = getattr(args, "qy_spread_tol", cfg.qy_spread_tol)
    cfg.qy_weight = getattr(args, "qy_weight", cfg.qy_weight)
    if float(getattr(args, "qy_weight", 0.0) or 0.0) != 0.0:
        print(
            "[warn] --qy-weight is deprecated and IGNORED (the qy term was "
            "removed from pinn.py on 2026-12-08); q_spread is diagnostic only. "
            f"Requested value {args.qy_weight} is NOT applied.",
            flush=True,
        )
    cfg.full_film = getattr(args, "full_film", False)
    cfg.pde_weight = getattr(args, "pde_weight", cfg.pde_weight)
    if getattr(args, "lr_start", None) is not None:
        cfg.lr_start = float(args.lr_start)
    if getattr(args, "lr_end", None) is not None:
        cfg.lr_end = float(args.lr_end)
    if getattr(args, "res_tol", None) is not None:
        cfg.res_tol = float(args.res_tol)
    if getattr(args, "post_tilt_res_gate", None) is not None:
        cfg.post_tilt_res_gate = float(args.post_tilt_res_gate)
    cfg.loss_balance = getattr(args, "loss_balance", cfg.loss_balance) or cfg.loss_balance
    cfg.balance_w_min = getattr(args, "balance_w_min", cfg.balance_w_min)
    cfg.balance_w_max = getattr(args, "balance_w_max", cfg.balance_w_max)
    cfg.balance_floor_ratio = getattr(args, "balance_floor_ratio", cfg.balance_floor_ratio)
    cfg.adaptive_colloc = getattr(args, "adaptive_colloc", cfg.adaptive_colloc)
    cfg.colloc_c_p = getattr(args, "colloc_c_p", cfg.colloc_c_p)
    cfg.colloc_c_grad = getattr(args, "colloc_c_grad", cfg.colloc_c_grad)
    cfg.colloc_max_rounds = getattr(args, "colloc_max_rounds", cfg.colloc_max_rounds)
    cfg.colloc_max_points = getattr(args, "colloc_max_points", cfg.colloc_max_points)
    cfg.colloc_min_steps = getattr(args, "colloc_min_steps", cfg.colloc_min_steps)
    cfg.colloc_bl_frac = getattr(args, "colloc_bl_frac", cfg.colloc_bl_frac)
    cfg.h_c = getattr(args, "h_c", cfg.h_c)
    if getattr(args, "eta", None) is not None:
        cfg.eta = float(args.eta)
    if getattr(args, "open_steps", None) is not None:
        cfg.open_steps = args.open_steps
    cfg.textured = getattr(args, "textured", False)
    if getattr(cfg, "y_only", False) and cfg.textured:
        # y_only feeds x=0 into the network, so any term with a d/dx vanishes.
        # In the textured branch the coefficients (kxx, kxy, K) still vary in x,
        # so kxx*psi_xx and kxy*psi_x would silently collapse to zero and the
        # equation becomes wrong with no NaN/error.  Refuse.
        raise ValueError(
            "--y-only is incompatible with --textured: with x=0 the d/dx terms "
            "kxx*psi_xx and kxy*psi_x vanish while the coefficients still vary "
            "in x, giving a silently wrong equation.")
    cfg.texture_depth_um = getattr(args, "texture_depth_um", 0.8)
    cfg.texture_duty = getattr(args, "texture_duty", 0.3)
    cfg.texture_edge = getattr(args, "texture_edge", 0.04)
    cfg.jfo_base = getattr(args, "jfo_base", False)
    cfg.texture_ramp = getattr(args, "texture_ramp", False)
    cfg.texture_ramp_outers = getattr(args, "texture_ramp_outers", 10)
    cfg.texture_ramp_hold = getattr(args, "texture_ramp_hold", 2)
    cfg.hold_film = getattr(args, "hold_film", False)
    if getattr(args, "out_dir", ""):
        cfg.out_dir = Path(args.out_dir)
    if args.heat_length is not None:
        cfg.heat_length = args.heat_length
    if args.psc:
        cfg.psc_path = Path(args.psc)
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Step-1 hierarchical PINN for the rotary lip seal")
    parser.add_argument("--inner-steps", type=int, default=800)
    parser.add_argument("--log-every", type=int, default=500, help="print inner losses every N steps")
    parser.add_argument("--warm-steps", type=int, default=250)
    parser.add_argument("--inner-passes", type=int, default=3, help="training passes on one frozen film before an outer update")
    parser.add_argument("--outer-max", type=int, default=150, help="outer-loop ceiling; the stall exits truncate it earlier")
    parser.add_argument("--lbfgs-steps", type=int, default=20, help="L-BFGS polish iters after each Adam pass; 0 disables")
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--y-features", choices=["fourier", "raw", "hybrid"], default=None,
                        help="Y input basis: fourier, raw, or hybrid (raw + low-frequency Y modes)")
    parser.add_argument("--y-modes", type=int, default=None,
                        help="number of low-frequency Y modes for --y-features hybrid")
    parser.add_argument("--y-bl-scales", type=str, default="",
                        help="comma-separated boundary-layer widths for exp(-(1-y)/d) features (e.g. 0.05,0.02)")
    parser.add_argument("--flux-form", action="store_true",
                        help="use the first-order (first-integral) residual for the axisymmetric full-film case")
    parser.add_argument("--q-flux-init", type=float, default=None,
                        help="initial value for the learnable constant flux (flux form)")
    parser.add_argument("--q-flux-freeze", action="store_true",
                        help="freeze the constant flux (recommended for the prescribed-kappa validation)")
    parser.add_argument("--grad-clip", type=float, default=0.0,
                        help="clip the global gradient norm before each Adam step (0 = off)")
    parser.add_argument("--y-only", dest="y_only", action="store_true", default=True,
                        help="DEFAULT ON: feed x=0 so the network is X-uniform (axisymmetric "
                             "full-film) == hard periodic constraint.  Textured runs must pass "
                             "--no-y-only (the y_only x textured combo is refused).")
    parser.add_argument("--no-y-only", dest="y_only", action="store_false",
                        help="keep x in the network (soft per); only for textured runs")
    parser.add_argument("--focus-clamp", type=float, default=5.0,
                        help="upper clamp of the residual focus weight (default 5)")
    parser.add_argument("--soft-bc", action="store_true",
                        help="DISABLED: soft BC is turned off; the project forces the hard-BC form (Xi 2024)")
    parser.add_argument("--bc-penalty", action="store_true",
                        help="DISABLED: forced off; hard BC is the project default (Xi 2024)")
    parser.add_argument("--pretrain-penalty-steps", type=int, default=1000,
                        help="self-distillation steps when --bc-penalty is on (freeze the "
                             "current hard-gate output, fit the penalty ansatz to it); 0 disables")
    parser.add_argument("--pretrain-penalty-lr", type=float, default=1.0e-3)
    parser.add_argument("--phi-scale", type=float, default=6.0,
                        help="pressure bound for the soft-BC tanh output")
    parser.add_argument("--pretrain-softbc", type=str, default="",
                        help="npz with a psi field used to supervised-pretrain the soft-BC network")
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--pretrain-lr", type=float, default=1.0e-3)
    parser.add_argument("--pretrain-ckpt", type=str, default="",
                        help="hard-lift checkpoint used for a smooth pretrain target")
    parser.add_argument("--balance-zero-ratio", type=float, default=0.0,
                        help="zero an auxiliary weight when L_j < ratio*L_pde (0 = off)")
    parser.add_argument("--balance-zero-floor", type=float, default=0.0,
                        help="also zero when L_j is below this absolute floor")
    parser.add_argument("--rebalance-every", type=int, default=0,
                        help="re-balance the active loss weights every N Adam steps (0 = pass-start only)")
    parser.add_argument("--blow-min-steps", type=int, default=50,
                        help="minimum steps before a residual blow-up can restore the best snapshot")
    parser.add_argument("--blow-factor", type=float, default=30.0,
                        help="blow-up when res > factor * best_res (and > 1.0)")
    parser.add_argument("--omega-h", type=float, default=0.003, help="initial film under-relaxation β (monotone bound 1/|λ|max ≈ 0.003)")
    parser.add_argument("--beta-max", type=float, default=2.0e-3, help="ceiling for the β search / adapt_beta growth; measured coupled-loop stability ~2e-3 (the linear bound 0.0061 limit-cycles through the nonlinear GW stiffness)")
    parser.add_argument("--beta-min", type=float, default=1.0e-4, help="floor for the film under-relaxation β")
    parser.add_argument("--h-step-max", type=float, default=0.5, help="trust region on the applied ΔH, in units of σ")
    parser.add_argument("--film-substeps", type=int, default=0, help="fixed-pf contact sub-iterations per outer (0 = legacy single step)")
    parser.add_argument("--film-sub-beta", type=float, default=2.0e-3, help="damping for the film sub-iterations")
    parser.add_argument("--omega-t", type=float, default=1.0, help="tangential under-relaxation on u_t; 1.0 injects κ_eq in one step (it is a fixed point independent of κ)")
    parser.add_argument("--angle-step-max", type=float, default=0.5, help="cap on |Δθ| per outer step in radians; must not clamp the injected κ_eq ≈ 0.17")
    parser.add_argument("--press-tol", type=float, default=1.0e-2, help="‖ΔΨ‖_∞ outer gate, as a fraction of the Dirichlet span (Ψ ~ O(1))")
    parser.add_argument("--qy-spread-tol", type=float, default=0.05, help="max (max q_Y - min q_Y)/|mean q_Y| allowed before another angle update")
    parser.add_argument("--qy-weight", type=float, default=0.0,
                        help="DEPRECATED and ignored: the qy loss was removed from pinn.py; kept only so old scripts do not crash")
    parser.add_argument("--full-film", action="store_true", help="solve the full-film equation (F=1, psi=phi, theta=1; He Fig. b)")
    parser.add_argument("--pde-weight", type=float, default=1.0, help="fixed weight on the (6xi)-normalised PDE loss; <=0 restores the old cube-root sum")
    parser.add_argument("--res-tol", type=float, default=None, help="override cfg.res_tol (use a tiny value to force a smoke pass to train)")
    parser.add_argument("--post-tilt-res-gate", type=float, default=None,
                        help="override cfg.post_tilt_res_gate (outer film/angle gate after the texture tilts)")
    parser.add_argument("--lr-start", type=float, default=None, help="override the Adam starting learning rate")
    parser.add_argument("--lr-end", type=float, default=None, help="override the Adam ending learning rate")
    parser.add_argument("--loss-balance", choices=["cube", "rom"], default=None,
                        help="cube = legacy L^(1/3) scaling; rom = phase-fixed magnitude balancing per Rom (2023) §4.4.4")
    parser.add_argument("--balance-w-min", type=float, default=1.0e-8)
    parser.add_argument("--balance-w-max", type=float, default=1.0e8)
    parser.add_argument("--balance-floor-ratio", type=float, default=1.0e-6)
    parser.add_argument("--adaptive-colloc", action="store_true", default=False,
                        help="Rom (2023) phase-wise collocation refinement around high p / high |grad theta|")
    parser.add_argument("--colloc-c-p", type=float, default=0.9)
    parser.add_argument("--colloc-c-grad", type=float, default=0.01)
    parser.add_argument("--colloc-max-rounds", type=int, default=2)
    parser.add_argument("--colloc-max-points", type=int, default=60000)
    parser.add_argument("--colloc-min-steps", type=int, default=1000)
    parser.add_argument("--colloc-bl-frac", type=float, default=0.0,
                        help="extra collocation band fraction at Y=0 and Y=1 (0 = off)")
    parser.add_argument("--open-steps", type=int, default=None, help="steps in the post-tilt opening pass (default: cfg.open_steps=4000)")
    parser.add_argument("--textured", action="store_true", help="use the 2-D textured flow-field branch (h + groove)")
    parser.add_argument("--texture-depth-um", type=float, default=0.8)
    parser.add_argument("--texture-duty", type=float, default=0.3)
    parser.add_argument("--texture-edge", type=float, default=0.04)
    parser.add_argument("--jfo-base", action="store_true", help="anchor the field on the clamped full-film JFO base at startup")
    parser.add_argument("--texture-ramp", action="store_true", help="ramp the groove depth 0 -> --texture-depth-um over the first outers")
    parser.add_argument("--texture-ramp-outers", type=int, default=10)
    parser.add_argument("--texture-ramp-hold", type=int, default=2, help="outers to hold depth=0 before ramping")
    parser.add_argument("--hold-film", action="store_true", help="hold h/mu (fluid-only convergence test)")
    parser.add_argument("--mu-relax", type=float, default=0.5, help="under-relaxation ω_μ in μ ← (1-ω)μ + ω·μ_target(T)")
    parser.add_argument("--mu-min", type=float, default=5.0e-3, help="floor for the temperature-dependent viscosity")
    parser.add_argument("--mu-tol", type=float, default=1.0e-3, help="|μ_target − μ| stop tolerance for the thermal-viscosity loop")
    parser.add_argument("--thermal-max", type=int, default=8, help="max heat → re-solve cycles before stopping with the current state")
    parser.add_argument("--out-dir", type=str, default="", help="override the output directory (default: <project>/outputs)")
    parser.add_argument("--heat-length", type=float, default=None, help="override L_h in metres; default is 0.230 m (230 mm)")
    parser.add_argument("--psc", type=str, default="")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--fluid-mode", choices=["pinn", "pinn-front"], default="pinn",
                        help="pinn = original F-Phi; pinn-front = continuous front-ansatz (cavity)")
    parser.add_argument("--init-weights", type=str, default="",
                        help="state_dict to initialise the PINN (e.g. outputs/pinn_continuation_fields_stage1.pt)")
    parser.add_argument("--init-state", type=str, default="",
                        help="npz with h/angle/(kappa/ut) to start from (e.g. outputs/coupled_ref_fields.npz)")
    parser.add_argument("--mu-beta", type=float, default=None, help="viscosity-temperature coefficient; 0 = isothermal (mu stays at --init-mu)")
    parser.add_argument("--init-mu", type=float, default=None,
                        help="override the mu read from --init-state (the baseline npz stored the terminal target mu)")
    parser.add_argument("--init-psi", type=str, default="",
                        help="npy/txt file with a 1-D X-uniform pressure profile used as a warm-start base")
    parser.add_argument("--freeze-angle", dest="freeze_angle", action="store_true", default=False,
                        help="diagnostic He baseline: kappa=0, angle=90 deg, no tangential feedback")
    parser.add_argument("--kappa-uniform", type=float, default=None,
                        help="fixed He-level tilt: constant kappa=du_t/dy, angle=90-arctan(kappa), no feedback")
    parser.add_argument("--front-flooded", dest="front_flooded", action="store_true", default=False,
                        help="diagnostic He baseline: reset the front heads to a nearly full film (C~0)")
    parser.add_argument("--normal-scale", type=float, default=2.0,
                        help="calibration of the normal influence matrix (He S6 log coefficient is 2x ours)")
    parser.add_argument("--tangential-scale", type=float, default=2.47,
                        help="calibration of the tangential influence matrix (He S7 ratio is pi^2 G/E* ~ 2.47)")
    parser.add_argument("--strict-residual-tol-mm", type=float, default=None,
                        help="optional stricter threshold on the unrelaxed C(pf+pasp-psc) residual, in mm; NOT He's h_def")
    parser.add_argument("--hdef-tol-mm", type=float, default=0.01,
                        help="He step (3) normal-deformation convergence: h_def <= 0.01 mm")
    parser.add_argument("--h-c", type=float, default=200.0, help="He S10 heat transfer coefficient for the lubricant, W/(m^2*K)")
    parser.add_argument("--eta", type=float, default=None,
                        help="override cfg.eta (asperity density, 1/m^2)")
    parser.add_argument("--temp-tol-c", type=float, default=1.0,
                        help="He step (4) temperature convergence: dT <= 1 C")
    parser.add_argument("--strict-stop", action="store_true", default=False,
                        help="require press/dh/applied/|dmu| as well as the He h_def/dT criteria")
    parser.add_argument("--front-y1", type=float, default=0.20)
    parser.add_argument("--front-y2", type=float, default=0.88)
    parser.add_argument("--front-w", type=float, default=0.05)
    parser.add_argument("--front-stop-res", type=float, default=1.0e-2,
                        help="residual gate for pinn-front (the front field sits near 9e-3)")
    parser.add_argument("--film-stop-tol", type=float, default=0.5,
                        help="relaxed unrelaxed-ΔH stop tolerance (compliance-kernel dominated)")
    parser.add_argument("--applied-tol", type=float, default=2.0e-3,
                        help="applied β·ΔH stop tolerance; load + applied step is the real convergence test")
    parser.add_argument("--kappa-tol", type=float, default=0.05,
                        help="kappa error threshold to apply an angle update (lower = continuous evolution)")
    parser.add_argument("--kappa-mode", choices=["local", "effective"], default="local",
                        help="local = pointwise du_t/dy; effective = contact-averaged slope (He u_t figure)")
    parser.add_argument("--kappa-smooth", type=int, default=0,
                        help="moving-average window (odd) applied to local kappa; 0/1 = off")
    parser.add_argument("--kappa-max", type=float, default=0.0,
                        help="clip |kappa| to this value after smoothing; 0 = off")
    parser.add_argument("--front-pass-res", type=float, default=2.0e-3,
                        help="pass-level early-stop for pinn-front (outer gate is --front-stop-res)")
    parser.add_argument("--dh-tol", type=float, default=0.05,
                        help="max|H_n - H_{n-window}| for the convergence test")
    parser.add_argument("--dh-window", type=int, default=5)
    parser.add_argument("--update-angle-every", dest="update_angle_every", action="store_true", default=True)
    parser.add_argument("--no-update-angle-every", dest="update_angle_every", action="store_false")
    args = parser.parse_args()
    solve(build_config(args), device=args.device)


if __name__ == "__main__":
    main()
