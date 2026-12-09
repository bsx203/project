"""2-D cavitating Reynolds reference with a DISCRETE axial texture.

The homogenised model (ref2d.py) has no physical x scale: every coefficient
depends on Y alone, so a smooth circumferential perturbation is damped by
Kxx d^2/dX^2 and the only surviving 2-D mode is the grid-scale Nyquist mode
(the central-difference Couette term is blind to it).  That is why the X-mean
cavity band is not a 1-D solution (residual ~13.8) and the PINN cannot hold it.

This file adds the missing x scale: one rectangular axial groove per
circumferential period Lx, depth d, duty ratio f, centred at X = 0.5 and
smoothed over `edge`.  The gap becomes

    H(x, y) = H_nominal(y) + (d/sigma) * groove(x)

and all Patir-Cheng / flow-factor coefficients are evaluated on this local H,
so Kxx, Kyy, Kxy, H_T, phi_scx and phi_scy become 2-D.  The operator uses the
full product-rule expansion for 2-D coefficients:

    L Psi = Kxx Psi_xx + Kyy K^2 Psi_yy + 2 Kxy K Psi_xy
            + (Kxx_x + K Kxy_y) Psi_x
            + (K^2 Kyy_y + K Kxy_x) Psi_y

    L Psi = 6 xi d(rho H_T)/dX + 6 xi F (d phi_scx/dX + K d phi_scy/dY)

with the same F-Phi softplus closure and BCs (Psi=1.0 at Y=0, 1.1 at Y=1,
X periodic).  Defaults: d = 2 um, duty = 0.3, edge = 0.02 (placeholder values).

Run:
    python ref2d_tex.py --nx 128 --eps 0.02 --depth 2 --duty 0.3
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu

from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from params import Config
from physics import average_gap, fluid_gap, rotate_flow

FIELDS = HERE / "outputs" / "full_workflow_pos" / "step1_fields.npz"
OUT_NPZ = HERE / "outputs" / "ref2d_tex_fields.npz"
OUT_MEAN = HERE / "outputs" / "ref2d_tex_mean.npz"
OUT_PNG = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/figures/ref2d_tex.png"


def softplus(z):
    return np.logaddexp(0.0, z)


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def groove_profile(X, duty: float, edge: float):
    """One smooth rectangular groove centred at X=0.5, width `duty`."""
    x1 = 0.5 - 0.5 * duty
    x2 = 0.5 + 0.5 * duty
    return 0.5 * (np.tanh((X - x1) / edge) - np.tanh((X - x2) / edge))


def build_coefficients_tex(cfg: Config, depth_sigma: float, duty: float, edge: float):
    d = np.load(FIELDS)
    y = d["y"]
    h_nom = d["h"]
    angle = d["angle"]
    Y = (y - y[0]) / (y[-1] - y[0])
    ny = len(Y)
    X = None  # filled by caller grid
    return Y, h_nom, angle


def build_fields(cfg: Config, nx: int, depth_sigma: float, duty: float, edge: float,
                 h_in=None, angle_in=None):
    if h_in is None:
        d = np.load(FIELDS)
        y = d["y"]
        h_nom = d["h"]
        angle = d["angle"]
    else:
        h_nom = np.asarray(h_in, dtype=float).reshape(-1)
        angle = np.asarray(angle_in, dtype=float).reshape(-1)
        y = np.linspace(0.0, cfg.length_y, len(h_nom))
    Y = (y - y[0]) / (y[-1] - y[0])
    X = np.arange(nx) / nx
    ny = len(Y)

    gro = groove_profile(X, duty, edge)
    H = h_nom[:, None] + depth_sigma * gro[None, :]          # (ny, nx), nominal H
    h_fl = fluid_gap(H, cfg)
    ang2 = np.broadcast_to(angle[:, None], H.shape)
    fac = rotate_flow(h_fl, angle=ang2, gamma=cfg.gamma, sigma1=cfg.sigma1, sigma2=cfg.sigma2)
    K = cfg.aspect
    h3 = h_fl ** 3
    Kxx = fac["phi_xx"] * h3
    Kyy = fac["phi_yy"] * h3
    Kxy = fac["phi_xy"] * h3
    H_T = np.maximum(average_gap(H), 0.0)

    dKxx_dx = np.gradient(Kxx, X, axis=1)
    dKyy_dy = np.gradient(Kyy, Y, axis=0)
    dKxy_dx = np.gradient(Kxy, X, axis=1)
    dKxy_dy = np.gradient(Kxy, Y, axis=0)
    dphi_scx_dx = np.gradient(fac["phi_scx"], X, axis=1)
    dphi_scy_dy = np.gradient(fac["phi_scy"], Y, axis=0)

    return {
        "X": X, "Y": Y, "H": H, "angle": angle, "K": K,
        "Kxx": Kxx, "Kyy": Kyy, "Kxy": Kxy,
        "dKxx_dx": dKxx_dx, "dKyy_dy": dKyy_dy,
        "dKxy_dx": dKxy_dx, "dKxy_dy": dKxy_dy,
        "H_T": H_T, "phi_scx": fac["phi_scx"], "phi_scy": fac["phi_scy"],
        "dphi_scx_dx": dphi_scx_dx, "dphi_scy_dy": dphi_scy_dy,
        "xi6": 6.0 * cfg.xi(cfg.mu_ref), "groove": gro,
    }


def build_operator(coef, ny: int, nx: int):
    """Sparse 9-point operator for 2-D coefficients, periodic in X."""
    K = coef["K"]
    Kxx, Kyy, Kxy = coef["Kxx"], coef["Kyy"], coef["Kxy"]
    dKxx_dx, dKyy_dy = coef["dKxx_dx"], coef["dKyy_dy"]
    dKxy_dx, dKxy_dy = coef["dKxy_dx"], coef["dKxy_dy"]
    dy = 1.0 / (ny - 1)
    dx = 1.0 / nx
    n = ny * nx
    L = lil_matrix((n, n), dtype=np.float64)

    for j in range(1, ny - 1):
        for i in range(nx):
            ax = Kxx[j, i] / dx ** 2
            ay = Kyy[j, i] * K ** 2 / dy ** 2
            cxy = Kxy[j, i] * K / (2.0 * dx * dy)
            bx = (dKxx_dx[j, i] + K * dKxy_dy[j, i]) / (2.0 * dx)
            by = (K ** 2 * dKyy_dy[j, i] + K * dKxy_dx[j, i]) / (2.0 * dy)
            row = j * nx + i
            ip, im = (i + 1) % nx, (i - 1) % nx
            L[row, row] += -2.0 * ax - 2.0 * ay
            L[row, j * nx + ip] += ax + bx
            L[row, j * nx + im] += ax - bx
            L[row, (j + 1) * nx + i] += ay + by
            L[row, (j - 1) * nx + i] += ay - by
            L[row, (j + 1) * nx + ip] += cxy
            L[row, (j + 1) * nx + im] -= cxy
            L[row, (j - 1) * nx + ip] -= cxy
            L[row, (j - 1) * nx + im] += cxy

    for i in range(nx):
        L[i, i] = 1.0
        L[(ny - 1) * nx + i, (ny - 1) * nx + i] = 1.0
    return L.tocsc()


def build_couette_dx(ny: int, nx: int):
    n = ny * nx
    dx = 1.0 / nx
    D = lil_matrix((n, n), dtype=np.float64)
    for j in range(ny):
        for i in range(nx):
            row = j * nx + i
            D[row, j * nx + (i + 1) % nx] += 1.0 / (2.0 * dx)
            D[row, j * nx + (i - 1) % nx] -= 1.0 / (2.0 * dx)
    return D.tocsr()


def make_pde(coef, L, dx_op, cfg: Config, ny: int, nx: int, eps: float):
    from scipy.sparse import diags

    n = ny * nx
    K = coef["K"]
    H_T = coef["H_T"]
    H_T_flat = H_T.ravel()
    shear2 = coef["dphi_scx_dx"] + K * coef["dphi_scy_dy"]
    shear_flat = shear2.ravel()

    def fields(phi_arr):
        p = np.maximum(phi_arr, -1.0)
        psi = eps * softplus(p / eps)
        theta = 1.0 - eps * softplus(-p / eps)
        F = sigmoid(p / eps)
        rho = 1.0 + (1.0 - F) * p
        return psi, theta, F, rho, p

    def residual_raw(phi_arr, xi6, mix: float = 1.0):
        phi2 = phi_arr.reshape(ny, nx)
        psi, theta, F, rho, _ = fields(phi2)
        Lpsi = L.dot(psi.ravel()).reshape(ny, nx)
        # He S1: the Couette term is 6ξ ∂(ρ H_T)/∂X, not 6ξ H_T ∂ρ/∂X.
        # H_T is 2-D here (the groove makes it vary in X), so dropping the
        # ρ ∂H_T/∂X part makes the discrete equation non-conservative and
        # Q0 != Q1 (measured mass_rel = 1.44 on the old 100-outer field).
        # `mix` is a homotopy from the old node-centred form (mix=0, the form
        # the 100-outer field solved) to the conservative finite-volume face
        # flux (mix=1). Starting from the old field, ramp mix 0 -> 1 instead
        # of switching the term in as a step; the direct mix=1 Newton fails.
        drho_dx = (np.roll(rho, -1, axis=1) - np.roll(rho, 1, axis=1)) * (0.5 * nx)
        old = H_T * drho_dx
        rho_face = 0.5 * (rho + np.roll(rho, -1, axis=1))
        HT_face = 0.5 * (H_T + np.roll(H_T, -1, axis=1))
        flux_face = HT_face * rho_face
        face = (flux_face - np.roll(flux_face, 1, axis=1)) * nx
        dcouette_dx = (1.0 - mix) * old + mix * face
        rhs = xi6 * dcouette_dx + xi6 * F * shear2
        res = Lpsi - rhs
        res[0, :] = psi[0, :] - cfg.phi_oil
        res[-1, :] = psi[-1, :] - cfg.phi_mud
        return res.ravel()

    def jacobian(phi_arr, xi6, mix: float = 1.0):
        from scipy.sparse import coo_matrix

        phi2 = np.maximum(phi_arr.reshape(ny, nx), -1.0)
        F = sigmoid(phi2 / eps)
        Fp = F * (1.0 - F) / eps
        drho = ((1.0 - F) - phi2 * Fp).ravel()
        J = (L @ diags(F.ravel(), 0, shape=(n, n))).tocsr()
        # Old node-centred Jacobian: H_T * d(drho)/dx.
        oldD = diags(H_T_flat, 0) @ dx_op @ diags(drho, 0)
        # Conservative face-flux Jacobian:
        #   dcouette_i = nx (F_{i+1/2} - F_{i-1/2}),  F_{i+1/2}=H_T,face*ρ_face
        #   ∂/∂ρ_i:     nx*0.5*(H_T,face_i - H_T,face_{i-1})
        #   ∂/∂ρ_{i+1}: nx*0.5* H_T,face_i
        #   ∂/∂ρ_{i-1}: -nx*0.5* H_T,face_{i-1}
        HT_face = 0.5 * (H_T + np.roll(H_T, -1, axis=1))
        drho2 = drho.reshape(ny, nx)
        rows = np.arange(n).reshape(ny, nx)
        diag_v = (0.5 * nx * (HT_face - np.roll(HT_face, 1, axis=1)) * drho2).ravel()
        next_v = (0.5 * nx * HT_face * np.roll(drho2, -1, axis=1)).ravel()
        prev_v = (-0.5 * nx * np.roll(HT_face, 1, axis=1) * np.roll(drho2, 1, axis=1)).ravel()
        rr = rows.ravel()
        faceD = coo_matrix(
            (np.concatenate([diag_v, next_v, prev_v]),
             (np.concatenate([rr, rr, rr]),
              np.concatenate([rr, np.roll(rows, -1, axis=1).ravel(),
                              np.roll(rows, 1, axis=1).ravel()]))),
            shape=(n, n),
        ).tocsr()
        D = (1.0 - mix) * oldD + mix * faceD
        J = J - xi6 * D
        J = J - xi6 * diags(shear_flat * Fp.ravel(), 0)
        J = J.tolil()
        for i in range(nx):
            J[i, :] = 0.0
            J[i, i] = 1.0
            J[(ny - 1) * nx + i, :] = 0.0
            J[(ny - 1) * nx + i, (ny - 1) * nx + i] = 1.0
        return J.tocsc()

    return residual_raw, jacobian, fields


def diagnostics(phi, coef, cfg: Config, nx: int, eps: float):
    from scipy.sparse import diags

    Y = coef["Y"]
    X = coef["X"]
    K = coef["K"]
    Kyy, Kxy = coef["Kyy"], coef["Kxy"]
    xi6 = coef["xi6"]
    ny = len(Y)
    dx = 1.0 / nx
    phi = np.maximum(phi, -1.0)
    psi = eps * softplus(phi / eps)
    theta = 1.0 - eps * softplus(-phi / eps)
    F = sigmoid(phi / eps)
    dpsi_dy = np.gradient(psi, Y, axis=0)
    dpsi_dx = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2.0 * dx)
    qy = -(Kyy * K * dpsi_dy + Kxy * dpsi_dx) + xi6 * F * coef["phi_scy"]
    Q0 = np.trapz(qy[0, :], X)
    Q1 = np.trapz(qy[-1, :], X)
    mass = abs(Q1 - Q0) / max(abs(Q0), abs(Q1), 1e-30)
    pf = psi.mean(axis=1) * cfg.delta_p + cfg.p_cav
    return {
        "psi": psi, "theta": theta, "F": F, "phi": phi, "pf": pf,
        "cav_deficit": float(1.0 - theta.mean()),
        "cav_frac_50": float((theta < 0.5).mean()),
        "theta_min": float(theta.min()), "theta_max": float(theta.max()),
        "bc0": float(np.max(np.abs(psi[0, :] - cfg.phi_oil))),
        "bc1": float(np.max(np.abs(psi[-1, :] - cfg.phi_mud))),
        "Q0": float(Q0), "Q1": float(Q1), "mass_rel": float(mass),
        "pf_min": float(pf.min()), "pf_max": float(pf.max()),
        "xstd_theta": float(theta.std(axis=1).mean()),
        "xstd_psi": float(psi.std(axis=1).mean()),
    }


def solve(nx: int, eps: float, depth_um: float, duty: float, edge: float,
          cfg: Config, max_newton: int, init_path: str | None = None,
          h_in=None, angle_in=None, mu: float | None = None, init_phi=None):
    from scipy.sparse import diags, eye

    depth_sigma = depth_um * 1.0e-6 / cfg.sigma
    coef = build_fields(cfg, nx, depth_sigma, duty, edge, h_in=h_in, angle_in=angle_in)
    ny = len(coef["Y"])
    n = ny * nx
    L = build_operator(coef, ny, nx)
    dx_op = build_couette_dx(ny, nx)
    Y = coef["Y"]
    X = coef["X"]
    lift = cfg.phi_oil + (cfg.phi_mud - cfg.phi_oil) * Y
    if init_phi is not None:
        phi = np.asarray(init_phi, dtype=float).reshape(ny, nx).copy()
    elif init_path:
        d0 = np.load(init_path)
        phi = np.asarray(d0["phi"], dtype=float)
        if phi.shape != (ny, nx):
            phi = np.interp(
                Y, np.linspace(0, 1, phi.shape[0]), phi.mean(axis=1)
            )[:, None] * np.ones((1, nx))
        print(f"[tex] warm start from {init_path}")
    else:
        phi = lift[:, None] + 0.15 * np.cos(2.0 * np.pi * X)[None, :]
    phi[0, :] = cfg.phi_oil
    phi[-1, :] = cfg.phi_mud

    th0 = 1.0 - eps * softplus(-np.maximum(phi, -1.0) / eps)
    print(f"[tex] ny={ny} nx={nx} eps={eps:g} depth={depth_um:g}um "
          f"(H+= {depth_sigma:g}) duty={duty:g} edge={edge:g}")
    print(f"[tex] seed cavity (theta<0.5) = {100.0 * float((th0 < 0.5).mean()):.1f}%")

    xi_base = 6.0 * cfg.xi(cfg.mu_ref if mu is None else mu)
    coef["xi6"] = xi_base
    if init_phi is not None or init_path:
        # The init solves the old node-centred Couette equation (mix=0).
        # Ramp the conservative correction in at full xi; switching it on as
        # a step makes the Newton diverge (tested at nx=32 and 64).
        stages = [(1.0, 0.0), (1.0, 0.25), (1.0, 0.5), (1.0, 0.75), (1.0, 1.0)]
    else:
        # Denser near the high-xi end where the old schedule stalled (0.5).
        xi_scales = list(np.concatenate([
            np.linspace(1.0e-3, 0.30, 12),
            np.linspace(0.31, 1.0, 70),
        ]))
        # Solve the old form first (it converges from the full-film seed),
        # then homotope the Couette term to the conservative face flux.
        # NOTE (2026-12-08): the old form (mix=0) has a convergence cliff near
        # xi~0.58*xi_base; denser xi steps only shift it and ramping mix in
        # early breaks it at xi~0.33.  Reaching the physical xi=1 needs a
        # Newton/continuation fix, not a schedule tweak.
        stages = [(s, 0.0) for s in xi_scales] + [
            (1.0, m) for m in (0.1, 0.25, 0.5, 0.75, 1.0)
        ]
    residual_raw, jacobian, fields = make_pde(coef, L, dx_op, cfg, ny, nx, eps)
    t0 = time.time()

    for s, mix in stages:
        xi6 = xi_base * s
        phi_f = phi.ravel()
        n_prev = np.linalg.norm(residual_raw(phi_f, xi6, mix)) / xi6
        ok = False
        for it in range(max_newton):
            R_raw = residual_raw(phi_f, xi6, mix)
            norm = np.linalg.norm(R_raw) / xi6
            if norm < 1.0e-4:
                ok = True
                break
            accepted = False
            reg = 1.0e-8 if it == 0 else 0.0
            for lp in range(6):
                try:
                    J = jacobian(phi_f, xi6, mix)
                    if reg > 0.0:
                        dscale = np.abs(J.diagonal()) + 1.0
                        J = J + reg * diags(dscale, 0, shape=(n, n), format="csc")
                    J = J + 1.0e-12 * eye(n, format="csc")
                    luJ = splu(J.tocsc())
                    dphi = -luJ.solve(R_raw)
                except Exception as exc:  # noqa: BLE001
                    print(f"[tex] scale={s:g} jacobian failed: {str(exc)[:90]}")
                    break
                alpha = 1.0
                for _ in range(16):
                    trial = np.maximum(phi_f + alpha * dphi, -1.0)
                    if np.linalg.norm(residual_raw(trial, xi6, mix) / xi6) < norm:
                        phi_f = trial
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    break
                reg = max(reg * 10.0, 1.0e-7)
            if not accepted:
                break
        n1 = np.linalg.norm(residual_raw(phi_f, xi6, mix)) / xi6
        phi = phi_f.reshape(ny, nx)
        th = 1.0 - eps * softplus(-np.maximum(phi, -1.0) / eps)
        print(f"[tex] scale={s:6.4f} mix={mix:4.2f}  |R| {n_prev:.3e} -> {n1:.3e}  "
              f"cav={100.0 * float((th < 0.5).mean()):5.1f}%  theta_min={th.min():+.3f}"
              + ("" if ok or n1 < 1.0e-4 else "  [not converged]"))

    diag = diagnostics(phi, coef, cfg, nx, eps)
    r = residual_raw(phi.ravel(), xi_base).reshape(ny, nx) / xi_base
    diag["res_max"] = float(np.max(np.abs(r)))
    diag["res_rms"] = float(np.sqrt(np.mean(r ** 2)))
    diag["seconds"] = time.time() - t0
    diag["X"] = X
    diag["Y"] = Y
    diag["phi"] = phi
    diag["coef"] = coef
    diag["eps"] = eps
    diag["nx"] = nx
    diag["depth_um"] = depth_um
    diag["duty"] = duty
    return diag, coef


def report(d):
    print(f"  solver time {d['seconds']:.1f}s")
    print(f"  BC: |Psi(0)-1|={d['bc0']:.2e}  |Psi(1)-1.1|={d['bc1']:.2e}")
    print(f"  residual: max|R|/(6xi)={d['res_max']:.3e}  rms={d['res_rms']:.3e}")
    print(f"  theta=[{d['theta_min']:.4f},{d['theta_max']:.4f}]  "
          f"cav(1-θ)={100*d['cav_deficit']:.2f}%  cav(θ<0.5)={100*d['cav_frac_50']:.2f}%")
    print(f"  mass: Q0={d['Q0']:.4e} Q1={d['Q1']:.4e} rel={d['mass_rel']:.3e}")
    print(f"  pf=[{d['pf_min']/1e6:.3f},{d['pf_max']/1e6:.3f}] MPa")
    print(f"  xstd: theta={d['xstd_theta']:.3e}  psi={d['xstd_psi']:.3e}")


def plot(d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, Y = d["X"], d["Y"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    im0 = ax[0, 0].imshow(d["psi"], origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap="viridis")
    ax[0, 0].set_title("Psi")
    ax[0, 0].set_xlabel("X (periodic)")
    ax[0, 0].set_ylabel("Y")
    fig.colorbar(im0, ax=ax[0, 0])
    im1 = ax[0, 1].imshow(d["theta"], origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap="cividis")
    ax[0, 1].set_title("theta")
    ax[0, 1].set_xlabel("X (periodic)")
    fig.colorbar(im1, ax=ax[0, 1])
    ax[1, 0].plot(Y, d["pf"] / 1e6, lw=2)
    ax[1, 0].set_title("axial mean p_f")
    ax[1, 0].set_xlabel("Y")
    ax[1, 0].set_ylabel("MPa")
    ax[1, 0].grid(alpha=0.3)
    for xf in (0.0, 0.25, 0.5, 0.75):
        i = int(xf * len(X)) % len(X)
        ax[1, 1].plot(Y, d["theta"][:, i], label=f"X={xf:.2f}")
    ax[1, 1].set_title("theta vs Y")
    ax[1, 1].set_xlabel("Y")
    ax[1, 1].legend(fontsize=7)
    ax[1, 1].grid(alpha=0.3)
    fig.suptitle(f"textured 2-D: d={d['depth_um']:g}um duty={d['duty']:g} eps={d['eps']:g} "
                 f"cav={100*d['cav_deficit']:.1f}%")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"[tex] wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--depth", type=float, default=2.0, help="groove depth in um")
    ap.add_argument("--duty", type=float, default=0.3)
    ap.add_argument("--edge", type=float, default=0.04)
    ap.add_argument("--max-newton", type=int, default=40)
    ap.add_argument("--init", type=str, default=None)
    ap.add_argument("--out", type=str, default=OUT_NPZ)
    ap.add_argument("--png", type=str, default=OUT_PNG)
    ap.add_argument("--eps-schedule", type=str, default="",
                    help="comma list, e.g. 0.1,0.03,0.01,0.003,0.001; each stage "
                         "warm-starts from the previous. Empty -> single --eps.")
    args = ap.parse_args()

    cfg = Config()
    eps_list = ([float(x) for x in args.eps_schedule.split(",")]
                if args.eps_schedule else [args.eps])
    phi = None
    for k, e in enumerate(eps_list):
        print(f"[tex] ===== stage {k + 1}/{len(eps_list)}  eps={e:g} =====")
        d, coef = solve(args.nx, e, args.depth, args.duty, args.edge,
                        cfg, args.max_newton,
                        init_path=(args.init if k == 0 else None),
                        init_phi=phi)
        report(d)
        phi = d["phi"]
    args.eps = eps_list[-1]
    np.savez(
        args.out,
        X=d["X"], Y=d["Y"], psi=d["psi"], theta=d["theta"], F=d["F"], phi=d["phi"],
        pf=d["pf"], res=d["res_max"], mass_rel=d["mass_rel"], eps=args.eps, nx=args.nx,
        depth_um=args.depth, duty=args.duty, H=d["coef"]["H"], groove=d["coef"]["groove"],
    )
    print(f"[tex] wrote {args.out}")
    # X-mean for the PINN warm start
    psi_m = d["psi"].mean(axis=1)[:, None] * np.ones((1, args.nx))
    th_m = d["theta"].mean(axis=1)[:, None] * np.ones((1, args.nx))
    np.savez(OUT_MEAN, X=d["X"], Y=d["Y"], psi=psi_m, theta=th_m,
             phi=psi_m + th_m - 1.0, eps=args.eps)
    print(f"[tex] wrote {OUT_MEAN}")
    try:
        plot(d, args.png)
    except Exception as exc:  # noqa: BLE001
        print(f"[tex] plot skipped: {exc}")


if __name__ == "__main__":
    main()
