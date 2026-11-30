"""2-D (X-periodic, Y-Dirichlet) cavitating average-Reynolds reference solver.

Why this file exists
--------------------
The inner PINN in pinn.py is X-uniform by design: every flow-factor coefficient
depends on Y alone, so the X-uniform full-film solution is a solution and the
network collapsed onto it.  In the cavity, however, F = 0 and Psi = 0 give a
zero Y flux, and X-uniformity forces d(q_y)/dY = 0, hence the integration
constant C = 0 through the whole cavity.  A cavity is then absorbing: it can
never re-pressurise, so the outlet Dirichlet condition Psi(Y=1) = 1.1 cannot be
met.  The 1-D X-uniform JFO problem is therefore infeasible at a cavitating
state (marching C jumps at C=0: Psi(1)=0 -> 20.85).

This solver keeps the X direction and the Couette term d(rho H_T)/dX, which is
the only mass carrier through the cavity.  It is a *reference* for the PINN:
same coefficients, same F-Phi softplus closure, same BCs (document values
Psi = 1.0 at the oil side, 1.1 at the mud side), X periodic.

Discretisation
--------------
Node-centred, 9-point stencil for the expanded operator used by
pinn.residual (K = aspect = Lx/Ly):

    L Psi = Kxx Psi_xx + Kyy K^2 Psi_yy + Kyy' K^2 Psi_y
            + 2 Kxy K Psi_xy + Kxy' K Psi_x

    L Psi = 6 xi d(rho H_T)/dX + 6 xi F K dphi_scy/dY

with F = sigmoid(Phi/eps), Psi = eps softplus(Phi/eps),
theta = 1 - eps softplus(-Phi/eps), rho = 1 + (1-F) Phi.

The constant operator L is factorised once with SuperLU and used both as a
preconditioner for Jacobian-free Newton-Krylov and, if that stalls, for a
damped defect-correction fallback.  The single-stripe seed is the 1-D
full-film pressure (negative in the middle) plus a cos(2 pi X) perturbation;
the cos is what switches the X coupling on (without it d rho/dX = 0).
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import LinearOperator, splu

sys.path.insert(0, "/data/JSMCX04/BSX-PINN/pinn_step1")

from params import Config
from physics import average_gap, fluid_gap, rotate_flow

FIELDS = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/step1_fields.npz"
OUT_NPZ = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/ref2d_fields.npz"
OUT_PNG = "/data/JSMCX04/BSX-PINN/pinn_step1/outputs/figures/ref2d_psi_theta.png"


def softplus(z):
    return np.logaddexp(0.0, z)


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def build_coefficients(cfg: Config):
    """Same recipe as pinn._stack, but on a 1-D Y profile."""
    d = np.load(FIELDS)
    y = d["y"]
    h_nom = d["h"]
    angle = d["angle"]
    Y = (y - y[0]) / (y[-1] - y[0])
    h_fl = fluid_gap(h_nom, cfg)
    fac = rotate_flow(h_fl, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    K = cfg.aspect
    h3 = h_fl ** 3
    Kxx = fac["phi_xx"] * h3
    Kyy = fac["phi_yy"] * h3
    Kxy = fac["phi_xy"] * h3
    dKyy = np.gradient(Kyy, Y)
    dKxy = np.gradient(Kxy, Y)
    H_T = np.maximum(average_gap(h_nom), 0.0)
    dphi_scy = np.gradient(fac["phi_scy"], Y)
    return {
        "Y": Y,
        "h_nom": h_nom,
        "angle": angle,
        "K": K,
        "Kxx": Kxx,
        "Kyy": Kyy,
        "Kxy": Kxy,
        "dKyy": dKyy,
        "dKxy": dKxy,
        "H_T": H_T,
        "dphi_scy": dphi_scy,
        "xi6": 6.0 * cfg.xi(cfg.mu_ref),
    }


def build_operator(coef, ny: int, nx: int):
    """Sparse 9-point operator L, periodic in X, identity rows at Y = 0, 1."""
    Y = coef["Y"]
    K = coef["K"]
    Kxx, Kyy, Kxy = coef["Kxx"], coef["Kyy"], coef["Kxy"]
    dKyy, dKxy = coef["dKyy"], coef["dKxy"]
    dy = 1.0 / (ny - 1)
    dx = 1.0 / nx
    n = ny * nx
    L = lil_matrix((n, n), dtype=np.float64)

    for j in range(1, ny - 1):
        ax = Kxx[j] / dx ** 2
        ay = Kyy[j] * K ** 2 / dy ** 2
        bx = dKxy[j] * K / (2.0 * dx)
        by = dKyy[j] * K ** 2 / (2.0 * dy)
        cross = Kxy[j] * K / (2.0 * dx * dy)

        for i in range(nx):
            row = j * nx + i
            ip, im = (i + 1) % nx, (i - 1) % nx
            L[row, row] += -2.0 * ax - 2.0 * ay
            L[row, j * nx + ip] += ax + bx
            L[row, j * nx + im] += ax - bx
            L[row, (j + 1) * nx + i] += ay + by
            L[row, (j - 1) * nx + i] += ay - by
            L[row, (j + 1) * nx + ip] += cross
            L[row, (j + 1) * nx + im] -= cross
            L[row, (j - 1) * nx + ip] -= cross
            L[row, (j - 1) * nx + im] += cross

    for i in range(nx):
        L[i, i] = 1.0
        L[(ny - 1) * nx + i, (ny - 1) * nx + i] = 1.0

    return L.tocsc()


def seed_1d_fullfilm(coef, cfg: Config):
    """Full-film 1-D BVP (the unconstrained solution that dips negative)."""
    Y = coef["Y"]
    ny = len(Y)
    K = coef["K"]
    Kyy, dKyy = coef["Kyy"], coef["dKyy"]
    xi6 = coef["xi6"]
    dy = 1.0 / (ny - 1)
    A = np.zeros((ny, ny))
    b = np.zeros(ny)
    for j in range(1, ny - 1):
        A[j, j - 1] = Kyy[j] * K ** 2 / dy ** 2 - dKyy[j] * K ** 2 / (2.0 * dy)
        A[j, j] = -2.0 * Kyy[j] * K ** 2 / dy ** 2
        A[j, j + 1] = Kyy[j] * K ** 2 / dy ** 2 + dKyy[j] * K ** 2 / (2.0 * dy)
        b[j] = xi6 * K * coef["dphi_scy"][j]
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    b[0] = cfg.phi_oil
    b[-1] = cfg.phi_mud
    return np.linalg.solve(A, b)


def make_residual(coef, L, cfg: Config, ny: int, nx: int, eps: float):
    K = coef["K"]
    H_T = coef["H_T"]
    dphi_scy = coef["dphi_scy"]
    xi6 = coef["xi6"]
    dx = 1.0 / nx
    n = ny * nx

    def fields(phi):
        phi = np.maximum(phi, -1.0)
        psi = eps * softplus(phi / eps)
        theta = 1.0 - eps * softplus(-phi / eps)
        F = sigmoid(phi / eps)
        rho = 1.0 + (1.0 - F) * phi
        return psi, theta, F, rho

    def residual(x):
        phi = np.asarray(x, dtype=np.float64).reshape(ny, nx)
        psi, theta, F, rho = fields(phi)
        Lpsi = L.dot(psi.ravel()).reshape(ny, nx)
        drho_dx = (np.roll(rho, -1, axis=1) - np.roll(rho, 1, axis=1)) / (2.0 * dx)
        rhs = xi6 * H_T[:, None] * drho_dx + xi6 * F * (K * dphi_scy[:, None])
        res = Lpsi - rhs
        res[0, :] = psi[0, :] - cfg.phi_oil
        res[-1, :] = psi[-1, :] - cfg.phi_mud
        return res.ravel() / xi6

    return residual, fields


def diagnostics(phi, coef, cfg: Config, nx: int, eps: float):
    Y = coef["Y"]
    K = coef["K"]
    Kyy, Kxy = coef["Kyy"], coef["Kxy"]
    xi6 = coef["xi6"]
    ny = len(Y)
    dx = 1.0 / nx
    phi = np.maximum(phi, -1.0)
    psi = eps * softplus(phi / eps)
    theta = 1.0 - eps * softplus(-phi / eps)
    F = sigmoid(phi / eps)
    X = np.arange(nx) / nx

    dpsi_dy = np.gradient(psi, Y, axis=0)
    dpsi_dx = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2.0 * dx)
    qy = -(Kyy[:, None] * K * dpsi_dy + Kxy[:, None] * dpsi_dx) + xi6 * F * coef["dphi_scy"][:, None]
    Q0 = np.trapz(qy[0, :], X)
    Q1 = np.trapz(qy[-1, :], X)
    mass = abs(Q1 - Q0) / max(abs(Q0), abs(Q1), 1e-30)

    pf = psi.mean(axis=1) * cfg.delta_p + cfg.p_cav
    return {
        "psi": psi,
        "theta": theta,
        "F": F,
        "phi": phi,
        "pf": pf,
        "cav_deficit": float(1.0 - theta.mean()),
        "cav_frac_50": float((theta < 0.5).mean()),
        "theta_min": float(theta.min()),
        "theta_max": float(theta.max()),
        "bc0": float(np.max(np.abs(psi[0, :] - cfg.phi_oil))),
        "bc1": float(np.max(np.abs(psi[-1, :] - cfg.phi_mud))),
        "Q0": float(Q0),
        "Q1": float(Q1),
        "mass_rel": float(mass),
        "pf_min": float(pf.min()),
        "pf_max": float(pf.max()),
        "front_y": Y[np.argmax(theta < 0.5, axis=0)] if (theta < 0.5).any() else np.full(nx, np.nan),
    }


def build_couette_dx(ny: int, nx: int):
    """Sparse periodic central d/dX used by the Couette source."""
    from scipy.sparse import lil_matrix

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
    """Return (residual_raw(phi, xi6), jacobian(phi, xi6)) for the 2-D PDE."""
    from scipy.sparse import diags

    n = ny * nx
    H_T_flat = np.repeat(coef["H_T"], nx)
    dphi_flat = np.repeat(coef["dphi_scy"], nx)
    H_T = coef["H_T"]
    dphi = coef["dphi_scy"]
    K = coef["K"]

    def fields(phi_arr):
        p = np.maximum(phi_arr, -1.0)
        psi = eps * softplus(p / eps)
        theta = 1.0 - eps * softplus(-p / eps)
        F = sigmoid(p / eps)
        rho = 1.0 + (1.0 - F) * p
        return psi, theta, F, rho, p

    def residual_raw(phi_arr, xi6):
        phi2 = phi_arr.reshape(ny, nx)
        psi, theta, F, rho, _ = fields(phi2)
        Lpsi = L.dot(psi.ravel()).reshape(ny, nx)
        drho_dx = (np.roll(rho, -1, axis=1) - np.roll(rho, 1, axis=1)) / (2.0 / nx)
        rhs = xi6 * H_T[:, None] * drho_dx + xi6 * F * (K * dphi[:, None])
        res = Lpsi - rhs
        res[0, :] = psi[0, :] - cfg.phi_oil
        res[-1, :] = psi[-1, :] - cfg.phi_mud
        return res.ravel()

    def jacobian(phi_arr, xi6):
        phi2 = np.maximum(phi_arr.reshape(ny, nx), -1.0)
        F = sigmoid(phi2 / eps).ravel()
        Fp = F * (1.0 - F) / eps
        drho = (1.0 - F) - phi2.ravel() * Fp
        J = (L @ diags(F, 0, shape=(n, n))).tocsr()
        J = J - xi6 * (diags(H_T_flat, 0) @ dx_op @ diags(drho, 0))
        J = J - xi6 * diags(dphi_flat * Fp, 0)
        J = J.tolil()
        for i in range(nx):
            J[i, :] = 0.0
            J[i, i] = 1.0
            J[(ny - 1) * nx + i, :] = 0.0
            J[(ny - 1) * nx + i, (ny - 1) * nx + i] = 1.0
        return J.tocsc()

    return residual_raw, jacobian, fields


def solve(nx: int, eps: float, shift_pi: float, cfg: Config, max_newton: int, init_path: str | None = None):
    from scipy.sparse import diags, eye

    coef = build_coefficients(cfg)
    ny = len(coef["Y"])
    L = build_operator(coef, ny, nx)
    n = ny * nx
    dx_op = build_couette_dx(ny, nx)

    psi1d = seed_1d_fullfilm(coef, cfg)
    Y = coef["Y"]
    X = np.arange(nx) / nx
    lift = cfg.phi_oil + (cfg.phi_mud - cfg.phi_oil) * Y
    if init_path:
        d0 = np.load(init_path)
        phi = np.asarray(d0["phi"], dtype=float)
        if phi.shape != (ny, nx):
            raise ValueError(f"init phi shape {phi.shape} != {(ny, nx)}")
        print(f"[ref2d] warm start from {init_path}")
    else:
        phi = lift[:, None] + 0.15 * np.cos(2.0 * np.pi * X + shift_pi)[None, :]
    phi[0, :] = cfg.phi_oil
    phi[-1, :] = cfg.phi_mud

    theta0 = 1.0 - eps * softplus(-np.maximum(phi, -1.0) / eps)
    print(f"[ref2d] ny={ny} nx={nx} eps={eps:g} shift={shift_pi:g} rad")
    print(f"[ref2d] seed: psi1d full-film range [{psi1d.min():+.3f}, {psi1d.max():+.3f}], "
          f"seed cavity (theta<0.5) = {100.0 * float((theta0 < 0.5).mean()):.1f}%")

    xi_base = coef["xi6"]
    if init_path:
        scales = [1.0]
    else:
        scales = [1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 0.05, 0.08, 0.10, 0.15, 0.20,
                  0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
    t0 = time.time()
    used = "xi-continuation + sparse Newton"
    residual_raw, jacobian, fields = make_pde(coef, L, dx_op, cfg, ny, nx, eps)

    for s in scales:
        xi6 = xi_base * s
        phi_f = phi.ravel()
        n_prev = np.linalg.norm(residual_raw(phi_f, xi6)) / xi6
        ok = False
        for it in range(max_newton):
            R_raw = residual_raw(phi_f, xi6)
            norm = np.linalg.norm(R_raw) / xi6
            if norm < 1.0e-4:
                ok = True
                break
            accepted = False
            reg = 1.0e-8 if it == 0 else 0.0
            for lm in range(6):
                try:
                    J = jacobian(phi_f, xi6)
                    if reg > 0.0:
                        dscale = np.abs(J.diagonal()) + 1.0
                        J = J + reg * diags(dscale, 0, shape=(n, n), format="csc")
                    J = J + 1.0e-12 * eye(n, format="csc")
                    luJ = splu(J.tocsc())
                    dphi = -luJ.solve(R_raw)
                except Exception as exc:  # noqa: BLE001
                    print(f"[ref2d] scale={s:g} jacobian solve failed: {str(exc)[:100]}")
                    break
                alpha = 1.0
                for _ in range(16):
                    trial = np.maximum(phi_f + alpha * dphi, -1.0)
                    n_try = np.linalg.norm(residual_raw(trial, xi6) / xi6)
                    if n_try < norm:
                        phi_f = trial
                        accepted = True
                        break
                    alpha *= 0.5
                if accepted:
                    break
                reg = max(reg * 10.0, 1.0e-7)
            if not accepted:
                break
        R = residual_raw(phi_f, xi6) / xi6
        n1 = np.linalg.norm(R)
        phi = phi_f.reshape(ny, nx)
        th = 1.0 - eps * softplus(-np.maximum(phi, -1.0) / eps)
        print(f"[ref2d] scale={s:6.4f}  |R| {n_prev:.3e} -> {n1:.3e}  "
              f"cav={100.0 * float((th < 0.5).mean()):5.1f}%  theta_min={th.min():+.3f}"
              + ("" if ok or n1 < 1.0e-4 else "  [not converged]"))

    coef_f = dict(coef)
    coef_f["xi6"] = xi_base
    diag = diagnostics(phi, coef, cfg, nx, eps)
    r = residual_raw(phi.ravel(), xi_base).reshape(ny, nx) / xi_base
    diag["res_max"] = float(np.max(np.abs(r)))
    diag["res_rms"] = float(np.sqrt(np.mean(r ** 2)))
    diag["solver"] = used
    diag["seconds"] = time.time() - t0
    diag["X"] = X
    diag["Y"] = coef["Y"]
    diag["phi"] = phi
    return diag, coef


def report(tag: str, d):
    print(f"  [{tag}] solver={d['solver']}  {d['seconds']:.1f}s")
    print(f"  [{tag}] BC: |Psi(0)-1|={d['bc0']:.2e}  |Psi(1)-1.1|={d['bc1']:.2e}")
    print(f"  [{tag}] residual: max|R|/(6xi)={d['res_max']:.3e}  rms={d['res_rms']:.3e}")
    print(f"  [{tag}] theta=[{d['theta_min']:.4f},{d['theta_max']:.4f}]  "
          f"cav(1-theta mean)={100*d['cav_deficit']:.2f}%  cav(theta<0.5)={100*d['cav_frac_50']:.2f}%")
    print(f"  [{tag}] mass: Q0={d['Q0']:.4e} Q1={d['Q1']:.4e} rel={d['mass_rel']:.3e}")
    print(f"  [{tag}] pf=[{d['pf_min']/1e6:.3f},{d['pf_max']/1e6:.3f}] MPa")
    fr = d["front_y"]
    print(f"  [{tag}] cavity front y (first theta<0.5): "
          f"[{np.nanmin(fr):.3f},{np.nanmax(fr):.3f}]")


def plot(d, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, Y = d["X"], d["Y"]
    psi, theta = d["psi"], d["theta"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    im0 = ax[0, 0].imshow(psi, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap="viridis")
    ax[0, 0].set_title("Psi (dimensionless)")
    ax[0, 0].set_xlabel("X (periodic)")
    ax[0, 0].set_ylabel("Y (axial)")
    fig.colorbar(im0, ax=ax[0, 0])

    im1 = ax[0, 1].imshow(theta, origin="lower", extent=[0, 1, 0, 1], aspect="auto", cmap="cividis")
    ax[0, 1].set_title("theta (liquid fraction)")
    ax[0, 1].set_xlabel("X (periodic)")
    ax[0, 1].set_ylabel("Y (axial)")
    fig.colorbar(im1, ax=ax[0, 1])

    ax[1, 0].plot(Y, d["pf"] / 1e6, lw=2)
    ax[1, 0].set_title("axial mean p_f")
    ax[1, 0].set_xlabel("Y")
    ax[1, 0].set_ylabel("MPa")
    ax[1, 0].grid(alpha=0.3)

    for xfrac in (0.0, 0.25, 0.5, 0.75):
        i = int(xfrac * len(X)) % len(X)
        ax[1, 1].plot(Y, theta[:, i], label=f"X={xfrac:.2f}")
    ax[1, 1].set_title("theta vs Y at several X")
    ax[1, 1].set_xlabel("Y")
    ax[1, 1].set_ylabel("theta")
    ax[1, 1].legend(fontsize=7)
    ax[1, 1].grid(alpha=0.3)

    fig.suptitle(f"2-D cavitating reference: eps={d['eps']:g}, cav={100*d['cav_deficit']:.1f}%")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"[ref2d] wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--shift-pi", type=float, default=0.0, help="seed phase in radians")
    ap.add_argument("--max-newton", type=int, default=60)
    ap.add_argument("--init", type=str, default=None)
    ap.add_argument("--out", type=str, default=OUT_NPZ)
    ap.add_argument("--png", type=str, default=OUT_PNG)
    args = ap.parse_args()

    cfg = Config()
    d, coef = solve(args.nx, args.eps, args.shift_pi, cfg, args.max_newton, args.init)
    d["eps"] = args.eps
    d["nx"] = args.nx
    d["shift_pi"] = args.shift_pi
    report("main", d)
    np.savez(
        args.out,
        X=d["X"], Y=d["Y"], psi=d["psi"], theta=d["theta"], F=d["F"], phi=d["phi"],
        pf=d["pf"], res=d["res_max"], mass_rel=d["mass_rel"], eps=args.eps, nx=args.nx,
    )
    print(f"[ref2d] wrote {args.out}")
    try:
        plot(d, args.png)
    except Exception as exc:  # noqa: BLE001
        print(f"[ref2d] plot skipped: {exc}")


if __name__ == "__main__":
    main()
