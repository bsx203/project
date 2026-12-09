"""Deterministic pieces of the step-1 outer loop.

Flow factors follow Patir–Cheng as tabulated in the theory. Shear-stress
factors follow section 2.3.4 of the Reynolds derivation. With a smooth shaft,
φ_fs = −Φ_fs(lip), and the lip traction is the supplement (S3) expression
τ = (μU/h)(φ_f − Φ_fs,lip) + φ_fp (h/2) ∂p/∂x.

Two gaps are intentional and must stay separate:
- GW contact: nominal H, table down to −2 (interference). Raising that floor to
  the Patir–Cheng window would wipe p_asp above ~0.5 MPa and make load balance
  impossible against real Psc peaks.
- Reynolds / flow factors / shear / pumping: H_fl = fluid_gap(H) = a C1, bijective
  rational floor at h_min=0.75 (asymptote h_min − w, w = cfg.h_floor_width) so φ_x
  and φ_fp stay positive inside the fit. H ≥ h_min is passed through *exactly*.

This is one nominal H with one fluid-side regularisation, not two films. The GW
table is a different physical quantity (asperity contact from the nominal gap,
which may interfere at H < 0); the fluid side needs an effective gap because the
Patir–Cheng fits lose positivity below H ≈ 0.66. The floor used to be a hard
clip, which made the map non-injective: H ∈ [-1.16, 0.75] all collapsed onto
0.75, so 219 of 240 nodes carried *identical* coefficients and the fluid Jacobian
was identically flat there. The rational floor keeps the map injective (219
distinct H give 219 distinct H_fl) and C1 (no derivative jump across h_min).
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from params import Config


# Pressure-flow coefficients (C, r) for φ_x = 1 − C exp(−rH), γ ≤ 1.
_PHI_X_TRANSVERSE = {
    1.0 / 9.0: (1.48, 0.42),
    1.0 / 6.0: (1.38, 0.42),
    1.0 / 3.0: (1.18, 0.42),
    # Standard Patir–Cheng isotropic row.  The supplied theory doc's Table 1
    # prints (1.18, 0.42) for γ=1 too (a duplicate of the γ=1/3 row); this row
    # is NOT used by the current γ=1/3 model.  Change only with an explicit call.
    1.0: (0.90, 0.56),
}
# φ_x = 1 + C H^(−r), γ > 1.
_PHI_X_LONGITUDINAL = {
    3.0: (0.225, 1.5),
    6.0: (0.520, 1.5),
    9.0: (0.870, 1.5),
}
# Single-surface shear-flow coefficients: A1, α1, α2, α3, A2.
_PHI_SC = {
    1.0 / 9.0: (2.046, 1.12, 0.78, 0.03, 1.856),
    1.0 / 6.0: (1.962, 1.08, 0.77, 0.03, 1.754),
    1.0 / 3.0: (1.858, 1.01, 0.76, 0.03, 1.561),
    1.0: (1.899, 0.98, 0.92, 0.05, 1.126),
    3.0: (1.560, 0.85, 1.13, 0.08, 0.556),
    6.0: (1.290, 0.62, 1.09, 0.08, 0.388),
    9.0: (1.011, 0.54, 1.07, 0.08, 0.295),
}
# φ_fp = 1 − D exp(−s H).
_PHI_FP = {
    1.0 / 9.0: (1.51, 0.52),
    1.0 / 6.0: (1.51, 0.54),
    1.0 / 3.0: (1.47, 0.58),
    1.0: (1.40, 0.66),
    3.0: (0.98, 0.79),
    6.0: (0.97, 0.91),
    9.0: (0.73, 0.91),
}
# Φ_fs = A3 H^A4 exp(−A5 H + A6 H^2), 0.5 < H < 7.
_PHI_FS = {
    1.0 / 9.0: (14.1, 2.45, 2.30, 0.10),
    1.0 / 6.0: (13.4, 2.42, 2.30, 0.10),
    1.0 / 3.0: (12.3, 2.32, 2.30, 0.10),
    1.0: (11.1, 2.31, 2.38, 0.11),
    3.0: (9.8, 2.25, 2.80, 0.18),
    6.0: (10.1, 2.25, 2.90, 0.18),
    9.0: (8.7, 2.15, 2.97, 0.18),
}


def _nearest_gamma(gamma: float, table: dict) -> float:
    keys = np.array(list(table.keys()), dtype=float)
    return float(keys[np.argmin(np.abs(keys - gamma))])


def fluid_gap(h, cfg: Config) -> np.ndarray:
    """Effective fluid gap H_fl for Reynolds / Patir–Cheng, from the *nominal* H.

    H_fl(H) = H                                for H ≥ h_min   (exact)
            = h_min − w·u/(w + u),  u = h_min − H   otherwise

    A rational (Padé) floor, chosen over an exponential one because the slope
    w²/(w+u)² decays *algebraically*, so H_fl stays strictly increasing at every
    magnitude. An exponential floor saturates in float64 once
    (h_min−H)/w ≳ 36 — at w=0.05 that is H ≲ −1.05, i.e. inside this case's own
    range (H_min = −1.16), which silently reintroduced the very non-injectivity
    the floor exists to remove.

    Properties: strictly increasing (bijective), C1 at H = h_min (slope 1 on both
    sides, no kink for ∂φ/∂Y or ∂(φH³)/∂Y to trip over), and asymptote h_min − w
    = 0.700 at the default w = 0.05, which clears the φ_fp root 0.664.

    Never use this for GW contact pressure — pass the raw nominal H there, since
    contact must still distinguish interference (H < 0) from a positive gap.
    """
    h = np.asarray(h, dtype=float)
    floor = float(getattr(cfg, "h_min", 0.75))
    width = float(getattr(cfg, "h_floor_width", 0.05))
    ceiling = float(cfg.h_max)
    if width <= 0.0:
        # Hard clip fallback (kept for callers that disable the smoothing on purpose).
        return np.clip(h, floor, ceiling)
    if floor <= 0.0:
        return np.clip(h, floor, ceiling)
    deficit = np.maximum(floor - h, 0.0)
    rolled = floor - width * deficit / (width + deficit)
    return np.minimum(np.where(h >= floor, h, rolled), ceiling)


def phi_x(h, gamma: float) -> np.ndarray:
    """Patir–Cheng pressure flow factor along the sliding direction.

    Transverse fits (γ ≤ 1) are for H ≳ 0.5–0.75. Below H ≈ ln(C)/r the factor
    is negative. Callers must pass fluid_gap(H). A tiny positive floor is kept as
    a belt-and-suspenders guard if raw H ever slips through.
    """
    h = np.asarray(h, dtype=float)
    key = _nearest_gamma(gamma, _PHI_X_TRANSVERSE if gamma <= 1.0 else _PHI_X_LONGITUDINAL)
    if key <= 1.0:
        c, r = _PHI_X_TRANSVERSE[key]
        return np.maximum(1.0 - c * np.exp(-r * h), 1.0e-3)
    c, r = _PHI_X_LONGITUDINAL[key]
    return 1.0 + c * np.power(np.maximum(h, 1.0e-3), -r)


def phi_sc_single(h, gamma: float) -> np.ndarray:
    """Single-surface shear flow factor φ_sc(H, γ)."""
    h = np.asarray(h, dtype=float)
    a1, a1e, a2, a3, a2_large = _PHI_SC[_nearest_gamma(gamma, _PHI_SC)]
    small = a1 * np.power(np.maximum(h, 1.0e-6), a1e) * np.exp(-a2 * h + a3 * h ** 2)
    large = a2_large * np.exp(-0.25 * h)
    return np.where(h <= 5.0, small, large)


def average_gap(h) -> np.ndarray:
    """Gaussian average gap H_T / σ."""
    h = np.asarray(h, dtype=float)
    return 0.5 * h * (1.0 + erf_vec(h / np.sqrt(2.0))) + np.exp(-0.5 * h ** 2) / np.sqrt(2.0 * np.pi)


def erf_vec(x):
    import math
    x = np.asarray(x, dtype=float)
    # math.erf is scalar; np.vectorize is fine at N=240 and also works on grids.
    return np.vectorize(math.erf, otypes=[float])(x)




def ellipse_angle_gamma(kappa, lambda_x: float, lambda_y: float):
    """Principal axis and aspect ratio of the sheared correlation ellipse.

    F_s = [[1, kappa],[0,1]],  S0 = diag(lambda_x^2, lambda_y^2),
    S = F_s S0 F_s^T.  theta is the major-axis angle (the axial/long-
    correlation direction at kappa=0), gamma_e = sqrt(lambda_min/lambda_max).
    This is a shape-convection mapping: no flattening/curvature/height change.
    """
    k = np.asarray(kappa, dtype=float)
    lx2 = float(lambda_x) ** 2
    ly2 = float(lambda_y) ** 2
    Sxx = lx2 + k * k * ly2
    Syy = ly2
    Sxy = k * ly2
    theta = 0.5 * np.arctan2(2.0 * Sxy, Sxx - Syy)
    tr = Sxx + Syy
    disc = np.sqrt(((Sxx - Syy) / 2.0) ** 2 + Sxy ** 2)
    l1 = tr / 2.0 + disc
    l2 = tr / 2.0 - disc
    gamma_e = np.sqrt(np.maximum(l2, 1.0e-30) / np.maximum(l1, 1.0e-30))
    return theta, gamma_e


def rotate_flow(h, angle, gamma: float, sigma1: float, sigma2: float):
    """Tensor flow factors for a texture whose ridge lies at `angle` from +x.

    `angle` is the document's texture angle a: the angle between the texture main
    direction and the circumferential sliding direction x, so a0 = π/2 is the
    initial axial texture. γ = λx/λy is the Peklenik number of that initial axial
    texture, so γ < 1 already means transverse roughness and
    φ_xx = φ_x(H, γ) at a = π/2 (the initial state, whose natural frame the
    γ < 1 fits already live in). The rotation formulas of document §4 are then
    applied about the deviation dα = a − π/2; using the absolute a on top of a
    γ < 1 frame would turn the axial texture into a circumferential one.
    The shaft is smooth/rigid (σ1=0), so only the lip's single-surface
    φ_sc is used; no two-surface φ_s combination is applied.
    """
    h = np.asarray(h, dtype=float)
    dalpha = np.asarray(angle, dtype=float) - 0.5 * np.pi
    px = phi_x(h, gamma)
    py = phi_x(h, 1.0 / gamma)
    c2 = np.cos(dalpha) ** 2
    s2 = np.sin(dalpha) ** 2
    sc = np.sin(dalpha) * np.cos(dalpha)
    phi_xx = c2 * px + s2 * py
    phi_yy = s2 * px + c2 * py
    phi_xy = sc * (px - py)
    # SINGLE rough surface: the shaft is smooth/rigid (σ1=0); only the lip's
    # single-surface φ_sc is needed.  He S1 uses φ_scx/φ_scy directly.  The
    # two-surface combination φ_s = Vr1 φ1 − Vr2 φ2 does NOT apply here; the
    # old sign = vr1−vr2 = −1 added an unjustified minus to the single-surface
    # factor and made φ_scy, q_Y and Q negative.
    scx = phi_sc_single(h, gamma)          # (φ_sc)_{a=90}, single surface
    scy = phi_sc_single(h, 1.0 / gamma)    # (φ_sc)_{a=0}, single surface
    phi_scx = c2 * scx + s2 * scy
    # Document/Lo rotation formula:
    #   φ_scy = sin a cos a [(φ_sc)_{a=90} − (φ_sc)_{a=0}]
    # With sc = sin(dα)cos(dα) = −sin a cos a, the code form is sc*(scy−scx).
    # At κ>0 this is positive, so q_Y and He S2's reverse-pumping Q are positive.
    phi_scy = sc * (scy - scx)
    return {
        "phi_xx": phi_xx,
        "phi_yy": phi_yy,
        "phi_xy": phi_xy,
        "phi_yx": phi_xy,
        "phi_scx": phi_scx,
        "phi_scy": phi_scy,
    }


def phi_f(h, eps_over_sigma: float = 0.01) -> np.ndarray:
    """Patir–Cheng shear-stress factor φ_f. ε = σ/100."""
    h = np.asarray(h, dtype=float)
    z = h / 3.0
    eps_star = eps_over_sigma / 3.0
    out = np.empty(np.shape(h), dtype=float)
    low = np.broadcast_to(h <= 3.0, out.shape)
    zl = np.clip(z[low], 0.0, 1.0 - 1.0e-10)
    poly = -55.0 + zl * (132.0 + zl * (345.0 + zl * (-160.0 + zl * (-405.0 + zl * (60.0 + 147.0 * zl)))))
    out[low] = (35.0 / 32.0) * zl * ((1.0 - zl ** 2) ** 3 * np.log((zl + 1.0) / eps_star) + poly / 60.0)
    zh = np.maximum(z[~low], 1.0 + 1.0e-10)
    poly_h = (zh / 15.0) * (66.0 + zh ** 2 * (30.0 * zh ** 2 - 80.0))
    out[~low] = (35.0 / 32.0) * zh * ((1.0 - zh ** 2) ** 3 * np.log((zh + 1.0) / (zh - 1.0)) + poly_h)
    return out


def phi_fp(h, gamma: float) -> np.ndarray:
    """Pressure-flow shear-stress factor. Zero near H≈0.66 for γ=1/3; floor guards sign."""
    h = np.asarray(h, dtype=float)
    d, s = _PHI_FP[_nearest_gamma(gamma, _PHI_FP)]
    return np.maximum(1.0 - d * np.exp(-s * h), 1.0e-3)


def phi_fs_single(h, gamma: float) -> np.ndarray:
    h = np.asarray(h, dtype=float)
    a3, a4, a5, a6 = _PHI_FS[_nearest_gamma(gamma, _PHI_FS)]
    raw = a3 * np.power(np.maximum(h, 1.0e-6), a4) * np.exp(-a5 * h + a6 * h ** 2)
    return np.where(h >= 7.0, 0.0, raw)


def greenwood_integral(h: float) -> float:
    """∫_H^∞ (z−H)^{3/2} exp(−z²/2) dz, without the Gaussian prefactor."""
    h = float(h)

    def integrand(z):
        return (z - h) ** 1.5 * np.exp(-0.5 * z * z)

    upper = max(h + 12.0, 12.0)
    val, _ = quad(integrand, h, upper, epsabs=1.0e-6, limit=200)
    return val


class GreenwoodWilliamson:
    """Statistical asperity contact. Nominal H may be negative (interference).

    The table must stay open down to about −2 so p_asp can reach several MPa.
    Never raise this floor to the Patir–Cheng window (~0.75): that would kill
    contact pressure above ~0.5 MPa and break load balance against real Psc.
    """

    def __init__(self, cfg: Config, h_grid: np.ndarray | None = None):
        self.cfg = cfg
        self.h_grid = np.linspace(-2.0, 12.0, 281) if h_grid is None else np.asarray(h_grid, dtype=float)
        bare = np.array([greenwood_integral(h) for h in self.h_grid])
        pref = (
            (4.0 / 3.0)
            * cfg.young_star
            * cfg.eta
            * np.sqrt(cfg.asperity_radius)
            * cfg.sigma ** 1.5
            / np.sqrt(2.0 * np.pi)
        )
        self.pressure = pref * bare  # Pa, decreasing in H
        self.pressure_max = float(self.pressure[0])

    def pressure_of(self, h) -> np.ndarray:
        h = np.clip(np.asarray(h, dtype=float), self.h_grid[0], self.h_grid[-1])
        return np.interp(h, self.h_grid, self.pressure)

    def gap_of(self, pressure_pa) -> np.ndarray:
        """Invert p_asp(H). Pressures above the table are pinned at H_min."""
        target = np.asarray(pressure_pa, dtype=float)
        # self.pressure decreases with H. Enforce that before reversing.
        decreasing = np.minimum.accumulate(self.pressure)
        return np.interp(target, decreasing[::-1], self.h_grid[::-1])


def initial_gap(cfg: Config, psc: np.ndarray, y: np.ndarray, gw: GreenwoodWilliamson) -> np.ndarray:
    """Section 7.1 (11): linear fluid pressure, then invert the asperity load."""
    frac = (y - y[0]) / (y[-1] - y[0])
    p_fluid = cfg.p_oil + (cfg.p_mud - cfg.p_oil) * frac
    p_min = np.maximum(psc, 0.0) / 10000.0
    p_asp = np.maximum(psc - p_fluid, p_min)
    return gw.gap_of(p_asp)


def _primitive_T(t: np.ndarray, order: int, length: float) -> np.ndarray:
    """T_n(t) = t^(n+1)/(n+1) ln(|t|/L) − t^(n+1)/(n+1)^2, continued to 0 at t=0.

    These are the three antiderivatives of ln(|t|/L) times t^0, t^1, t^2 used by
    the quadratic-influence integrals (theory.txt section 5.2 item 14). The log
    singularity at t = 0 is integrable, so T_n(0) is taken as its limit and
    log(0) is never evaluated.
    """
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    nz = t != 0.0
    if not nz.any():
        return out
    tn = t[nz]
    power = order + 1
    out[nz] = tn ** power / power * np.log(np.abs(tn) / length) - tn ** power / (power * power)
    return out


def log_influence(y: np.ndarray, prefactor: float) -> np.ndarray:
    """u = C q, with u(y) = prefactor ∫ −ln(|y−s|/L) q(s) ds.

    Discretisation follows the theory note: adjacent node pairs form three-node
    subintervals (y1,y2,y3), (y3,y4,y5), … which share endpoints, the pressure
    residual is interpolated on each by a quadratic Lagrange polynomial, and the
    half-space kernel is integrated analytically against those shape functions.
    Each subinterval contributes to the three columns of its own nodes, and all
    contributions accumulate into one global matrix.

    Odd n is required. For even n the leftover trailing interval needs a
    one-sided patch (theory.txt item 16) that breaks the mirror symmetry of a
    symmetric domain, so Config rejects even n_y.

    The kernel is positive inside the contact, so a positive pressure opens the gap.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if n % 2 == 0:
        raise ValueError(f"quadratic compliance assembly needs odd n, got {n}")
    length = y[-1] - y[0]
    matrix = np.zeros((n, n), dtype=float)

    # Subinterval k spans (y[2k], y[2k+1], y[2k+2]) and is integrated over
    # [y[2k], y[2k+2]]: shared endpoints, so they tile [y0, y_last] exactly.
    for k in range((n - 1) // 2):
        a, b, c = y[2 * k], y[2 * k + 1], y[2 * k + 2]
        t0 = _primitive_T(c - y, 0, length) - _primitive_T(a - y, 0, length)
        t1 = _primitive_T(c - y, 1, length) - _primitive_T(a - y, 1, length)
        t2 = _primitive_T(c - y, 2, length) - _primitive_T(a - y, 2, length)
        for column, p, q, denom in (
            (2 * k, b, c, (a - b) * (a - c)),
            (2 * k + 1, a, c, (b - a) * (b - c)),
            (2 * k + 2, a, b, (c - a) * (c - b)),
        ):
            # Substituting s = y_i + t into (s−p)(s−q) gives
            # t² + (2y_i − p − q) t + (y_i − p)(y_i − q), so the shape-function
            # integral is a combination of T_2, T_1 and T_0.
            weighted = t2 + (2.0 * y - p - q) * t1 + (y - p) * (y - q) * t0
            matrix[:, column] += prefactor * (-weighted / denom)
    return matrix


def normal_matrix(cfg: Config, y: np.ndarray) -> np.ndarray:
    """Metres of gap per Pascal. δh = C Δp, Δp = pf + pasp − psc.

    Prefactor 2/(πE*) from theory.txt section 5.2, same kernel as below.
    He et al. (S1, Eq. S6) uses −2/(πE*)·ln((y−s)²) = −4/(πE*)·ln|y−s|,
    i.e. twice this log coefficient.  The uniform term from the ln L datum
    cancels at load balance; `normal_scale` calibrates the log coefficient.
    """
    scale = float(getattr(cfg, "normal_scale", 1.0))
    return scale * log_influence(y, 2.0 / (np.pi * cfg.young_star))


def tangential_matrix(cfg: Config, y: np.ndarray) -> np.ndarray:
    """Metres of circumferential displacement per Pascal of traction.

    Same assembly and kernel as the normal matrix; only the prefactor differs,
    1/(πG) versus 2/(πE*).
    He Eq. (S7) is −π/(2E*)·ln((x−s)²) = −π/E*·ln|x−s|; the ratio to 1/(πG)
    is π²G/E* (≈2.47 for ν=0.499).  `tangential_scale` applies that calibration.
    """
    scale = float(getattr(cfg, "tangential_scale", 1.0))
    return scale * log_influence(y, 1.0 / (np.pi * cfg.shear_modulus))


def load_ratio(pf: np.ndarray, pasp: np.ndarray, psc: np.ndarray, y: np.ndarray) -> float:
    num = abs(np.trapz(pf + pasp - psc, y))
    den = abs(np.trapz(psc, y))
    return float(num / den)


def lip_traction(cfg: Config, h, angle, mu: float, dp_dx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fluid and asperity traction on the lip, Pa, along +x.

    +x is the fixed circumferential sliding direction (U_s=+3 m/s, U_l=0).
    This is the traction ON the lip, not the shaft reaction (-x): using the
    shaft reaction would flip u_t, kappa and the texture angle.  The φ_fpp
    term is +（h/2）φ_fpp ∂p_f/∂x, matching He S3 and the corrected §7.21.
    φ_f and φ_fp are evaluated at the frozen Peklenik number γ = 1/3.
    The derivation does not rotate the shear-stress factors. φ_fs,lip is the
    positive single-surface factor, and (S3) subtracts it.
    """
    h = fluid_gap(h, cfg)
    gap = h * cfg.sigma
    phi_f_val = phi_f(h)
    phi_fs_lip = phi_fs_single(h, cfg.gamma)
    phi_fp_val = phi_fp(h, cfg.gamma)
    tau_f = (mu * cfg.speed / gap) * (phi_f_val - phi_fs_lip) + phi_fp_val * (gap / 2.0) * dp_dx
    return tau_f, phi_fs_lip


def asperity_traction(cfg: Config, pasp: np.ndarray) -> np.ndarray:
    return cfg.friction * np.maximum(pasp, 0.0)


def kappa_from_displacement(ut: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.gradient(ut, y)


def texture_angle(kappa: np.ndarray, theta0: float) -> np.ndarray:
    """Material-line angle: theta = theta0 - arctan(kappa)  (mod pi).

    Derivation: x' = x + u_t(y), y' = y; the material line (cos theta0,
    sin theta0) maps to (cos theta0 + kappa sin theta0, sin theta0), so
    theta = atan2(sin theta0, cos theta0 + kappa sin theta0); for theta0=pi/2
    this is theta = pi/2 - arctan(kappa).  This is the *material line*, not a
    universal flow-factor angle; the flow factors use the sheared correlation
    ellipse (see ellipse_angle_gamma).
    """
    return theta0 - np.arctan(kappa)


def pumping_rate(cfg: Config, h, angle, mu: float, dpsi_dx, dpsi_dy, y_is_nodes: bool = True) -> dict:
    """One-period axial flow and the full-ring rate, in He et al.'s sign convention.

    Aligned with He et al. (2025) Eq. (S2):

        q_Y = −H³ [φ_yx ∂Ψ/∂X + φ_yy K ∂Ψ/∂Y] + 6ξ φ_scy

    Q_y is the integral of this q_Y exactly as printed in He S2 (they call it
    the reverse pumping rate); the code applies no extra sign.

    Q_period = σ³ Δp / (12μ) ∫ q_Y dX
    Q_ring = Q_period · 2πR / Lx
    The derivatives passed in are already averaged in the way the caller chooses.
    Here they are fields on the axial nodes (circumferential means of the derivatives).
    """
    h = fluid_gap(h, cfg)
    _kap = np.tan(cfg.theta0 - np.asarray(angle, dtype=float))
    _th, _ge = ellipse_angle_gamma(_kap, cfg.lambda_x, cfg.lambda_y)
    fac = rotate_flow(h, _th, float(np.mean(_ge)), cfg.sigma1, cfg.sigma2)
    k = cfg.aspect
    # He S2: pressure term enters with a minus, the shear term with a plus.
    # Diagnostic split.  At fixed h both parts are μ-independent: Q_shear has
    # μ cancelling in σ³Δp/(12μ)·6ξ, and in Q_pres the field Ψ−1 ∝ ξ ∝ μ
    # cancels the same 1/μ prefactor.  μ therefore acts on Q only through h
    # (weaker p_f -> film closes -> φ(h) changes).  Recorded separately so a
    # Q excess can be attributed to the Couette amplitude vs the pressure term.
    q_shear = 6.0 * cfg.xi(mu) * fac["phi_scy"]
    q_pres = -np.power(h, 3) * (fac["phi_yx"] * dpsi_dx + fac["phi_yy"] * k * dpsi_dy)
    q_y = q_pres + q_shear
    # Why there is no explicit ∫_0^1 … dX here: for the axisymmetric case the
    # coefficients (h, φ) are X-independent and the caller already passes
    # dpsi_* = X-mean derivatives, so the integral collapses by two identities:
    #   ∫ ∂Ψ/∂X dX = Ψ(1) − Ψ(0) = 0     (periodic, kills the φ_yx term)
    #   ∫ ∂Ψ/∂Y dX = mean_X(∂Ψ/∂Y) = dpsi_dy
    #   ∫ 1 dX     = 1
    # ⇒ ∫ q_Y dX = −H³ φ_yy K dpsi_dy + 6ξ φ_scy  (the φ_yx·dpsi_dx term is ~0).
    # For X-dependent (textured) fields this collapse is NOT exact: use
    # model_flux()/textured_qy_spread(), which integrate q_Y(X,Y) over X directly.
    # He convention: positive = reverse pumping (mud sand -> lubricant side).
    q_bar = q_y
    q_period = cfg.sigma ** 3 * cfg.delta_p / (12.0 * mu) * q_bar
    # Axial integration is not inside Q_period; Q_period above is the local
    # contribution density in Y. The supplement integrates only in X.
    # The seal leakage is the X-integral, which is this q_period when the
    # X-mean has been taken, evaluated as a Y-field. Report the Y-mean as the
    # period flow used for a film that varies in Y: mass conservation makes
    # the total axial flow independent of Y in a steady periodic solution, so
    # the mean is the consistent scalar.
    # He's Q_y is evaluated at a line, not averaged over the contact width.  The
    # reverse pumping rate is the flow entering the oil side (y=0); the contact
    # line and the old Y-mean are returned for diagnosis.
    q_oil = float(q_period[0])
    i_max = int(np.argmax(np.abs(q_period)))
    q_contact = float(q_period[i_max])
    q_mean = float(np.mean(q_period))
    _scale = cfg.sigma ** 3 * cfg.delta_p / (12.0 * mu)
    q_sh_period = _scale * q_shear
    q_pr_period = _scale * q_pres
    return {
        "q_y": q_bar,
        "q_shear": q_shear,                   # Couette part, per-station
        "q_pres": q_pres,                     # Poiseuille part, per-station
        "q_ring_shear": float(q_sh_period[0]) * cfg.periods,
        "q_ring_pres": float(q_pr_period[0]) * cfg.periods,
        "q_period": q_period,                 # per-station ∫q_Y dX (He's quantity)
        "q_period_oil": q_oil,
        "q_period_contact": q_contact,
        "q_ring": q_oil * cfg.periods,         # He-aligned reverse pumping (oil side)
        "q_ring_oil": q_oil * cfg.periods,
        "q_ring_contact": q_contact * cfg.periods,
        "q_ring_mean": q_mean * cfg.periods,   # diagnostic only (old Y-mean)
        "q_contact_y": float(i_max / max(len(q_period) - 1, 1)),
    }


def friction_torque(cfg: Config, tau: np.ndarray, y: np.ndarray) -> float:
    """M = 2π R² ∫ τ dy, with τ the traction on the lip."""
    return float(2.0 * np.pi * cfg.radius ** 2 * np.trapz(tau, y))


def temperature_rise(cfg: Config, heat_power: float, volume_flow: float) -> float | None:
    """He S10 contact-zone rise.

    T - T_ref = Q / (R_v rho C_oil + 2 pi R L h_c)

    `heat_power` is Q (W), `volume_flow` is R_v (m^3/s, the reverse-pumping /
    leakage rate), and h_c is the **heat transfer coefficient for the
    lubricant** (W/(m^2*K)); confirmed h_c = 200, not the shaft conductivity.
    Returns None until L is set.
    """
    if cfg.heat_length is None:
        return None
    h_c = float(getattr(cfg, "h_c", getattr(cfg, "h_eff", 200.0)))
    sink = (
        cfg.density * abs(volume_flow) * cfg.cp
        + 2.0 * np.pi * cfg.radius * cfg.heat_length * h_c
    )
    return heat_power / sink
