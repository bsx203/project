"""Inner PINN for the cavitating average Reynolds equation.

The network sees only (X, Y). The frozen gap H(Y), texture angle and viscosity
enter through the flow-factor / film-coefficient field. Feeding H as a network
input used to drop the chain-rule term N_H H' from autograd ∂/∂Y; H still
affects the PDE only through those coefficients.

Cavitation is carried by the Payvar–Salant Φ field. The network emits the single
free scalar Φ, and the pressure and liquid fraction are its positive and negative
parts, smoothened by ε:

    F     = σ(Φ/ε)                  (→ 1 in full film, → 0 in the cavity)
    Ψ     = ε·softplus(Φ/ε) = Φ⁺    (dimensionless film pressure; 0 in the cavity)
    θ     = 1 − ε·softplus(−Φ/ε) = 1 + Φ⁻  (liquid fraction; 1 in full film)

so Ψ ≥ 0 and θ ≤ 1 hold *by construction* for every Φ the network can emit, and
the complementarity product is

    Ψ(1−θ) = ε²·softplus(Φ/ε)·softplus(−Φ/ε)   → 0 off the switch, O(ε²) at it

which is structural, not penalised. The same F = σ(Φ/ε) is exactly dΨ/dΦ, so the
switch that keys the density and the shear source cannot drift from the pressure
variable. The three quantities are tied by the identity Ψ + θ − 1 = Φ, i.e. Φ is
also the pressure-plus-(θ−1) combination the old residual wrote by hand. Writing
Ψ = F·Φ instead looks equivalent at convergence but leaks a negative Ψ of order
−ε/4 into the switch region for a finite ε; the positive-part form has no leak.
θ is clamped to [0,1] as a guard: unbounded Φ can drive 1 + Φ⁻ below 0, which has
no physical meaning (the density deficit cannot exceed the density).

The previous version emitted Ψ and θ from two independent heads, with Ψ =
softplus(pre) ≥ 0 and the cavitation switch keyed on the *pre-activation*, because
sigmoid(Ψ/ε) can never reach 0 once Ψ is constrained nonnegative. That made the
cavity the Φ → −∞ limit of a stiff sigmoid and left the exact solution outside the
network's reach: measured on this case the X-uniform exact solution swings by ±3.5
in Ψ and is cavitated over roughly half the contact, while the two-head version
pinned Ψ to the Dirichlet lift (Ψ ∈ [0.85, 1.11], 1−θ ≤ 1.5e-3).

The X direction is kept for structure but carries no physics at this operating
point: every coefficient depends on Y alone and the X-periodic source is
X-independent, so the exact solution is X-uniform and any X ripple the network
produces is spurious. X is therefore fed as a raw coordinate to the plain MLP;
its periodicity is enforced softly by L_per (value, first derivative and theta
at X=0 vs X=1), as in the document.

Y basis is selectable:
  - Config default "fourier": the sin/(1-cos) Y basis.  This is the
    architecture of the converged 5868505 full run and the production model.
  - "raw" and "hybrid" are ablation options.  From scratch they plateaued at
    res ~1.6 (raw) and ~0.24 (hybrid N=3) in the tested budget and are not the
    production model; the Fourier basis is kept as the reference.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from params import Config
from physics import average_gap, ellipse_angle_gamma, fluid_gap, rotate_flow


# X is fed as a plain coordinate, not as integer Fourier features: the hard
# x-periodicity of sin/cos(2πnx) made L_per redundant (~1e-34) and hid whether
# the document's soft periodic constraint actually holds.  The network body is
# a plain tanh MLP; L_per now carries the x-periodicity (value, ∂X, theta).
# Y carries all the resolution. The Y basis is chosen to *vanish at both axial
# ends*: sin(2πn y) and 1 − cos(2πn y) are zero at y = 0 and y = 1, so the
# Dirichlet lift survives the Φ = lift + Y(1−Y)·raw construction and the cavity
# front / axial boundary layer inside the contact is what these modes resolve.
# The old single linear `y` input could not represent it: measured on this case
# the closed-form exact solution is fit to 8.5e-3 by 40 Fourier modes versus
# 6.3e-1 by the bare-y basis.
YFREQS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64)
Y_WIDTH = 2 * len(YFREQS) + 1


class LipPINN(nn.Module):
    def __init__(self, hidden: int = 128, depth: int = 5, front: bool = False,
                 y_features: str = "fourier", y_modes: int = 4,
                 y_bl_scales=(), y_only: bool = False):
        super().__init__()
        self.front = bool(front)
        self.w_min = 0.01
        self.y_features = str(y_features).lower()
        self.y_only = bool(y_only)
        self.y_bl_scales = tuple(float(s) for s in (y_bl_scales or ()) if float(s) > 0.0)
        if self.y_features not in ("fourier", "raw", "hybrid"):
            raise ValueError(
                f"y_features must be 'fourier', 'raw' or 'hybrid', got {y_features!r}"
            )
        self.y_modes = max(0, min(int(y_modes), len(YFREQS)))
        if self.y_features == "raw":
            width_in = 2
        elif self.y_features == "hybrid":
            width_in = 2 + 2 * self.y_modes
        else:
            width_in = 1 + Y_WIDTH
        width_in += len(self.y_bl_scales)
        layers: list[nn.Module] = []
        d_in = width_in
        for _ in range(depth):
            layers.append(nn.Linear(d_in, hidden))
            layers.append(nn.Tanh())
            d_in = hidden
        self.body = nn.Sequential(*layers)
        # Single output: the free part of the F-Φ switch field Φ. Ψ, θ and F are
        # all derived from it (see the module docstring), so there is nothing
        # independent left for a second head to carry.
        self.head = nn.Linear(hidden, 5 if self.front else 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Learnable constant flux for the first-order (first-integral) form of
        # the axisymmetric full-film equation.  Unused unless cfg.flux_form.
        self.q_flux = nn.Parameter(torch.zeros(1, dtype=torch.float64))
        self.phi_oil = 1.0
        self.phi_mud = 1.1
        # Optional fixed base profile Phi_base(y) for a warm start. When set,
        # forward() returns Phi_base(y) + y(1-y)*raw instead of the linear lift,
        # so the network starts *on* a reference solution and only learns a
        # correction. The base is X-uniform (the 2-D reference's X-mean).
        self.register_buffer("phi_base", torch.zeros(0))
        self.base_on = False
        self.base_kind = "none"
        self.base_C = None
        # Full-film equation: psi = phi (no softplus), F=1, theta=1.
        self.full_film = False
        # Rom-style soft Dirichlet BCs: bounded tanh output, BCs enforced by
        # L_bc instead of a hard lift.  Keeps L_bc/L_per active for loss
        # balancing studies.
        self.soft_bc = False
        self.phi_scale = 6.0
        # Penalty Dirichlet BCs: linear lift + free network, no hard gate, so
        # L_bc is O(1) and participates in the loss balance.  psi==const is not
        # a solution (it violates the ramp), so it cannot collapse to a trivial
        # field the way the old tanh soft-BC did.
        self.bc_penalty = False
        self._bx_n = 0
        self._by_n = 0
        # Optional fixed front positions (y1, y2, w1, w2). When set, forward()
        # ignores the head's a1/a2/lw outputs and uses these values, so only P is
        # trained: the cavity extent becomes a controlled parameter for the
        # Q-vs-cavity sweep.
        self.front_fixed = None

    def set_bounds(self, phi_oil: float, phi_mud: float):
        self.phi_oil = float(phi_oil)
        self.phi_mud = float(phi_mud)

    def set_full_film(self, on: bool = True) -> None:
        self.full_film = bool(on)

    def set_front_fixed(self, y1: float, y2: float, w: float = 0.05) -> None:
        """Freeze the two front positions/widths; only P is learned."""
        if not self.front:
            return
        self.front_fixed = (float(y1), float(y2), float(w), float(w))

    def set_front_init(self, y1: float = 0.20, y2: float = 0.88,
                       w: float = 0.05, p0: float = 1.0) -> None:
        """Initialise the front ansatz: two tanh fronts and a constant P."""
        if not self.front:
            return
        import math
        with torch.no_grad():
            self.head.weight.zero_()
            b = self.head.bias
            b[0] = math.log(math.expm1(max(p0, 1.0e-6)))
            b[1] = math.log(y1 / (1.0 - y1))
            frac = (y2 - y1) / (1.0 - y1)
            b[2] = math.log(frac / (1.0 - frac))
            lw = math.log(math.expm1(max(w - self.w_min, 1.0e-6)))
            b[3] = lw
            b[4] = lw

    def set_base(self, phi_base) -> None:
        """Set a fixed base Phi_base(y) or Phi_base(x,y) for a warm start.

        1-D: X-uniform profile (linear interpolation).
        2-D: smooth separable Fourier fit of the grid, so the autograd
        derivatives of the base are continuous (a bilinear buffer would have
        zero second derivatives inside each cell and delta functions at the
        nodes, which destroys the PDE residual).
        """
        b = torch.as_tensor(np.asarray(phi_base), dtype=torch.float64)
        if b.ndim == 2:
            self._fit_base_fourier(b.detach().cpu().numpy())
            self.base_kind = "fourier"
            self.base_on = True
        else:
            self.phi_base = b.reshape(-1).to(self.head.weight.device)
            self.base_kind = "profile"
            self.base_on = b.numel() > 1

    def _fit_base_fourier(self, Phi) -> None:
        ny, nx = Phi.shape
        self._bx_n = max(1, min(16, nx // 2))
        self._by_n = max(1, min(64, ny // 2))
        X = np.linspace(0.0, 1.0, nx, endpoint=False)
        Y = np.linspace(0.0, 1.0, ny)
        Ax = [np.ones(nx)]
        Ay = [np.ones(ny), Y]
        for n in range(1, self._bx_n + 1):
            Ax += [np.cos(2.0 * np.pi * n * X), np.sin(2.0 * np.pi * n * X)]
        for n in range(1, self._by_n + 1):
            Ay += [np.cos(2.0 * np.pi * n * Y), np.sin(2.0 * np.pi * n * Y)]
        Ax = np.stack(Ax, axis=1)          # (nx, px)
        Ay = np.stack(Ay, axis=1)          # (ny, py)
        C = np.linalg.pinv(Ay) @ Phi @ np.linalg.pinv(Ax).T   # (py, px)
        self.base_C = torch.as_tensor(C, dtype=torch.float64, device=self.head.weight.device)

    def _xfeat(self, x):
        feats = [torch.ones_like(x)]
        for n in range(1, self._bx_n + 1):
            feats += [torch.cos(2.0 * np.pi * n * x), torch.sin(2.0 * np.pi * n * x)]
        return torch.cat(feats, dim=1)

    def _yfeat(self, y):
        feats = [torch.ones_like(y), y]
        for n in range(1, self._by_n + 1):
            feats += [torch.cos(2.0 * np.pi * n * y), torch.sin(2.0 * np.pi * n * y)]
        return torch.cat(feats, dim=1)

    def _base_at(self, x, y):
        if self.base_kind == "fourier":
            fx = self._xfeat(x)
            fy = self._yfeat(y)
            return (fy @ self.base_C.to(fy.device) * fx).sum(dim=1, keepdim=True)
        n = self.phi_base.numel()
        z = y.clamp(0.0, 1.0) * (n - 1)
        i0 = torch.floor(z).long().clamp(0, max(n - 2, 0))
        frac = z - i0.to(z.dtype)
        phi_base = self.phi_base.to(y.device)
        b0 = phi_base[i0]
        b1 = phi_base[(i0 + 1).clamp(max=n - 1)]
        return b0 * (1.0 - frac) + b1 * frac

    def reset_parameters(self):
        """Restore the initial weights. The Dirichlet lift still enforces the boundary values."""
        for layer in self.body:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def features(self, x, y):
        # Optional boundary-layer basis near Y=1: exp(-(1-y)/d).  The mud-side
        # kappa sign flip produces a pressure layer ~0.05 wide that the low
        # Fourier modes cannot resolve; these columns give the MLP the sharp
        # basis directly.  The gate y(1-y) in forward() still enforces the BC.
        bl = [torch.exp(-(1.0 - y) / d) for d in self.y_bl_scales]
        if self.y_only:
            # Axisymmetric full-film: the exact solution is X-uniform.  Feeding
            # x=0 removes the spurious X variation of the 2-D network, which
            # otherwise pollutes the flux residual with ~20% noise.
            x = x * 0.0
        # Raw x: the body is a plain MLP in x; x-periodicity is a soft loss
        # (L_per: value + first derivative + theta), per the document.
        if self.y_features == "raw":
            # Plain (x, y) MLP: no Fourier basis in either direction.
            return torch.cat([x, y] + bl, dim=-1)
        if self.y_features == "hybrid":
            # Plain (x, y) MLP plus only the first `y_modes` low-frequency
            # Y modes.  y_modes=1 gives sin(2πy), 1-cos(2πy); y_modes=4 adds
            # 2, 3, 4.  This is the paper-friendly compromise between a bare
            # MLP and the full 16-mode Fourier basis.
            parts = [x]
            for n in YFREQS[:self.y_modes]:
                parts.append(torch.sin(2.0 * math.pi * n * y))
                parts.append(1.0 - torch.cos(2.0 * math.pi * n * y))
            parts.append(y)
            return torch.cat(parts + bl, dim=-1)
        parts = [x]
        for n in YFREQS:
            parts.append(torch.sin(2.0 * math.pi * n * y))
            parts.append(1.0 - torch.cos(2.0 * math.pi * n * y))
        parts.append(y)
        return torch.cat(parts + bl, dim=-1)

    def forward(self, x, y, eps: float = 1.0e-2, return_frac: bool = False):
        raw = self.head(self.body(self.features(x, y)))
        if self.front:
            # Hard Dirichlet lift for P and a mask that forces C=0 at both
            # boundaries, so psi(0)=1.0 and psi(1)=1.1 hold exactly (the front
            # ansatz cannot drift the boundary pressure like the free P did).
            P_lift = (1.0 - y) * self.phi_oil + y * self.phi_mud
            P_free = torch.nn.functional.softplus(raw[:, 0:1])
            P = P_lift + y * (1.0 - y) * P_free
            y1 = torch.sigmoid(raw[:, 1:2])
            y2 = y1 + (1.0 - y1) * torch.sigmoid(raw[:, 2:3])
            w1 = self.w_min + torch.nn.functional.softplus(raw[:, 3:4])
            w2 = self.w_min + torch.nn.functional.softplus(raw[:, 4:5])
            if self.front_fixed is not None:
                y1 = torch.full_like(y, self.front_fixed[0])
                y2 = torch.full_like(y, self.front_fixed[1])
                w1 = torch.full_like(y, self.front_fixed[2])
                w2 = torch.full_like(y, self.front_fixed[3])
            S1 = 0.5 * (1.0 + torch.tanh((y - y1) / w1))
            S2 = 0.5 * (1.0 + torch.tanh((y - y2) / w2))
            delta = 0.01
            mask = (1.0 - torch.exp(-y / delta)) * (1.0 - torch.exp(-(1.0 - y) / delta))
            C = S1 * (1.0 - S2) * mask
            theta = 1.0 - C
            psi = (1.0 - C) * P
            phi = psi + theta - 1.0
            frac = 1.0 - C
            if return_frac:
                return psi, theta, phi, frac
            return psi, theta, phi
        # Dirichlet lift along Y, modulated by Y(1-Y) so the free part vanishes at
        # both boundaries (the old comment stands: without it a free network stops
        # at the average of the two Dirichlet values).
        gate = y * (1.0 - y)
        if self.soft_bc:
            # Rom 2023 style: bounded output, soft Dirichlet BCs (L_bc).
            phi = self.phi_scale * torch.tanh(raw[:, 0:1])
            if self.full_film:
                psi = phi
                theta = torch.ones_like(phi)
                frac = torch.ones_like(phi)
                if return_frac:
                    return psi, theta, phi, frac
                return psi, theta, phi
            frac = torch.sigmoid(phi / eps)
            psi = eps * torch.nn.functional.softplus(phi / eps)
            theta = 1.0 - eps * torch.nn.functional.softplus(-phi / eps)
            return psi, theta, phi
        if getattr(self, "bc_penalty", False):
            # Penalty Dirichlet: linear lift + free network, NO hard gate.
            # psi(0)=phi_oil, psi(1)=phi_mud are enforced by L_bc; psi==const
            # violates the ramp, so a trivial flat field is not representable.
            if self.base_on:
                phi = self._base_at(x, y) + raw[:, 0:1]
            else:
                lift = (1.0 - y) * self.phi_oil + y * self.phi_mud
                phi = lift + raw[:, 0:1]
        elif self.base_on:
            phi = self._base_at(x, y) + gate * raw[:, 0:1]
        else:
            lift = (1.0 - y) * self.phi_oil + y * self.phi_mud
            phi = lift + gate * raw[:, 0:1]
        # Φ = θ − 1 + Ψ, so in the cavity (Ψ = 0) Φ ∈ [−1, 0]: Φ = −1 is a fully
        # dry cavity (θ = 0) and nothing physical lives below it. Floor there so
        # θ and the mixture density ρ/ρ_c = 1 + (1−F)Φ cannot go negative, which
        # is also what keeps the Couette term bounded when Φ varies in X.
        phi = torch.clamp(phi, min=-1.0)
        if self.full_film:
            # Full-film equation: Psi = Phi directly (no softplus), F=1, theta=1.
            psi = phi
            theta = torch.ones_like(phi)
            frac = torch.ones_like(phi)
            if return_frac:
                return psi, theta, phi, frac
            return psi, theta, phi
        # Payvar–Salant switch. F = σ(Φ/ε) is exactly dΨ/dΦ, so the same F keys
        # the density and the shear source; Ψ and θ are the ε-smooth positive and
        # negative parts of Φ (see the module docstring).
        frac = torch.sigmoid(phi / eps)          # F: 1 = full film, 0 = cavity
        psi = eps * torch.nn.functional.softplus(phi / eps)      # Ψ = Φ⁺  (>= 0)
        theta = 1.0 - eps * torch.nn.functional.softplus(-phi / eps)  # θ = 1 + Φ⁻
        return psi, theta, phi


def _grad(u, x):
    return torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]


def residual(psi, theta, phi, x, y, fields, xi: float, eps: float, frac_in=None):
    """R = left-hand side − Couette term − shear term."""
    if fields.get("textured", False):
        # 2-D texture: full product-rule operator. The Y-only branch below is
        # kept unchanged for the homogenised model.
        k = fields["k"]
        dpsi_x = _grad(psi, x)
        dpsi_y = _grad(psi, y)
        dpsi_xx = _grad(dpsi_x, x)
        dpsi_yy = _grad(dpsi_y, y)
        dpsi_xy = _grad(dpsi_x, y)
        div = (
            fields["kxx"] * dpsi_xx
            + fields["kyy"] * (k ** 2) * dpsi_yy
            + 2.0 * fields["kxy"] * k * dpsi_xy
            + (fields["dkxx_dx"] + k * fields["dkxy_dy"]) * dpsi_x
            + ((k ** 2) * fields["dkyy_dy"] + k * fields["dkxy_dx"]) * dpsi_y
        )
        frac = frac_in if frac_in is not None else torch.sigmoid(phi / eps)
        density = 1.0 + (1.0 - frac) * phi
        if fields.get("full_film", False):
            frac = torch.ones_like(phi)
            density = 1.0
        couette = density * fields["ht"]
        shear = frac * (fields["dphi_scx_dx"] + k * fields["dphi_scy_dy"])
        if fields.get("full_film", False):
            rhs = 6.0 * xi * fields["dht_dx"] + 6.0 * xi * shear
        else:
            rhs = 6.0 * xi * _grad(couette, x) + 6.0 * xi * shear
        res = div - rhs
        return res, res

    dpsi_x = _grad(psi, x)
    dpsi_y = _grad(psi, y)
    k = fields["k"]
    # K = K(Y) is a frozen leaf. Autograd on K·∇Ψ would miss (∂K/∂Y)·∇Ψ;
    # expand the product rule the same way shear already uses np.gradient.
    # ∂/∂X needs no extra term: coefficients do not vary with X.
    dflux_x_dx = fields["kxx"] * _grad(dpsi_x, x) + fields["kxy"] * k * _grad(dpsi_y, x)
    dflux_y_dy = (
        fields["kyy"] * (k ** 2) * _grad(dpsi_y, y)
        + fields["dkyy_dy"] * (k ** 2) * dpsi_y
        + fields["kyx"] * k * _grad(dpsi_x, y)
        + fields["dkyx_dy"] * k * dpsi_x
    )
    div = dflux_x_dx + dflux_y_dy

    # F-Φ switch, keyed on Φ (the same free field the network emits; Ψ = Φ⁺ and
    # F = dΨ/dΦ = σ(Φ/ε)): Φ > 0 ⇒ F = 1 (full film, Ψ = Φ); Φ < 0 ⇒ F = 0
    # (cavity, Ψ = 0, θ = 1+Φ).
    frac = frac_in if frac_in is not None else torch.sigmoid(phi / eps)
    # ρ/ρ_c − 1 = (1 − F) Φ, and Ψ + θ − 1 = Φ identically, which is why the code
    # used to write density = 1 + (1 − cav)·(Ψ+θ−1). Same value, now structural.
    density = 1.0 + (1.0 - frac) * phi
    if fields.get("full_film", False):
        frac = torch.ones_like(phi)
        density = 1.0
    couette = density * fields["ht"]
    # φ_cc = 0. Both shear derivatives are kept; ∂φ_scx/∂X is zero while the
    # frozen coefficients depend only on Y.
    #
    # The shear source 6ξ k ∂φ_scy/∂Y is *identically zero* before the texture
    # tilts: φ_scy ∝ sin(dα)cos(dα) with dα = a − π/2, so dα ≡ 0 gives φ_scy ≡ 0.
    # Committing a finite texture angle in one outer therefore used to inject the
    # whole source as a step. Measured on this case the first step of the opening
    # pass jumped res_scaled 8.99e-4 → 8.19e0 (L_pde 6.0e-1 → 1.5e7) and the pass
    # blew up within ~500 steps. fields["shear_ramp"] continues the source in from
    # the pre-tilt field instead: at ramp 0 it equals fields["dphi_scy_dy_prev"]
    # (which is ∂φ_scy/∂Y of the *previous* angle, exactly zero on the first tilt),
    # and at ramp 1 it is the new ∂φ_scy/∂Y. The opening pass anneals the ramp
    # 0 → 1 over its 4000 steps, so the source grows exactly as fast as the network
    # can absorb it, and everything else (divergence, Couette) is left alone.
    dphi_scy = fields["dphi_scy_dy_prev"] + fields["shear_ramp"] * (
        fields["dphi_scy_dy"] - fields["dphi_scy_dy_prev"]
    )
    shear = frac * (fields["dphi_scx_dx"] + fields["k"] * dphi_scy)
    if fields.get("full_film", False):
        rhs = 6.0 * xi * fields["dht_dx"] + 6.0 * xi * shear
    else:
        rhs = 6.0 * xi * _grad(couette, x) + 6.0 * xi * shear
    # Target residual (ramp = 1, the real physics). During the opening pass the
    # equation itself is moving, so residuals are not comparable step to step: the
    # ramped residual is smallest at step 1 by construction and would always "win"
    # the best-snapshot race, pinning the source back near zero. The two differ
    # only in the shear term, so the target is exact with no second forward pass:
    #   R1 - Rr = -6ξ F k (1 - ramp)(∂φ_scy/∂Y|new - ∂φ_scy/∂Y|prev)
    dphi_gap = fields["dphi_scy_dy"] - fields["dphi_scy_dy_prev"]
    res = div - rhs
    if float(fields["shear_ramp"]) < 1.0:
        res_target = res - 6.0 * xi * frac * fields["k"] * (1.0 - fields["shear_ramp"]) * dphi_gap
    else:
        res_target = res
    return res, res_target


def _stack(cfg: Config, h, angle, device, angle_prev=None, shear_ramp0: float = 1.0):
    """Collocation tensors. Y nodes match the static-pressure nodes.

    `angle_prev` is the texture angle the network was last trained on. It only
    feeds the shear-source continuation: φ_scy ∝ sin(dα)cos(dα) is identically
    zero at the initial axial texture, so without it the first tilted pass sees
    the whole source appear as a step (see residual()). Defaults to `angle`,
    which makes the continuation a no-op.
    """
    # Two gaps, intentionally: the nominal H carries the asperity (GW) information
    # and may be negative, while the fluid side needs the C1-regularised effective
    # gap. H_T for the Couette term is a Gaussian average of the *nominal* gap, so
    # it must see H < 0 — averaging the floored gap inflated it by up to 14.5× at
    # H = -1.16. Keep h_nom for H_T and h for the flow-factor coefficients.
    h_nom = np.asarray(h, dtype=float)
    textured = (h_nom.ndim == 2)
    y_np = np.linspace(0.0, 1.0, cfg.n_y)
    x_np = np.linspace(0.0, 1.0, cfg.n_x, endpoint=False)
    xx, yy = np.meshgrid(x_np, y_np, indexing="xy")
    k = cfg.aspect

    def t(a):
        return torch.tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)

    x = t(xx).reshape(-1, 1).requires_grad_(True)
    y = t(yy).reshape(-1, 1).requires_grad_(True)

    if textured:
        # Discrete texture: H and every flow factor are 2-D. Use the full
        # product-rule coefficients (see residual()).
        h = fluid_gap(h_nom, cfg)
        ang2 = np.broadcast_to(np.asarray(angle, dtype=float)[:, None], h.shape)
        _kap2 = np.tan(cfg.theta0 - ang2)
        _th2, _ge2 = ellipse_angle_gamma(_kap2, cfg.lambda_x, cfg.lambda_y)
        fac = rotate_flow(h, angle=_th2, gamma=float(np.mean(_ge2)),
                          sigma1=cfg.sigma1, sigma2=cfg.sigma2)
        h3 = h ** 3
        kxx = fac["phi_xx"] * h3
        kyy = fac["phi_yy"] * h3
        kxy = fac["phi_xy"] * h3
        dkxx_dx = np.gradient(kxx, x_np, axis=1)
        dkyy_dy = np.gradient(kyy, y_np, axis=0)
        dkxy_dx = np.gradient(kxy, x_np, axis=1)
        dkxy_dy = np.gradient(kxy, y_np, axis=0)
        dphi_scx_dx = np.gradient(fac["phi_scx"], x_np, axis=1)
        dphi_scy_dy = np.gradient(fac["phi_scy"], y_np, axis=0)
        ht = np.maximum(average_gap(h_nom), 0.0)

        def flat(a):
            return t(a).reshape(-1, 1)

        fields = {
            "kxx": flat(kxx),
            "kyy": flat(kyy),
            "kxy": flat(kxy),
            "kyx": flat(kxy),
            "dkxx_dx": flat(dkxx_dx),
            "dkyy_dy": flat(dkyy_dy),
            "dkxy_dx": flat(dkxy_dx),
            "dkxy_dy": flat(dkxy_dy),
            "ht": flat(ht),
            "dht_dx": flat(np.gradient(ht, x_np, axis=1)),
            "dphi_scx_dx": flat(dphi_scx_dx),
            "dphi_scy_dy": flat(dphi_scy_dy),
            "dphi_scy_dy_prev": flat(dphi_scy_dy),
            "phi_scy": flat(fac["phi_scy"]),
            "shear_ramp": t(1.0),
            "textured": True,
            "full_film": bool(getattr(cfg, "full_film", False)),
            "k": k,
        }
    else:
        h = fluid_gap(h_nom, cfg)
        _kap = np.tan(cfg.theta0 - np.asarray(angle, dtype=float))
        _th, _ge = ellipse_angle_gamma(_kap, cfg.lambda_x, cfg.lambda_y)
        _guse = float(np.mean(_ge))
        fac = rotate_flow(h, _th, _guse, cfg.sigma1, cfg.sigma2)
        h3 = h ** 3
        kxx = fac["phi_xx"] * h3
        kyy = fac["phi_yy"] * h3
        kxy = fac["phi_xy"] * h3
        dkyy = np.gradient(kyy, y_np)
        dkxy = np.gradient(kxy, y_np)
        dphi = np.gradient(fac["phi_scy"], y_np)
        if angle_prev is None:
            dphi_prev = dphi
        else:
            _kp = np.tan(cfg.theta0 - np.asarray(angle_prev, dtype=float))
            _tp, _gp = ellipse_angle_gamma(_kp, cfg.lambda_x, cfg.lambda_y)
            fac_prev = rotate_flow(h, _tp, float(np.mean(_gp)), cfg.sigma1, cfg.sigma2)
            dphi_prev = np.gradient(fac_prev["phi_scy"], y_np)
        ht = np.maximum(average_gap(h_nom), 0.0)

        def field_y(profile_1d):
            return t(np.broadcast_to(profile_1d[:, None], xx.shape)).reshape(-1, 1)

        fields = {
            "kxx": field_y(kxx),
            "kyy": field_y(kyy),
            "kxy": field_y(kxy),
            "kyx": field_y(kxy),
            "dkyy_dy": field_y(dkyy),
            "dkyx_dy": field_y(dkxy),
            "ht": field_y(ht),
            "dht_dx": t(np.zeros(xx.shape)).reshape(-1, 1),
            "dphi_scx_dx": t(np.zeros(xx.shape)).reshape(-1, 1),
            "dphi_scy_dy": field_y(dphi),
            "dphi_scy_dy_prev": field_y(dphi_prev),
            "phi_scy": field_y(fac["phi_scy"]),
            "shear_ramp": t(float(shear_ramp0)),
            "textured": False,
            "full_film": bool(getattr(cfg, "full_film", False)),
            "k": k,
        }
    # Periodic samples and the two axial boundaries.
    y_line = t(y_np).reshape(-1, 1)
    x0 = torch.zeros_like(y_line).requires_grad_(True)
    x1 = torch.ones_like(y_line).requires_grad_(True)
    x_bc = t(x_np).reshape(-1, 1)
    y0 = torch.zeros_like(x_bc)
    y1 = torch.ones_like(x_bc)
    return {
        "x": x,
        "y": y,
        "fields": fields,
        "per": (x0, x1, y_line),
        "bc": (x_bc, y0, y1),
        "shape": xx.shape,
    }


def _augment_pack(pack, extra_xy, cfg: Config):
    """Append extra PDE collocation points to a non-textured pack.

    The structured base points stay *first*, so _losses can use the first
    `n_base` rows for the convergence residual while the PDE/cavity losses
    use all rows.  Coefficients depend on y only in the
    non-textured branch; they are re-interpolated at the extra y values from
    the base profiles.  Textured (2-D) packs are left unchanged.
    """
    if extra_xy is None or len(extra_xy) == 0:
        return pack
    if pack["fields"].get("textured", False):
        return pack
    ny, nx = pack["shape"]
    base_n = ny * nx
    if pack["x"].shape[0] != base_n:
        return pack
    x_base = pack["x"].detach().cpu().numpy().reshape(ny, nx)
    y_base = pack["y"].detach().cpu().numpy().reshape(ny, nx)
    x_nodes = x_base[0, :]
    y_nodes = y_base[:, 0]
    extra = np.asarray(extra_xy, dtype=float).reshape(-1, 2)
    # Deduplicate and keep points strictly inside the normalized domain.
    uniq = {}
    for xv, yv in extra:
        xv = float(xv) % 1.0
        yv = float(np.clip(yv, 0.0, 1.0))
        uniq[(round(xv, 12), round(yv, 12))] = (xv, yv)
    pts = np.array(sorted(uniq.values()), dtype=float)
    if len(pts) == 0:
        return pack
    dev = pack["x"].device
    dt = pack["x"].dtype
    x_extra = torch.tensor(pts[:, 0], dtype=dt, device=dev).reshape(-1, 1).requires_grad_(True)
    y_extra = torch.tensor(pts[:, 1], dtype=dt, device=dev).reshape(-1, 1).requires_grad_(True)
    new_fields = {}
    for key, val in pack["fields"].items():
        if torch.is_tensor(val) and val.ndim >= 1 and val.shape[0] == base_n:
            prof = val.detach().cpu().numpy().reshape(ny, nx)[:, 0]
            vals = np.interp(pts[:, 1], y_nodes, prof)
            extra_vals = torch.tensor(vals, dtype=val.dtype, device=val.device).reshape(-1, 1)
            new_fields[key] = torch.cat([val, extra_vals], dim=0)
        else:
            new_fields[key] = val
    out = dict(pack)
    out["x"] = torch.cat([pack["x"], x_extra], dim=0)
    out["y"] = torch.cat([pack["y"], y_extra], dim=0)
    out["fields"] = new_fields
    out["n_base"] = base_n
    return out


def refine_collocation(model, cfg: Config, pack, eps: float, extra_xy=None):
    """Rom (2023) §4.4.3 refinement on the structured base grid.

    Marks points with psi > c_p*max(psi) or |grad theta| > c_grad*max|grad
    theta|, then adds the 8 half-spacing neighbours (2 horizontal, 2 vertical,
    4 diagonal), wrapping x periodically and clipping y to [0,1].  When
    colloc_bl_frac > 0, the first/last Y band is marked too, because the hard
    lift puts the full-film residual in boundary layers that the other two
    marks miss.  Existing extra points are preserved and deduplicated.
    Textured packs are skipped.
    """
    if pack["fields"].get("textured", False):
        return np.asarray([] if extra_xy is None else extra_xy, dtype=float).reshape(-1, 2)
    ny, nx = pack["shape"]
    with torch.no_grad():
        psi, theta, _ = model(pack["x"], pack["y"], eps)
    psi_np = psi.detach().cpu().numpy().reshape(ny, nx)
    th_np = theta.detach().cpu().numpy().reshape(ny, nx)
    # Rom uses p > c_p*max(p) because their pressure is gauge (p_min=0 in the
    # cavity).  Our psi keeps the Dirichlet lift (oil 1.0, mud 1.1), so 0.9*max
    # would mark almost the whole domain.  Use the pressure span instead:
    # p_min + c_p*(p_max-p_min) selects the top c_p fraction of the rise.
    p_lo = float(np.min(psi_np))
    p_hi = float(np.max(psi_np))
    p_span = p_hi - p_lo
    p_mark = (psi_np > p_lo + cfg.colloc_c_p * p_span) if p_span > 1.0e-14 else np.zeros_like(psi_np, dtype=bool)
    dy = 1.0 / max(ny - 1, 1)
    dx = 1.0 / max(nx, 1)
    gth_y, gth_x = np.gradient(th_np, dy, dx, axis=(0, 1))
    gmag = np.hypot(gth_x, gth_y)
    g_max = float(np.max(gmag))
    g_mark = (gmag > cfg.colloc_c_grad * g_max) if g_max > 1.0e-14 else np.zeros_like(gmag, dtype=bool)
    mask = p_mark | g_mark
    # Boundary-layer band.  The hard lift Y(1-Y)*raw makes the full-film
    # residual concentrate in thin layers at Y=0 and Y=1; the pressure-span
    # mark misses them (they are low-pressure) and the theta-gradient mark is
    # identically zero in full film (theta==1).  Mark the first/last band so
    # the half-spacing neighbour step refines it.
    bl = float(getattr(cfg, "colloc_bl_frac", 0.0))
    if bl > 0.0:
        y_nodes = np.linspace(0.0, 1.0, ny)
        bl_rows = (y_nodes < bl) | (y_nodes > 1.0 - bl)
        mask = mask | np.broadcast_to(bl_rows[:, None], (ny, nx))
    marked = np.argwhere(mask)
    if bl > 0.0 and len(marked):
        # Cover both boundaries before the interior so the point cap cannot
        # starve one side (argwhere is row-major, so Y=1 would go last).
        y_marked = marked[:, 0] * (1.0 / max(ny - 1, 1))
        marked = marked[np.argsort(np.minimum(y_marked, 1.0 - y_marked), kind="stable")]
    pts = {}
    if extra_xy is not None:
        for xv, yv in np.asarray(extra_xy, dtype=float).reshape(-1, 2):
            pts[(round(float(xv) % 1.0, 12), round(float(np.clip(yv, 0.0, 1.0)), 12))] = (
                float(xv) % 1.0, float(np.clip(yv, 0.0, 1.0)))
    offsets = [(0.5 * dx, 0.0), (-0.5 * dx, 0.0),
               (0.0, 0.5 * dy), (0.0, -0.5 * dy),
               (0.5 * dx, 0.5 * dy), (0.5 * dx, -0.5 * dy),
               (-0.5 * dx, 0.5 * dy), (-0.5 * dx, -0.5 * dy)]
    for j, i in marked:
        x0 = i * dx
        y0 = j * dy
        for ox, oy in offsets:
            xv = (x0 + ox) % 1.0
            yv = float(np.clip(y0 + oy, 0.0, 1.0))
            pts[(round(xv, 12), round(yv, 12))] = (xv, yv)
            if len(pts) >= cfg.colloc_max_points:
                break
        if len(pts) >= cfg.colloc_max_points:
            break
    return np.array(sorted(pts.values()), dtype=float).reshape(-1, 2)


def balance_loss_weights(parts,
                         w_min: float = 1.0e-8, w_max: float = 1.0e8,
                         floor_ratio: float = 1.0e-8,
                         terms=("per", "bc", "theta", "cav")) -> dict:
    """Rom (2023) §4.4.4-style loss balancing, one phase at a time.

    At the first epoch of a training phase the paper resets the constraint
    weights so that L_f = L_constr,1 = L_constr,2.  Here the raw PDE loss is
    the reference: every auxiliary term is given a fixed weight

        w_j = L_pde / L_j                    (j = per, bc, theta, cav)

    so that w_j*L_j equals the raw PDE term at the phase start.  pde_weight is
    applied only to the PDE term afterwards, so it still controls the PDE's
    relative priority (1 = equal to each auxiliary term).  The weights
    are then held fixed for the whole pass, matching the paper's phase-wise
    reset rather than a per-step moving weight.  A structurally zero term
    keeps unit weight so it stays active if the state later moves off it.
    """
    ref = float(parts["pde"].detach())
    if not np.isfinite(ref):
        ref = 0.0
    weights: dict[str, float] = {}
    for name in terms:
        val = float(parts[name].detach())
        if ref <= 0.0:
            weights[name] = 1.0
        elif (not np.isfinite(val) or val <= 1.0e-30
              or val < floor_ratio * ref):
            # Structurally *or* numerically satisfied at the phase start (per
            # under x-periodic ansatz, theta/cav in full film, or a converged
            # BC).  Unit weight keeps it active without amplifying 1e-11 noise;
            # it is NOT zeroed.  The distinction that matters is structural zero
            # vs converged-small: both get unit weight here, and the Rom weight
            # ref/val is only applied to terms that are genuinely O(ref).
            weights[name] = 1.0
        else:
            weights[name] = float(np.clip(ref / val, w_min, w_max))
    return weights


def _losses(model, pack, cfg: Config, mu: float, eps: float, xi_scale: float = 1.0,
            weights: dict | None = None, aux_pack=None):
    x, y, fields = pack["x"], pack["y"], pack["fields"]
    aux = pack if aux_pack is None else aux_pack
    n_base = int(pack.get("n_base", x.shape[0]))
    if getattr(model, "front", False):
        psi, theta, phi, frac = model(x, y, eps, return_frac=True)
    else:
        psi, theta, phi = model(x, y, eps)
        frac = None
    xi_val = cfg.xi(mu) * xi_scale
    flux_form = (bool(getattr(cfg, "flux_form", False))
                 and bool(fields.get("full_film", False))
                 and not bool(fields.get("textured", False)))
    if flux_form:
        # First integral of the same axisymmetric full-film equation:
        #   q_Y = -K_yy K dPsi/dY + 6 xi phi_scy = q (constant).
        # The second-order residual contains the derivative of the very sharp
        # phi_scy layer; this first-order form carries it in dPsi/dY instead,
        # which is far better conditioned.  q is learned jointly.
        # Normalise by the flux scale (not 6xi): the gate 1e-2 must mean a
        # percent-level flux error, not 1e-2*6xi.
        q_field = (-fields["kyy"] * fields["k"] * _grad(psi, y)
                   + 6.0 * xi_val * fields["phi_scy"])
        q_raw = q_field - model.q_flux.reshape(())
        q_ref = torch.clamp(model.q_flux.detach().abs(), min=1.0)
        res = q_raw * (6.0 * xi_val / q_ref)
        res_target = res
    else:
        res, res_target = residual(psi, theta, phi, x, y, fields, xi_val, eps,
                                   frac_in=frac)
    # Soft focus on large residuals (theory §: A_ij with mean 1). Hard amax(R²)
    # once blew grad_norm to 1e8; clamp then renormalise so mean(focus)=1.
    # Normalise by (6xi)^2 so L_pde is O(res_scaled^2), not O(1e5-1e9): at the
    # raw scale the cube-root PDE term completely swamped every other
    # constraint, which is why only the PDE loss appeared to act.
    r_norm = res / (6.0 * xi_val)
    r2 = r_norm ** 2
    mean_r2 = torch.mean(r2)
    focus = (r2.detach() / (mean_r2.detach() + 1.0e-12)).clamp(
        1.0, float(getattr(cfg, "focus_clamp", 5.0)))
    focus = focus / torch.mean(focus).clamp_min(1.0e-12)
    l_pde = torch.mean(focus * r2)

    x0, x1, y_line = aux["per"]
    # Fresh grad-enabled copies each call: the previous backward frees the graph.
    x0 = x0.detach().requires_grad_(True)
    x1 = x1.detach().requires_grad_(True)
    psi0, th0, _ = model(x0, y_line, eps)
    psi1, th1, _ = model(x1, y_line, eps)
    d0 = _grad(psi0, x0)
    d1 = _grad(psi1, x1)
    # Document L_per, unchanged: value + first X-derivative + theta at X=0 vs X=1.
    l_per = torch.mean((psi1 - psi0) ** 2) + torch.mean((d1 - d0) ** 2) + torch.mean((th1 - th0) ** 2)
    # Monitor (not a loss term): the actual seam jumps, so a run can report
    # "periodicity holds to |dpsi|=..." instead of only w_per=0.
    try:
        model._per_psi_max = float(torch.max(torch.abs(psi1 - psi0)).detach())
        model._per_dpsi_max = float(torch.max(torch.abs(d1 - d0)).detach())
    except Exception:  # noqa: BLE001
        pass

    x_bc, y0, y1 = aux["bc"]
    psi_l, th_l, _ = model(x_bc, y0, eps)
    psi_m, th_m, _ = model(x_bc, y1, eps)
    l_p = torch.mean((psi_l - cfg.phi_oil) ** 2) + torch.mean((psi_m - cfg.phi_mud) ** 2)
    full_film = bool(getattr(cfg, "full_film", False)) or bool(getattr(model, "full_film", False))
    if full_film:
        # Full-film forward returns theta == 1 and F == 1 identically, so both
        # the boundary-liquid term (1-theta)^2 and the complementarity
        # Psi(1-theta) are exact zeros with zero gradient.  Mask them instead
        # of paying for reductions of zeros; they come back automatically in
        # the F-Phi branch.
        l_th = torch.zeros((), dtype=psi.dtype, device=psi.device)
        l_cav = torch.zeros((), dtype=psi.dtype, device=psi.device)
    else:
        l_th = torch.mean((1.0 - th_l) ** 2) + torch.mean((1.0 - th_m) ** 2)
        # Ψ(1−θ) = [ε softplus(Φ/ε)]·[ε softplus(−Φ/ε)], which vanishes as Φ moves
        # off the switch and is O(ε²) at it. The parameterisation already satisfies the
        # complementarity structure, so this is the ε-softening nudge, not the driver;
        # it always uses the derived Ψ and θ, never a raw head output.
        l_cav = torch.mean((psi * (1.0 - theta)) ** 2)
    parts = {"pde": l_pde, "per": l_per, "bc": l_p, "theta": l_th,
             "cav": l_cav}
    # ∂(L^{1/3})/∂θ = L^{-2/3}/3 · ∂L/∂θ. The factor is detached and floored:
    # at L = 0 the analytic factor is infinite, and the periodic loss is ~0 by
    # construction of the Fourier features.
    pde_weight = float(getattr(cfg, "pde_weight", 0.0))
    if weights is not None and pde_weight > 0.0:
        # Rom-style phase-fixed weights: pde is the reference; the auxiliary
        # terms keep the weights fixed at the phase start.
        total = pde_weight * l_pde
        total = total + sum(float(weights.get(name, 0.0)) * parts[name]
                            for name in ("per", "bc", "theta", "cav"))
    elif pde_weight > 0.0:
        total = pde_weight * l_pde
        total = total + sum(_cube_root(parts[name]) for name in ("per", "bc", "theta", "cav"))
    else:
        total = sum(_cube_root(parts[name]) for name in ("pde", "per", "bc", "theta", "cav"))
    # Track the *target* residual (ramp = 1), not the ramped one: during the opening
    # pass the equation is moving, so only the target is comparable step to step and
    # to the gate. res_target equals res exactly whenever the ramp is 1.
    return total, parts, res_target.detach(), psi.detach(), theta.detach()


def _cube_root(value: torch.Tensor) -> torch.Tensor:
    # L^{-2/3}/3 diverges as L → 0. After the axial residual is already tiny that
    # factor is ~10^4, every step is clipped, and tanh saturates before the
    # texture update. Cap the multiplier.
    scale = torch.pow(value.detach().clamp_min(1.0e-8), -2.0 / 3.0) / 3.0
    return torch.clamp(scale, max=10.0) * value


class _Adam:
    """Adam without torch.optim.

    This environment's torch.optim import pulls a broken torch.onnx package
    (an empty exporter/__init__.py shadows exporter.py). The update itself is
    the standard bias-corrected Adam step.
    """

    def __init__(self, params, lr: float, grad_clip: float = 0.0):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.grad_clip = float(grad_clip)
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1.0e-8
        with torch.no_grad():
            if self.grad_clip > 0.0:
                sq = None
                for p in self.params:
                    if p.grad is None:
                        continue
                    s = (p.grad.detach() ** 2).sum()
                    sq = s if sq is None else sq + s
                if sq is not None:
                    total = float(torch.sqrt(sq))
                    if total > self.grad_clip:
                        scale = self.grad_clip / total
                        for p in self.params:
                            if p.grad is not None:
                                p.grad.mul_(scale)
            for p, m, v in zip(self.params, self.m, self.v):
                if p.grad is None:
                    continue
                g = p.grad
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                mhat = m / (1.0 - b1 ** self.t)
                vhat = v / (1.0 - b2 ** self.t)
                p.add_(mhat / (vhat.sqrt() + eps), alpha=-self.lr)


def _psi_stats(psi: torch.Tensor, shape: tuple[int, int]) -> tuple[float, float]:
    grid = psi.detach().reshape(shape)
    return float(grid.max()), float(grid.std(dim=1).mean())


def _theta_stats(theta: torch.Tensor) -> tuple[float, float]:
    """theta_min and the cavitated fraction (theta < 0.5), the direct cavitation
    read-out. theta == 1 everywhere means no cavitation at all."""
    flat = theta.detach().reshape(-1)
    return float(flat.min()), float((flat < 0.5).double().mean())


def _log_step(
    label: str,
    step: int,
    steps: int,
    total,
    parts,
    eps: float,
    lr: float,
    psi_max: float,
    psi_std_x: float,
    res_scaled: float,
    grad_norm: float,
    theta_min: float,
    cav_frac: float,
):
    terms = " ".join(f"L_{name}={float(value):.3e}" for name, value in parts.items())
    print(
        f"{label} step {step + 1}/{steps} loss={float(total):.3e} {terms} "
        f"eps={eps:.3e} lr={lr:.3e} psi_max={psi_max:.3e} psi_std_x={psi_std_x:.3e} "
        f"res_scaled={res_scaled:.3e} grad_norm={grad_norm:.3e} "
        f"theta_min={theta_min:.4f} cav={cav_frac * 100:.1f}%",
        flush=True,
    )


def train_inner(
    model: LipPINN,
    cfg: Config,
    h: np.ndarray,
    angle: np.ndarray,
    mu: float,
    steps: int,
    device: str,
    label: str = "inner",
    anneal: bool = True,
    lr_fixed: float | None = None,
    eps_from: float | None = None,
    eps_to: float | None = None,
    lr_from: float | None = None,
    lr_to: float | None = None,
    stop_res: float | None = None,
    angle_prev: np.ndarray | None = None,
    ramp_from: float = 1.0,
    ramp_to: float = 1.0,
    xi_scale: float = 1.0,
):
    pack = _stack(cfg, h, angle, device, angle_prev=angle_prev, shear_ramp0=ramp_from)
    extra_colloc = getattr(model, "_colloc_extra", None)
    pde_pack = _augment_pack(pack, extra_colloc, cfg)
    n_base = int(pde_pack.get("n_base", pde_pack["x"].shape[0]))
    if n_base != pde_pack["x"].shape[0]:
        print(f"{label} colloc: {pde_pack['x'].shape[0] - n_base} extra PDE points "
              f"(base {n_base})", flush=True)
    ramp = pack["fields"]["shear_ramp"]
    # Early-stop floor for this pass. Defaults to the tight res_tol, but the outer
    # loop passes post_tilt_res_gate once the texture has tilted: that is the
    # residual the run has *declared* acceptable for proceeding, so grinding a
    # full pass below it is pure waste. This was the 80%-of-runtime bug: after the
    # tilt, res settles near 9.7e-3, which is below the 2e-2 gate the outer loop
    # uses to advance, yet above res_tol=1e-3, so every one of the 8 passes ran to
    # completion while pass-to-pass improvement was ~0 (ratio 1.004 measured).
    gate_res = cfg.res_tol if stop_res is None else float(stop_res)
    model.set_bounds(cfg.phi_oil, cfg.phi_mud)
    model.to(device)
    lr0 = cfg.lr_start if lr_from is None else lr_from
    lr1 = cfg.lr_end if lr_to is None else lr_to
    opt = _Adam(model.parameters(), lr=lr0,
                grad_clip=float(getattr(cfg, "grad_clip", 0.0)))
    last = None
    every = cfg.log_every
    trace = []
    xi = cfg.xi(mu) * xi_scale
    xi_target = cfg.xi(mu)
    best_res = float("inf")
    best_snap = None
    best_last = None
    best_ramp = float(ramp_to)
    blew_up = False
    eps_target = cfg.eps_end if eps_to is None else eps_to
    balance_weights = None
    if getattr(cfg, "loss_balance", "cube") == "rom" and float(getattr(cfg, "pde_weight", 0.0)) > 0.0:
        eps_balance = ((cfg.eps_start if eps_from is None else eps_from)
                       if anneal else eps_target)
        _, parts0, _, _, _ = _losses(model, pde_pack, cfg, mu, eps_balance, xi_scale,
                                    aux_pack=pack)
        _terms = (("per", "bc") if (getattr(cfg, "full_film", False)
                                   or getattr(model, "full_film", False))
                  else ("per", "bc", "theta", "cav"))
        balance_weights = balance_loss_weights(
            parts0,
            cfg.balance_w_min, cfg.balance_w_max, cfg.balance_floor_ratio,
            terms=_terms)
        wstr = " ".join(f"w_{k}={v:.3e}" for k, v in balance_weights.items())
        print(f"{label} balance(rom): L_pde={float(parts0['pde']):.3e} {wstr}", flush=True)
        del parts0
    rebalance_every = int(getattr(cfg, "rebalance_every", 0))
    ema_parts = None
    _blow_min = int(getattr(cfg, "blow_min_steps", 50))
    _blow_factor = float(getattr(cfg, "blow_factor", 30.0))
    for step in range(steps):
        if anneal:
            frac = step / max(steps - 1, 1)
            lr = lr0 + (lr1 - lr0) * frac
            eps0 = cfg.eps_start if eps_from is None else eps_from
            eps = eps0 + (eps_target - eps0) * frac
        else:
            lr = lr1 if lr_fixed is None else lr_fixed
            eps = eps_target
        # Continue the post-tilt shear source in over this pass. ramp_from is the
        # value the last pass reached (1 once the source is fully committed), so a
        # blown-up opening pass resumes from where it stopped instead of re-stepping
        # the source from 0. Every non-opening pass runs ramp_from = ramp_to = 1,
        # which makes the residual bit-for-bit the old one.
        if ramp_to != ramp_from or ramp_to != 1.0:
            ramp.fill_(ramp_from + (ramp_to - ramp_from) * ((step + 1) / max(steps, 1)))
        opt.lr = lr
        opt.zero_grad()
        total, parts, res, psi, theta = _losses(model, pde_pack, cfg, mu, eps, xi_scale,
                                                weights=balance_weights, aux_pack=pack)
        if (rebalance_every > 0 and balance_weights is not None
                and step > 0 and step % rebalance_every == 0):
            # Rom's phase-fixed weights drift quickly under Adam + LR annealing
            # (the BC share fell from 100% to 1.4% within 250 steps).  Re-balance
            # every `rebalance_every` steps on an EMA of the raw losses.
            _cur = {k: float(v.detach()) for k, v in parts.items()}
            if ema_parts is None:
                ema_parts = dict(_cur)
            else:
                ema_parts = {k: 0.9 * ema_parts[k] + 0.1 * _cur[k] for k in _cur}
            _pt = {k: torch.tensor(v, dtype=torch.float64) for k, v in ema_parts.items()}
            balance_weights = balance_loss_weights(
                _pt,
                cfg.balance_w_min, cfg.balance_w_max, cfg.balance_floor_ratio,
                terms=_terms)
        if not torch.isfinite(total):
            blew_up = True
            if best_snap is not None:
                model.load_state_dict(best_snap)
                last = best_last
                ramp.fill_(best_ramp)
                print(f"{label} non-finite loss at step {step + 1}; restore best res={best_res:.3e}", flush=True)
                break
            raise RuntimeError(f"non-finite loss at inner step {step}")
        res_gate = res
        res_scaled = float(torch.max(torch.abs(res_gate)).item() / (6.0 * xi))
        if res_scaled < best_res:
            best_res = res_scaled
            best_snap = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_last = (parts, res, psi, theta, eps)
            best_ramp = float(ramp)
        elif (best_res < 1.0 and step >= _blow_min
              and res_scaled > max(1.0, _blow_factor * best_res)):
            blew_up = True
            model.load_state_dict(best_snap)
            last = best_last
            ramp.fill_(best_ramp)
            print(
                f"{label} residual blew up to {res_scaled:.3e} at step {step + 1}; "
                f"restore best res={best_res:.3e} and stop this pass",
                flush=True,
            )
            break
        due = step == 0 or step == steps - 1 or (every > 0 and (step + 1) % every == 0) or res_scaled <= gate_res
        if res_scaled <= gate_res:
            psi_max, psi_std_x = _psi_stats(psi[:n_base], pack["shape"])
            theta_min, cav_frac = _theta_stats(theta[:n_base])
            _log_step(label, step, steps, total, parts, eps, lr, psi_max, psi_std_x, res_scaled, 0.0,
                      theta_min, cav_frac)
            trace.append({
                "step": step + 1,
                "steps": steps,
                "loss": float(total),
                "L_pde": float(parts["pde"]),
                "L_per": float(parts["per"]),
                "L_bc": float(parts["bc"]),
                "L_theta": float(parts["theta"]),
                "L_cav": float(parts["cav"]),
                "eps": float(eps),
                "lr": float(lr),
                "psi_max": psi_max,
                "psi_std_x": psi_std_x,
                "res_scaled": res_scaled,
                "grad_norm": 0.0,
                "theta_min": theta_min,
                "cav_frac": cav_frac,
            })
            last = (parts, res, psi, theta, eps)
            print(f"{label} residual {res_scaled:.3e} met {gate_res:.3e}; stop this pass", flush=True)
            break
        total.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if due:
            psi_max, psi_std_x = _psi_stats(psi[:n_base], pack["shape"])
            theta_min, cav_frac = _theta_stats(theta[:n_base])
            _log_step(label, step, steps, total, parts, eps, lr, psi_max, psi_std_x, res_scaled, grad_norm,
                      theta_min, cav_frac)
            trace.append({
                "step": step + 1,
                "steps": steps,
                "loss": float(total),
                "L_pde": float(parts["pde"]),
                "L_per": float(parts["per"]),
                "L_bc": float(parts["bc"]),
                "L_theta": float(parts["theta"]),
                "L_cav": float(parts["cav"]),
                "eps": float(eps),
                "lr": float(lr),
                "psi_max": psi_max,
                "psi_std_x": psi_std_x,
                "res_scaled": res_scaled,
                "grad_norm": grad_norm,
                "theta_min": theta_min,
                "cav_frac": cav_frac,
            })
        opt.step()
        last = (parts, res, psi, theta, eps)
    steps_ran = int(trace[-1]["step"]) if trace else 0
    # Polish only when the pass actually completed its source ramp and kept its own
    # weights. Pinning the ramp to 1 after a blow-up restore would polish the wrong
    # equation (the restored weights live at best_ramp), which is exactly the jump
    # this continuation exists to remove. Non-opening passes always have
    # ramp_from = ramp_to = 1, so this is a no-op change for them.
    finished_ramp = float(ramp) >= ramp_to - 1.0e-9
    # Skip polish when the pass already met res_tol on the first evaluation.
    if (
        cfg.lbfgs_steps > 0
        and last is not None
        and steps_ran > 1
        and not blew_up
        and finished_ramp
    ):
        # Adam coarse search, then short L-BFGS polish (theory training schedule).
        # Keep the ε left by Adam so an open/mid anneal is not suddenly hardened.
        eps_lbfgs = float(last[4])
        try:
            opt_l = torch.optim.LBFGS(
                model.parameters(), max_iter=cfg.lbfgs_steps, history_size=20, line_search_fn="strong_wolfe"
            )
        except ImportError as exc:
            print(f"L-BFGS skipped: torch.optim failed to import ({exc}).", flush=True)
        else:
            print(f"{label} L-BFGS polish {cfg.lbfgs_steps} iters (eps={eps_lbfgs:g})", flush=True)

            def closure():
                opt_l.zero_grad()
                total, parts, res, psi, theta = _losses(model, pde_pack, cfg, mu, eps_lbfgs, xi_scale,
                                                        weights=balance_weights, aux_pack=pack)
                total.backward()
                return total

            opt_l.step(closure)
            tail = _losses(model, pde_pack, cfg, mu, eps_lbfgs, xi_scale,
                           weights=balance_weights, aux_pack=pack)
            last = (tail[1], tail[2], tail[3], tail[4], eps_lbfgs)
    parts, res, psi, theta, eps = last
    shape = pack["shape"]
    xi = cfg.xi(mu)
    res_np = res[:n_base].cpu().numpy().reshape(shape)
    psi_np = psi[:n_base].cpu().numpy().reshape(shape)
    theta_np = theta[:n_base].cpu().numpy().reshape(shape)
    # shape is (n_y, n_x) because meshgrid indexing xy with y varying on axis 0? 
    # np.meshgrid(x, y, indexing="xy") gives xx.shape = (len(y), len(x)). Yes (n_y, n_x).
    report = {name: float(val.detach().cpu()) for name, val in parts.items()}
    if balance_weights is not None:
        report["balance"] = dict(balance_weights)
    report["res_scaled"] = float(np.max(np.abs(res_np)) / (6.0 * xi))
    report["res_scaled_target"] = float(np.max(np.abs(res_np)) / (6.0 * xi_target))
    report["xi_scale"] = float(xi_scale)
    report["cav_scaled"] = float(np.max(np.abs(psi_np * (1.0 - theta_np))) / max(np.max(psi_np), 1.0e-8))
    report["eps"] = float(eps)
    report["psi_max"] = float(np.max(psi_np))
    report["psi_std_x"] = float(np.mean(np.std(psi_np, axis=1)))
    report["theta_min"] = float(np.min(theta_np))
    report["cav_frac"] = float(np.mean(theta_np < 0.5))
    report["blew_up"] = bool(blew_up)
    report["steps_ran"] = int(steps_ran)
    # Shear-source continuation reached *by the weights that are kept* (1.0 = fully
    # committed). A blown-up pass restores its best snapshot and its ramp, so the
    # outer loop re-enters from exactly there instead of re-stepping the source.
    report["shear_ramp"] = float(best_ramp)
    rounds = int(getattr(model, "_colloc_rounds", 0))
    if (cfg.adaptive_colloc and not blew_up
            and steps_ran >= cfg.colloc_min_steps
            and rounds < cfg.colloc_max_rounds):
        if pack["fields"].get("textured", False):
            print(f"{label} colloc refine skipped (textured branch)", flush=True)
        else:
            old_n = 0 if extra_colloc is None else len(extra_colloc)
            new_extra = refine_collocation(model, cfg, pack, float(eps), extra_colloc)
            model._colloc_extra = new_extra
            model._colloc_rounds = rounds + 1
            print(f"{label} colloc refine {rounds + 1}/{cfg.colloc_max_rounds}: "
                  f"{old_n} -> {len(new_extra)} extra points", flush=True)
    report["colloc_rounds"] = int(getattr(model, "_colloc_rounds", 0))
    _extra_now = getattr(model, "_colloc_extra", None)
    report["colloc_extra"] = 0 if _extra_now is None else int(len(_extra_now))
    return {
        "psi": psi_np,
        "theta": theta_np,
        "report": report,
        "trace": trace,
    }


def axial_pressure(psi: np.ndarray, cfg: Config) -> np.ndarray:
    """Circumferential mean of the dimensional film pressure."""
    return psi.mean(axis=1) * cfg.delta_p + cfg.p_cav


def axial_derivative_means(psi: np.ndarray, cfg: Config):
    """X-mean of ∂Ψ/∂X and ∂Ψ/∂Y on the dimensionless grid."""
    n_y, n_x = psi.shape
    x = np.linspace(0.0, 1.0, n_x, endpoint=False)
    # Periodic derivative in X.
    dx = 1.0 / n_x
    dpsi_dx = (np.roll(psi, -1, axis=1) - np.roll(psi, 1, axis=1)) / (2.0 * dx)
    y = np.linspace(0.0, 1.0, n_y)
    dpsi_dy = np.gradient(psi, y, axis=0)
    return dpsi_dx.mean(axis=1), dpsi_dy.mean(axis=1), x
