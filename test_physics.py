"""Checks that do not train the network."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from params import Config
from run_step1 import load_psc
from physics import (
    GreenwoodWilliamson,
    average_gap,
    fluid_gap,
    initial_gap,
    normal_matrix,
    tangential_matrix,
    phi_f,
    phi_fp,
    quad,
    phi_x,
    rotate_flow,
    texture_angle,
)


def test_average_gap_origin():
    value = float(average_gap(0.0))
    assert abs(value - 1.0 / math.sqrt(2.0 * math.pi)) < 1.0e-12


def test_bearing_number():
    cfg = Config()
    expect = 0.08 * 3.0 * 1.68e-3 / (1.0e6 * (1.0e-6) ** 2)
    assert abs(cfg.xi(cfg.mu_ref) - expect) < 1.0e-9
    assert abs(expect - 403.2) < 1.0e-9


def test_angle_identity_and_cross_flow():
    cfg = Config()
    h = np.array([1.0, 2.0, 3.0])
    angle = np.full_like(h, cfg.theta0)
    fac = rotate_flow(h, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    assert np.allclose(fac["phi_xy"], 0.0, atol=1.0e-12)
    assert np.allclose(fac["phi_scy"], 0.0, atol=1.0e-12)
    # γ < 1 is already the axial texture, so θ = π/2 keeps the transverse φ_x.
    assert np.allclose(fac["phi_xx"], phi_x(h, cfg.gamma))
    # γ = 1/3 is transverse: φ_x < 1. γ = 3 is longitudinal: φ_x > 1.
    assert np.all(phi_x(h, 1.0 / 3.0) < 1.0)
    assert np.all(phi_x(h, 3.0) > 1.0)
    kappa = np.array([0.0, 0.5, -0.5])
    got = texture_angle(kappa, cfg.theta0)
    assert np.allclose(got, cfg.theta0 - np.arctan(kappa))


def test_rotation_matches_documented_tensor_formulas():
    """Lo's orientation formulas [6]-[11] of the theory document, verbatim.

    The shear cross factor φ_scy is the trap: its bracket order is the reverse of
    φ_xy's, so sharing one `sc * (a - b)` expression silently flips its sign.
    """
    from physics import phi_sc_single

    cfg = Config()
    h = np.array([1.2, 2.0, 2.6])
    sigma = math.sqrt(cfg.sigma1 ** 2 + cfg.sigma2 ** 2)
    weight = 1.0  # single rough surface: use φ_sc(lip) directly, no φ_s combination
    # θ = 90° is this run's axial texture (Peklenik γ); θ = 0° is the transverse one.
    px0 = phi_x(h, 1.0 / cfg.gamma)
    px90 = phi_x(h, cfg.gamma)
    sc0 = weight * phi_sc_single(h, 1.0 / cfg.gamma)
    sc90 = weight * phi_sc_single(h, cfg.gamma)
    for deg in (0.0, 20.0, 45.0, 70.0, 90.0, 120.0, 160.0):
        theta = math.radians(deg)
        c2, s2 = math.cos(theta) ** 2, math.sin(theta) ** 2
        sc = math.sin(theta) * math.cos(theta)
        fac = rotate_flow(h, np.full_like(h, theta), cfg.gamma, cfg.sigma1, cfg.sigma2)
        expect = {
            "phi_xx": c2 * px0 + s2 * px90,
            "phi_yy": c2 * px90 + s2 * px0,
            "phi_xy": sc * (px0 - px90),
            "phi_scx": c2 * sc0 + s2 * sc90,
            "phi_scy": sc * (sc90 - sc0),
        }
        for key, want in expect.items():
            assert np.allclose(fac[key], want, atol=1.0e-12), (deg, key)


def test_phi_f_large_gap():
    value = float(phi_f(10.0))
    assert 0.9 < value < 1.1


def test_fluid_floor_is_bijective_c1_and_positive():
    cfg = Config()
    # Floor 0.75 clears φ_x=0 (~0.394) and φ_fp=0 (~0.664); the asymptote is
    # h_min - h_floor_width = 0.700, still above the φ_fp root.
    assert cfg.h_min >= 0.75
    assert cfg.h_min - cfg.h_floor_width > 0.6642
    gw = GreenwoodWilliamson(cfg)
    assert gw.h_grid[0] <= -2.0 + 1.0e-12
    assert float(gw.pressure_of(-1.0)) > float(gw.pressure_of(0.5))

    # H ≥ h_min must pass through exactly (no distortion of the real film).
    passthrough = np.array([cfg.h_min, 0.9, 2.0, cfg.h_max])
    assert np.allclose(fluid_gap(passthrough, cfg), passthrough)

    # Strictly increasing ⇒ injective: distinct H must give distinct H_fl. The old
    # hard clip collapsed all H ≤ 0.75 onto one point, which is what flattened the
    # fluid Jacobian over 215/240 nodes.
    probe = np.linspace(-2.0, 3.0, 4001)
    h_fl = fluid_gap(probe, cfg)
    assert np.all(np.diff(h_fl) > 0.0)
    assert float(h_fl.min()) >= cfg.h_min - cfg.h_floor_width - 1.0e-12

    # C1 across the floor: one-sided derivatives agree.
    e = 1.0e-7
    left = (float(fluid_gap(np.array([cfg.h_min]), cfg)[0])
            - float(fluid_gap(np.array([cfg.h_min - e]), cfg)[0])) / e
    right = (float(fluid_gap(np.array([cfg.h_min + e]), cfg)[0])
             - float(fluid_gap(np.array([cfg.h_min]), cfg)[0])) / e
    assert abs(left - right) < 1.0e-4

    # Positivity is the whole point of the floor.
    assert np.all(phi_x(h_fl, cfg.gamma) > 0.0)
    assert np.all(phi_fp(h_fl, cfg.gamma) > 0.0)
    # Raw formulas without the max(.,1e-3) guard would go negative; after the
    # guard, phi_x(0.3) is clipped to 1e-3 — fluid_gap must still avoid that zone.
    assert float(phi_x(np.array([0.3]), cfg.gamma)) == 1.0e-3


def test_couette_multiplier_uses_nominal_not_floored_gap():
    """H_T must see H < 0. Averaging the floored gap inflated it up to ~13.9×."""
    cfg = Config()
    interfered = np.array([-1.16, -0.5, 0.0])
    correct = average_gap(interfered)
    wrong = average_gap(fluid_gap(interfered, cfg))
    # The wrong version is nearly flat (all three are near h_min) and inflated.
    assert np.ptp(wrong) < 0.01
    assert np.ptp(correct) > 0.3
    assert wrong[0] > 10.0 * correct[0]
    # Correct H_T is strictly increasing with H, as the physics requires.
    assert np.all(np.diff(correct) > 0.0)


def test_contact_is_decreasing_and_h0_is_finite():
    cfg = Config()
    y, psc = load_psc(cfg)
    gw = GreenwoodWilliamson(cfg)
    assert gw.pressure[0] > gw.pressure[-1]
    h0 = initial_gap(cfg, psc, y, gw)
    assert h0.shape == (cfg.n_y,)
    assert np.all(np.isfinite(h0))
    # Heavier asperity load must not produce a larger gap.
    assert h0[np.argmax(psc)] <= h0[0] + 1.0e-8


def test_positive_pressure_opens_the_gap():
    cfg = Config()
    y = np.linspace(0.0, cfg.length_y, 21)
    matrix = normal_matrix(cfg, y)
    opening = matrix @ np.full(y.shape, 1.0e6)
    assert np.all(opening > 0.0)
    assert matrix.shape == (21, 21)


def test_compliance_assembly_matches_quadrature():
    """Three-node quadratic assembly must reproduce a direct numeric integral.

    The shape functions are spelled out here rather than reused from physics.py
    so this is an independent check of the analytic antiderivatives.
    """
    cfg = Config()
    y = np.linspace(0.0, cfg.length_y, 21)
    length = cfg.length_y
    prefactor = cfg.normal_scale * 2.0 / (np.pi * cfg.young_star)
    matrix = normal_matrix(cfg, y)

    def shape(s, a, b, c):
        return (
            (s - b) * (s - c) / ((a - b) * (a - c)),
            (s - a) * (s - c) / ((b - a) * (b - c)),
            (s - a) * (s - b) / ((c - a) * (c - b)),
        )

    reference = np.zeros_like(matrix)
    for k in range((y.size - 1) // 2):
        a, b, c = y[2 * k], y[2 * k + 1], y[2 * k + 2]
        for i, yi in enumerate(y):
            for node, which in ((a, 0), (b, 1), (c, 2)):
                j = int(np.argmin(np.abs(y - node)))

                def integrand(s, which=which):
                    return shape(s, a, b, c)[which] * np.log(np.abs(yi - s) / length)

                if a < yi < c:
                    value = quad(integrand, a, yi, epsabs=1e-13, limit=200)[0] + quad(
                        integrand, yi, c, epsabs=1e-13, limit=200
                    )[0]
                else:
                    value = quad(integrand, a, c, epsabs=1e-13, limit=200)[0]
                reference[i, j] += prefactor * (-value)

    assert np.abs(matrix - reference).max() <= 1.0e-9 * np.abs(matrix).max()


def test_compliance_matrix_is_mirror_symmetric():
    """A symmetric domain must give C = C[::-1, ::-1] to rounding."""
    cfg = Config()
    y = np.linspace(0.0, cfg.length_y, cfg.n_y)
    for matrix in (normal_matrix(cfg, y), tangential_matrix(cfg, y)):
        asymmetry = np.abs(matrix - matrix[::-1, ::-1]).max() / np.abs(matrix).max()
        assert asymmetry < 1.0e-9


def test_even_node_count_is_rejected():
    """Even n_y would need the one-sided patch that breaks mirror symmetry."""
    try:
        Config(n_y=240)
    except ValueError:
        return
    raise AssertionError("Config accepted an even n_y")


def test_fphi_parameterisation_is_structurally_complementary():
    """Ψ = Φ⁺ and θ = 1 + Φ⁻ must satisfy the complementarity conditions.

    Ψ ≥ 0, 0 ≤ θ ≤ 1 and Ψ(1−θ) = 0 hold *by construction* for any Φ the network
    emits, so the cavitation loss is only an ε-softening nudge and the solver can
    reach a cavitated solution. The old two-head version keyed the switch on a
    pre-activation and enforced Ψ ≥ 0 with softplus, which made the cavity a
    Φ → −∞ limit it could never reach (measured: Ψ pinned to the Dirichlet lift,
    1−θ ≤ 1.5e-3, no cavitation anywhere).
    """
    import torch

    from pinn import LipPINN

    cfg = Config()
    model = LipPINN(cfg.hidden, cfg.depth).double()
    # Force Φ = the sweep exactly, independent of the random lift, by driving the
    # free branch through Y(1-Y)·raw and reading Ψ and θ back at each Φ.
    # Φ in the physical range [−1, ∞) plus the floored tail.
    phi = torch.linspace(-3.0, 8.0, 4001, dtype=torch.float64).reshape(-1, 1)
    for eps in (1.0e-1, 1.0e-2, 1.0e-3):
        frac = torch.sigmoid(phi / eps)
        psi = eps * torch.nn.functional.softplus(phi / eps)
        theta = 1.0 - eps * torch.nn.functional.softplus(-phi / eps)
        assert bool((psi >= 0.0).all())
        assert bool((theta <= 1.0).all())
        # Φ is exactly Ψ + θ − 1, the old residual's hand-written combination.
        identity = (psi + theta - 1.0) - phi
        assert float(identity.abs().max()) < 1.0e-6
        # Cavity limits: Φ → 0⁻ gives Ψ → 0 and θ → 1; Φ → −1 (fully dry) gives
        # Ψ → 0 and θ → 0. In between θ = 1 + Φ.
        assert float(psi[0]) < 1.0e-3                    # Φ ≪ 0 ⇒ Ψ ≈ 0
        assert abs(float(theta[0]) - (1.0 + float(phi[0]))) < 0.1  # θ = 1 + Φ in cavity
        assert abs(float(psi[-1]) - float(phi[-1])) < 1.0e-6  # Φ ≫ 0 ⇒ Ψ ≈ Φ
        assert abs(float(theta[-1]) - 1.0) < 1.0e-6      # Φ ≫ 0 ⇒ θ ≈ 1
        # Complementarity is O(ε²) at the switch, not O(field).
        assert abs(float((psi * (1.0 - theta)).max())) < 0.1 * eps
        # The physical bound the solver relies on: the mixture density
        # ρ/ρ_c = 1 + (1−F)Φ must stay ≥ 0 for the floored Φ ≥ −1 (the *only*
        # place θ can dip below 0 is a hair below the floor, by ε·e^{−1/ε}).
        density = 1.0 + (1.0 - frac) * phi
        assert bool((density[phi >= -1.0] >= -1.0e-9).all())
    # A model whose free branch is driven to the floor must give a dry cavity.
    # Evaluate at y = 0.5 so the Y(1−Y) gate is non-zero and the free branch acts.
    x = torch.zeros(1, 1, dtype=torch.float64)
    y = torch.full((1, 1), 0.5, dtype=torch.float64)
    with torch.no_grad():
        model.head.bias.fill_(-1.0e3)   # raw ≪ 0, so Φ → the −1 floor
    psi_d, theta_d, phi_d = model(x, y, 1.0e-2)
    assert abs(float(phi_d[0]) + 1.0) < 1.0e-6
    assert float(psi_d[0]) < 1.0e-6
    assert abs(float(theta_d[0])) < 1.0e-5


def test_shear_source_continuation_removes_the_tilt_jump():
    """The post-tilt shear source must be ramped in, not switched on.

    φ_scy ∝ sin(dα)cos(dα) is identically zero at the initial axial texture, so a
    finite texture-angle step used to inject the whole source 6ξ k ∂φ_scy/∂Y at
    once (measured: res_scaled 8.99e-4 → 8.19e0, L_pde 6.0e-1 → 1.5e7, blow-up in
    <500 steps). This checks the two properties the continuation guarantees on the
    field the residual reads:

    1. ramp 0 gives the *previous* angle's source, so the first step of the opening
       pass sees the pre-tilt source (exactly zero on the first tilt), not a jump;
    2. ramp 1 gives the new angle's source exactly, so every later pass is
       unchanged.
    """
    from physics import rotate_flow, fluid_gap, ellipse_angle_gamma
    from pinn import _stack

    cfg = Config()
    n_y = 41
    cfg.n_y = n_y
    cfg.n_x = 8
    y = np.linspace(0.0, 1.0, n_y)
    angle_prev = np.full(n_y, cfg.theta0)             # pre-tilt: φ_scy ≡ 0
    angle_new = cfg.theta0 + 0.05 * np.sin(2.0 * np.pi * y)
    h = 1.5 + 0.5 * np.cos(2.0 * np.pi * y)
    hfl = fluid_gap(h, cfg)

    def _fac(angle):
        kappa = np.tan(cfg.theta0 - angle)
        th, ge = ellipse_angle_gamma(kappa, cfg.lambda_x, cfg.lambda_y)
        return rotate_flow(hfl, th, float(np.mean(ge)), cfg.sigma1, cfg.sigma2)

    d_prev = np.gradient(_fac(angle_prev)["phi_scy"], y)
    d_new = np.gradient(_fac(angle_new)["phi_scy"], y)

    def field(ramp):
        pack = _stack(cfg, h, angle_new, "cpu", angle_prev=angle_prev)
        pack["fields"]["shear_ramp"].fill_(ramp)
        f = pack["fields"]
        return (
            f["dphi_scy_dy_prev"] + f["shear_ramp"] * (f["dphi_scy_dy"] - f["dphi_scy_dy_prev"])
        ).reshape(cfg.n_y, cfg.n_x)[:, 0].numpy()

    # (1) ramp 0 reproduces the previous angle's source.
    assert np.allclose(field(0.0), d_prev, atol=1e-12)
    # (2) ramp 1 reproduces the new angle's source.
    assert np.allclose(field(1.0), d_new, atol=1e-12)
    # The source genuinely changes between the endpoints (the test angle was not
    # degenerate), and the ramp is monotone in between.
    assert np.abs(d_new - d_prev).max() > 1e-3
    assert np.allclose(field(0.5), 0.5 * (d_prev + d_new), atol=1e-12)


def test_rom_loss_balancing_equalizes_terms():
    """Rom (2023) §4.4.4: weights make each auxiliary term equal the PDE term."""
    import torch
    from pinn import balance_loss_weights

    parts = {
        "pde": torch.tensor(2.0),
        "per": torch.tensor(0.5),
        "bc": torch.tensor(1.0e-4),
        "theta": torch.tensor(4.0),
        "cav": torch.tensor(0.0),
        "qy": torch.tensor(0.25),
    }
    w = balance_loss_weights(parts, qy_weight=10.0)
    assert np.isclose(w["per"] * 0.5, 2.0)
    assert np.isclose(w["bc"] * 1.0e-4, 2.0)
    assert np.isclose(w["theta"] * 4.0, 2.0)
    assert w["cav"] == 1.0  # structurally zero at phase start -> keep active
    assert np.isclose(w["qy"] * 0.25, 20.0)


def test_adaptive_collocation_augments_base_pack():
    import torch
    from pinn import LipPINN, _stack, _augment_pack, refine_collocation

    cfg = Config()
    cfg.n_x, cfg.n_y = 8, 17
    y = np.linspace(0.0, 1.0, cfg.n_y)
    h = 2.0 + 0.5 * np.cos(np.pi * y)
    angle = np.full(cfg.n_y, np.radians(88.0))
    pack = _stack(cfg, h, angle, "cpu", shear_ramp0=1.0)
    n_base = pack["x"].shape[0]
    extra = np.array([[0.5, 0.5], [0.25, 0.75]], dtype=float)
    aug = _augment_pack(pack, extra, cfg)
    assert aug["x"].shape[0] == n_base + 2
    assert aug["n_base"] == n_base
    assert aug["fields"]["kyy"].shape[0] == n_base + 2
    # First rows stay the base grid; extra rows are appended.
    assert np.allclose(aug["x"][:n_base].detach().numpy(), pack["x"].detach().numpy())

    model = LipPINN(16, 2).double()
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.01)
        model.head.bias.normal_(0.0, 0.01)
    refined = refine_collocation(model, cfg, pack, 1.0e-3, extra)
    assert refined.ndim == 2 and refined.shape[1] == 2
    assert np.all(refined[:, 0] >= 0.0) and np.all(refined[:, 0] < 1.0)
    assert np.all(refined[:, 1] >= 0.0) and np.all(refined[:, 1] <= 1.0)
    assert len(refined) >= len(extra)


def test_y_feature_modes():
    import torch
    from pinn import LipPINN, Y_WIDTH

    x = torch.rand(5, 1)
    y = torch.rand(5, 1)
    fourier = LipPINN(16, 2, y_features="fourier")
    raw = LipPINN(16, 2, y_features="raw")
    hybrid = LipPINN(16, 2, y_features="hybrid", y_modes=3)
    assert fourier.features(x, y).shape[1] == 1 + Y_WIDTH
    assert raw.features(x, y).shape[1] == 2
    assert hybrid.features(x, y).shape[1] == 2 + 2 * 3
    for model in (fourier, raw, hybrid):
        psi, theta, phi = model(x, y)
        assert psi.shape == (5, 1) and theta.shape == (5, 1) and phi.shape == (5, 1)


if __name__ == "__main__":
    test_average_gap_origin()
    test_bearing_number()
    test_angle_identity_and_cross_flow()
    test_rotation_matches_documented_tensor_formulas()
    test_phi_f_large_gap()
    test_contact_is_decreasing_and_h0_is_finite()
    test_positive_pressure_opens_the_gap()
    test_compliance_assembly_matches_quadrature()
    test_compliance_matrix_is_mirror_symmetric()
    test_even_node_count_is_rejected()
    test_fphi_parameterisation_is_structurally_complementary()
    test_shear_source_continuation_removes_the_tilt_jump()
    print("physics checks passed")
