"""Parameters for the step-1 hierarchical iteration.

Pressure scale, viscosity and roughness follow He et al. (2025), Table 1.
The initial gap is the linear-pressure Greenwood–Williamson inversion in
section 7.1 (11), not the pf = 0 gap.
"""

from dataclasses import dataclass
from pathlib import Path


ROOT = Path("/data/JSMCX04/BSX-PINN")
HERE = Path(__file__).resolve().parent


@dataclass
class Config:
    psc_path: Path = ROOT / "Psc.dat"
    # Node count of the FEM file itself. It is the raw export and is never
    # rewritten: the solver interpolates it onto its own y grid. Keeping the two
    # counts separate is what lets n_y be chosen for the discretisation (e.g. odd
    # so the three-node quadratic compliance assembly stays left-right symmetric)
    # without touching the FEM data.
    psc_nodes: int = 240
    # The working tree is no longer named pinn_step1; resolve the output
    # directory next to this file so a run from any copy of the project writes
    # into that copy instead of creating/using a sibling pinn_step1 tree.
    out_dir: Path = HERE / "outputs"

    # Geometry and operating point
    radius: float = 6.0                 # m
    length_x: float = 1.68e-3           # m, one circumferential period
    length_y: float = 1.68e-3           # m, contact width
    speed: float = 3.0                  # m/s
    p_oil: float = 1.0e6                # Pa
    p_mud: float = 1.1e6                # Pa
    p_cav: float = 0.0                  # Pa
    p_ref: float = 1.0e6                # Pa; Δp_ref = p_ref - p_cav
    mu_ref: float = 0.08                # Pa·s
    t_ref: float = 25.0                 # °C
    beta: float = 0.024                 # 1/K
    density: float = 890.0              # kg/m^3
    cp: float = 2000.0                  # J/(kg·K)
    h_eff: float = 200.0                # W/(m^2·K); kept for the old bulk-rise formula
    # He S10 contact-zone temperature: T-T_ref = Q/(R_v ρ C_oil + 2πR L h_c).
    # h_c is the heat transfer coefficient for the lubricant (W/(m^2·K)),
    # confirmed = 200; it is NOT the shaft thermal conductivity.
    h_c: float = 200.0                  # W/(m^2·K), He S10 heat transfer coefficient
    heat_length: float | None = 0.230          # m, L_h = 230 mm

    # Roughness. σ1 shaft, σ2 lip, matching He et al.
    sigma1: float = 0.0
    sigma2: float = 1.0e-6
    gamma: float = 1.0 / 3.0
    # He Table: roughness correlation lengths (m); gamma=lambda_x/lambda_y.
    lambda_x: float = 1.667e-6
    lambda_y: float = 5.0e-6
    theta0: float = 1.5707963267948966  # = a0, π/2: initial axial texture angle
    # 1e12 per the project source (user-verified); the old 1e11 extraction
    # makes initial_gap return H0<0 at 137/240 nodes, while 1e12 gives 0.
    # eta is not identifiable from load alone: p_asp is pinned by psc-p_f, so
    # eta only shifts which H realizes that pressure (larger eta -> larger H).
    eta: float = 1.0e12                 # 1/m^2
    asperity_radius: float = 4.0e-6     # m
    friction: float = 0.2

    # Lip rubber and shaft. He's Table: E1=210 GPa, nu1=0.29 (shaft);
    # E2=6.93 MPa, nu2=0.499 (lip). The shaft is much stiffer, so E* is
    # lip-dominated, but the combined form is used for fidelity.
    young_lip: float = 6.93e6           # Pa
    nu_lip: float = 0.499
    young_shaft: float = 210.0e9        # Pa, He Table E1
    nu_shaft: float = 0.29              # He Table nu1

    # Discretisation
    # Y input basis: "fourier" = sin/(1-cos) Y basis (default; this is the
    # architecture of the converged 5868505 full run).  "raw" and "hybrid" are
    # ablation options only; they did not converge from scratch in the tested
    # budget and are not the production model.
    y_features: str = "fourier"
    # Hybrid Y basis: number of low-frequency YFREQS to append to (x, y).
    y_modes: int = 4
    n_x: int = 64
    # n_y must be odd for the three-node quadratic compliance assembly: the
    # document's even-N rule (theory.txt item 16) patches only the trailing
    # interval, which breaks the left-right mirror symmetry of an otherwise
    # symmetric domain (measured: mirror-asymmetry 4.4e-01 at n_y=240 versus
    # 2.8e-10 at n_y=241). With odd n_y every subinterval shares endpoints and
    # the matrix satisfies C = C[::-1, ::-1] to rounding.
    n_y: int = 241

    # Outer iteration. This is a *ceiling*, not a target: the inner-residual stall
    # exit and the convergence path terminate earlier when they fire.
    #
    # 12 was far too small and is what forced the 25 h run to grind out every outer.
    # Measured on this case:
    #   * pre-tilt  the film sweep reaches film_tol in ~11 outers (16.8 -> 0.026).
    #   * after the angle step at outer 11 the shear source 6ξ k ∂φ_scy/∂Y turns on
    #     and film_inc jumps 0.026 -> 14.0. Coming back under film_tol=0.05 is a
    #     geometric decay at ratio ≈0.90/outer, i.e. ~60 more outers.
    #   * the 1D frozen-angle study (reynolds_1d.py) needs 117 outers at |κ|=0.0125
    #     and ~199 for the real frozen angle field.
    # 150 clears the post-tilt sweep with headroom while staying under the ceiling
    # the stall exit is meant to truncate.
    outer_max: int = 150
    # β multiplies the opening step ΔH = C(pf+pasp−psc)/σ. Two numbers decide
    # the usable range, both measured on this mesh (odd n_y, step-1 operating
    # point), not estimated:
    #
    #   * aggregate compliance  C·(1 MPa) = 174 σ/MPa mean, 196 σ/MPa peak
    #     (per-node diagonal C_ii is only ~3.5 σ/MPa; the log kernel's long
    #     range is what makes the aggregate 50× larger).
    #   * ∂p_asp/∂H ≈ 1.56 MPa/σ median, 3.65 MPa/σ peak.
    #
    # The film relaxation h ← h + β·C(p_f + p_asp(h) − p_sc)/σ linearises to
    # I − β·(C ∂p_asp/∂H)/σ, whose largest eigenvalue magnitude is |λ|max ≈ 327.
    # Hence
    #     linear stability (|1−βλ|<1)   β < 2/|λ|max = 0.0061
    #     monotone (no overshoot)      β ≤ 1/|λ|max = 0.0031
    # The earlier comment claimed β < ~0.013 by pairing K=150 σ/MPa with an
    # implicit |∂p_asp/∂H| ≈ 1 MPa/σ. That skips the peak stiffness and is ~2×
    # too loose: at β=0.01 one step raised the load deficit 6.8× (0.030 → 0.054);
    # at the claimed 0.013 it is 9.1×. Keep ω_h at or below the monotone bound.
    # run_step1.load_reducing_beta() additionally searches β against the GW table
    # per outer step, so this value is only the starting point of that search.
    omega_h: float = 0.003
    # Hard ceiling for the β search and for adapt_beta's growth rule. 2/|λ|max for
    # the *linearised* elastic operator is 0.0061, but the coupled (h, κ) outer loop
    # is not linear: the GW stiffness dp_asp/dH inside the contact is ~13× stiffer
    # than 1/diag(C), so a step near the linear bound overshoots nonlinearly and the
    # loop limit-cycles. Measured on the coupled surrogate (exact 1D fluid, the
    # solver's own load_reducing_beta line search), 300 outers, tail:
    #   beta_max=6e-3  kappa in [0.14, 0.47], load 3.6e-1   (limit cycle)
    #   beta_max=3e-3  kappa in [0.15, 0.30], load 4.0e-1   (limit cycle)
    #   beta_max=2e-3  kappa in [0.1938, 0.1959], load 2.1e-3  (stable, load_tol met)
    #   beta_max<=3e-4 kappa stable but load stalls ~2e-2 (too slow)
    # 2e-3 sits in the stable band with the best residual load. omega_h is the
    # *starting* value, not the ceiling.
    beta_max: float = 2.0e-3
    beta_min: float = 1.0e-4
    # Tangential under-relaxation on u_t. The traction-implied κ_eq was measured
    # (audit §8.2, frozen-h) to be a *fixed point independent of the current κ*:
    # τ_f is only ~0.1 MPa and τ_a = 0.2 p_asp does not depend on κ, so
    # κ_hat = d/dy{C_t(τ_f+τ_a)} returns the same value for κ = 0 and κ = 0.5 alike.
    # That frozen-h value is ~0.35, but it is an artefact of the over-contacted film
    # (h_min≈0.6, p_asp near the GW ceiling). In the coupled (h, κ) loop the film
    # opens to h_min≈1.15 and κ settles at ≈0.17 measured, ~11% cavity
    # (outputs/diag/kappa_h_coupled.py). ω_t = 1 injects κ_eq in one step.
    omega_t: float = 1.0
    load_tol: float = 1.0e-2
    film_tol: float = 0.05              # unrelaxed ‖ΔH‖_∞ (膜厚外环增量)
    # Convergence for the cavitated film: the unrelaxed ‖ΔH‖ is dominated by the
    # long-range compliance kernel, so the stop uses the *applied* step β·ΔH
    # and/or a relaxed film tolerance instead of film_tol=0.05.
    film_stop_tol: float = 0.5
    applied_tol: float = 2.0e-3
    # Update the tangential layer (u_t -> kappa -> angle) after every film step,
    # not only when film_inc <= film_tol (which never opens with the cavitated film).
    update_angle_every: bool = True
    # Separate gates for the front model: the outer film/angle gate stays at
    # front_stop_res (1e-2, the field's floor), while the *pass* early stop can be
    # tighter so the inner actually trains instead of stopping at step 1.
    front_pass_res: float = 2.0e-3
    # A+B convergence: load + applied step + the real film change over a window.
    # The unrelaxed film_inc is kept as a diagnostic only (compliance-kernel dominated).
    dh_tol: float = 0.05
    dh_window: int = 5
    # A flat film_inc is only evidence of *convergence* once it is already near
    # film_tol. Far above it the plateau is a step-size artefact (β pinned at
    # beta_min ⇒ applied ≈ β·film_inc ≈ 1e-4 ⇒ film_inc falls ~1%/outer), and the
    # run must re-open β rather than stop. Measured: an unguarded plateau test
    # aborted at outer 6 with film_inc = 1.30 = 26× film_tol, before the texture had
    # even tilted (κ ≡ 0), so no physical work had been done. Only allow the tail
    # stall exit within this many film_tol of the target.
    tail_stall_horizon: float = 4.0     # plateau exit only if film_inc ≤ this × film_tol
    # ‖Ψ^{n+1}−Ψ^n‖_∞ with Ψ already normalised by Δp, so it is a fraction of the
    # Dirichlet span. That span is only p_oil/p_ref=1.00 -> p_mud/p_ref=1.10, i.e.
    # 0.10, and the whole field sits in Ψ∈[1.000, 1.156] (measured). A tolerance of
    # 0.05 was therefore 31% of the entire field, i.e. no convergence test at all:
    # it "passed" at outer 2 while Ψ was still moving at the 1e-2 level. 1e-2
    # (≈10% of the span, ≈6% of the field range) is the point where the pressure
    # update stops dominating the film update, and matches the post-tilt tail
    # (‖ΔΨ‖ settled to 7e-4..2e-3 by outer 30).
    press_tol: float = 1.0e-2           # ‖Ψ^{n+1}−Ψ^n‖_∞ (压力外环增量)
    # Share of max|Ψ| in the complementarity residual max|Ψ(1−θ)|/maxΨ.
    # WARNING: values below are only meaningful *after* the texture tilts. With an
    # axial texture (κ≡0) the trivial solution Ψ≡1, θ≡1 satisfies the complementarity
    # exactly in the scaled sense and reports a fake 3.3e-3 — that is 3.3× over this
    # tolerance before the run has done anything physical. Once tilted the real value
    # is ~4e-5. Kept as a reported check only (it never freezes film updates).
    cav_tol: float = 1.0e-3
    h_step_max: float = 0.5             # trust region on the applied step, in units of σ
    # Multiple fixed-pf contact sub-iterations inside one outer.  0 disables
    # (legacy single damped step).  Pure-h diagnostic: beta=2e-3, 50 steps
    # reduces residual_H 5.7σ -> ~0.1σ; beta=3e-3 is outside the stable range.
    film_substeps: int = 0
    film_sub_beta: float = 2.0e-3
    film_sub_tol: float = 1.0e-2
    kappa_tol: float = 0.05
    # Cap on |Δθ| per outer step, in radians. With ω_t = 1 the injected κ_eq
    # (~0.35) arrives in one step, so this must not clamp it: raised to 0.5 rad
    # (~29°). The old 0.012 rad value was the thing that pinned κ at 0.0175 and
    # never let it advance; it was sized for a crawl the κ_eq fixed point makes
    # unnecessary.
    angle_step_max: float = 0.5         # cap on |Δθ| per outer step, rad
    mu_tol: float = 1.0e-3
    # Thermal-viscosity fixed point. mu_target = mu_ref*exp(-beta*(T-T_ref)) is
    # the absolute viscosity implied by the current bulk temperature; the update
    # is under-relaxed because the heat source itself depends on mu (Couette
    # traction), and clipped to [mu_min, mu_ref] so a transient high temperature
    # cannot drive the next fluid solve into a numerically hostile regime.
    mu_relax: float = 0.5               # ω_μ in μ ← (1-ω)μ + ω·μ_target
    mu_min: float = 5.0e-3              # Pa·s floor (≈140 °C at β=0.024)
    thermal_max: int = 8                # max heat→re-solve cycles per run
    # Influence-coefficient calibration against He et al. (S1, S6-S9):
    #   normal: He log coefficient = 2× ours  → normal_scale = 2
    #   tangential: π²G/E* = 2.47 for ν=0.499 → tangential_scale = 2.47
    # 2026-12-01 decision: keep 2.47 (He S7), not the pure anti-plane 1/(πG).
    normal_scale: float = 2.0
    tangential_scale: float = 2.47
    # He et al. (2025) convergence criteria: normal deformation h_def <= 0.01 mm
    # (step 3) and temperature error <= 1 C (step 4).  hdef_tol_m is in metres;
    # 0.01 mm = 1e-5 m = 10 sigma here (sigma = 1 um).
    hdef_tol_m: float = 1.0e-5
    # He's h_def IS the unrelaxed compliance response C(pf+pasp-psc); the
    # 0.01 mm threshold applies to it.  An optional stricter residual gate may
    # be set separately and must be labelled as such, not as He's h_def.
    strict_residual_tol_m: float | None = None
    temperature_tol_C: float = 1.0
    # If True, the He convergence check also requires the stricter numerical
    # criteria (press_inc, dh, applied, |dmu|), so the run does not stop on the
    # loose He h_def/dT test alone.
    strict_stop: bool = False
    # Diagnostic He baseline: hold the texture angle at a fixed small tilt
    # (He's shear-deformation gradient is kappa ~ 0.006-0.03, not 0 and not 0.45).
    # kappa_uniform is the constant du_t/dy; angle = theta0 + arctan(kappa).
    kappa_uniform: float | None = None
    # "local" = pointwise du_t/dy; "effective" = contact-averaged slope
    # (u_t(1)-u_t(0))/L applied as one texture angle.  He's u_t figure has a
    # smooth 280->350 um rise whose effective slope is ~0.05; the pointwise
    # max (~0.87 at the asperity peak) is a local edge value.
    kappa_mode: str = "local"
    # max|R|/(6ξ). With the F-Φ reformulation and the multiscale Y basis the
    # X-uniform exact solution is representable, so the old 2e-2 floor (a pure
    # basis artefact) no longer applies and this tight value is meaningful again.
    res_tol: float = 1.0e-3
    # Once the texture has tilted (κ≠0) the shear-pumping source 6ξ k ∂φ_scy/∂Y is
    # physically present and the inner residual cannot be pushed back to res_tol at
    # any reachable ε. The outer coupling (film/angle) must be allowed to correct the
    # post-tilt load imbalance, so film/angle updates proceed once res ≤ this gate.
    # This is the single source of truth for "mid hold is good enough": run_step1's
    # ε-ladder soft_floor is read from here so the two can never drift apart.
    post_tilt_res_gate: float = 2.0e-2
    # Cavitated-branch acceptance: the X-mean axial flux q_Y must be independent
    # of Y (steady periodic mass conservation).  res<=2e-2 alone let the
    # full-film false solution through, whose q_Y varied by ~14x.  Angle
    # updates are gated on this; the film may still adjust while it trains.
    qy_spread_tol: float = 0.05
    # Fixed weight for the q_Y-conservation loss (0 = off).  The loss is
    # O(1) and must compete with the cube-root PDE term (~O(10-100)).
    qy_weight: float = 0.0
    # Full-film equation (F=1, psi=phi, theta=1): the He Fig. (b) branch.
    full_film: bool = False
    # Penalty Dirichlet BCs (linear lift + free net, no hard gate): makes L_bc
    # O(1) so it participates in the balance.  Mutually exclusive with the
    # default hard lift and with soft_bc.
    bc_penalty: bool = False
    # Fixed weight on the (6xi)-normalised PDE loss.  The old raw-R^2
    # cube-root form made the PDE term 10-1000x larger than every other
    # loss; with pde_weight>0 the total is a balanced weighted sum.
    pde_weight: float = 1.0
    # Loss-balance mode (Rom 2023, Tribol. Int. 179:108141, §4.4.4):
    #   "cube" = legacy ∂(L^{1/3}) scaling of per/bc/theta/cav;
    #   "rom"  = at each train_inner pass start, set fixed weights so each
    #            auxiliary term equals the raw L_pde (pde_weight then scales
    #            only the PDE term; qy keeps its qy_weight relative priority).
    #            Weights stay fixed for the pass, which is Rom's phase-wise
    #            reset, not a per-step moving weight.
    loss_balance: str = "cube"
    balance_w_min: float = 1.0e-8
    balance_w_max: float = 1.0e8
    # A term already this small relative to L_pde is numerically satisfied;
    # keep unit weight instead of amplifying noise with a huge 1/L_j.
    balance_floor_ratio: float = 1.0e-6
    # Structural/numerical-zero rule: if L_j < balance_zero_ratio*L_pde (or
    # below balance_zero_floor), set w_j = 0 instead of 1 so a numerical-floor
    # term cannot consume a third of the gradient budget (e.g. L_per=4e-6 with
    # w=9277).  Re-calibrated at the next phase.
    balance_zero_ratio: float = 0.0
    balance_zero_floor: float = 0.0
    # Re-balance the active weights every N Adam steps (0 = pass start only).
    # Rom's phase-fixed weights drift under Adam + LR annealing.
    rebalance_every: int = 0
    # Residual blow-up/restore guard: only active after blow_min_steps, and
    # only when res > blow_factor * best_res (and > 1.0).
    blow_min_steps: int = 50
    blow_factor: float = 30.0
    # Rom (2023) §4.4.3-style collocation refinement, applied at the end of a
    # train_inner pass: mark base-grid points with psi > c_p*max(psi) or
    # |grad theta| > c_grad*max|grad theta|, add 8 half-spacing neighbours.
    # qy/per/bc keep the structured base grid; only the PDE/cavity points grow.
    adaptive_colloc: bool = False
    colloc_c_p: float = 0.9
    colloc_c_grad: float = 0.01
    colloc_max_rounds: int = 2
    colloc_max_points: int = 60000
    colloc_min_steps: int = 1000
    # Extra collocation band at Y=0 and Y=1.  The hard lift Y(1-Y)*raw makes
    # the full-film residual concentrate in thin boundary layers there; the
    # pressure-span mark misses them (they are low-pressure) and the
    # theta-gradient mark is inactive in full film (theta==1).  0 disables.
    colloc_bl_frac: float = 0.0
    inner_passes: int = 3              # extra training passes on the same frozen film
    # Fluid-side floor for H³ / Patir–Cheng only (GW still uses nominal H down to -2).
    # γ=1/3: φ_x=0 at H≈0.39, φ_fp=0 at H≈0.66. Floor at 0.75 keeps both positive
    # and inside the usual fit window. Nodes under the floor are contact-dominated:
    # fluid coefficients are flat there by model assumption, not physical Patir–Cheng.
    # Do NOT raise GW gap_of floor to 0.75 — that would cap p_asp ≲ 0.48 MPa and
    # break load balance under the real Psc peaks (~5 MPa).
    h_min: float = 0.75
    h_max: float = 12.0
    # Width of the C1 rational floor in fluid_gap (see physics.py). fluid_gap maps
    # H ≥ h_min *exactly* to H and rolls H < h_min into [h_min-w, h_min), so the map
    # is bijective and C1. w=0.05 puts the asymptote at 0.700, still above the φ_fp
    # root 0.6642. Rational (w²/(w+u)² slope decay) rather than exponential: an
    # exponential floor saturates in float64 once (h_min-H)/w ≳ 36, i.e. H ≲ -1.05
    # here, silently restoring the non-injectivity it was meant to remove.
    # w must stay < h_min - 0.6642 (the φ_fp root) or φ_fp pinches to its 1e-3 floor.
    h_floor_width: float = 0.05
    # Count nominal-H nodes below the published fit / fluid floor.
    flow_fit_h: float = 0.75

    # Inner PINN
    inner_steps: int = 800
    warm_steps: int = 250
    log_every: int = 500
    lr_start: float = 1.0e-3
    lr_end: float = 1.0e-4
    lr_settle: float = 1.0e-5          # only after residual already meets res_tol
    # Low, stable Adam start for the ε-descend pass. Steepening ε (denser cavitation
    # sigmoid) at the full lr_start=1e-3 blew up in ~2 steps. The hold pass it follows
    # ends at lr_end=1e-4, so descend holds the same 1e-4 and only steepens ε.
    lr_descend_start: float = 1.0e-4
    settle_res: float = 1.0e-3         # must match res_tol; 0.1 locked lr at res~0.07
    lbfgs_steps: int = 20              # short L-BFGS after each Adam pass; 0 disables
    eps_start: float = 1.0e-1
    eps_end: float = 1.0e-3
    # After a small angle step the shear spike is O(0.5); open from 0.1, not 1.
    # Soft-tilt recovery: anneal open→mid, hold mid until res softens, then one mid→end.
    eps_open: float = 1.0e-1
    open_steps: int = 4000
    hidden: int = 128
    depth: int = 5
    seed: int = 0

    def __post_init__(self) -> None:
        # The three-node quadratic compliance assembly pairs nodes as
        # (y1,y2,y3), (y3,y4,y5), ... For even n_y the leftover trailing
        # interval needs the document's one-sided patch, which destroys the
        # mirror symmetry the geometry demands. Fail loudly instead of
        # producing a silently lopsided matrix.
        if self.n_y % 2 == 0:
            raise ValueError(
                f"n_y must be odd for the quadratic compliance assembly, got {self.n_y}"
            )

    @property
    def sigma(self) -> float:
        return (self.sigma1 ** 2 + self.sigma2 ** 2) ** 0.5

    @property
    def delta_p(self) -> float:
        return self.p_ref - self.p_cav

    @property
    def phi_oil(self) -> float:
        return (self.p_oil - self.p_cav) / self.delta_p

    @property
    def phi_mud(self) -> float:
        return (self.p_mud - self.p_cav) / self.delta_p

    @property
    def young_star(self) -> float:
        # Combined modulus, He Table: 1/E* = (1-nu1^2)/E1 + (1-nu2^2)/E2.
        return 1.0 / (
            (1.0 - self.nu_shaft ** 2) / self.young_shaft
            + (1.0 - self.nu_lip ** 2) / self.young_lip
        )

    @property
    def shear_modulus(self) -> float:
        return self.young_lip / (2.0 * (1.0 + self.nu_lip))

    @property
    def aspect(self) -> float:
        return self.length_x / self.length_y

    def xi(self, mu: float) -> float:
        return mu * self.speed * self.length_x / (self.delta_p * self.sigma ** 2)

    @property
    def periods(self) -> float:
        return 2.0 * 3.141592653589793 * self.radius / self.length_x
