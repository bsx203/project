"""净 Q 对 He 数字化输入的敏感度：canonical 基线 = raw kappa + Rocke 精确主轴."""
import numpy as np
import physics

# numpy>=2.0 renamed trapz -> trapezoid; accept both.
_trapz = getattr(np, "trapezoid", None) or np.trapz

LX, LY = 1.667, 5.0
GAMMA = LX / LY
XI6 = 1407.37
DPSI = 0.1
PREF = 40.18

d = np.load("outputs/he_prescribed/step1_fields.npz")
y, H0, kap = d["y"], d["h"].copy(), d["kappa"].copy()
Y = (y - y[0]) / (y[-1] - y[0])
TH0, GE0 = physics.ellipse_angle_gamma(kap, LX, LY)


def solve(H, ang=TH0):
    f = physics.rotate_flow(H, ang, GAMMA, 0.0, 1.0)
    inv = 1.0 / (H ** 3 * f["phi_yy"])
    D = _trapz(inv, Y)
    W = _trapz(f["phi_scy"] * inv, Y)
    return (XI6 * W - DPSI) / D * PREF, f, D, W


Q0, f0, D0, W0 = solve(H0)
print(f"baseline raw: D={D0:.5f} W={W0:.4e} Q={Q0:.2f}  (He 122.82)")

inv0 = 1.0 / (H0 ** 3 * f0["phi_yy"])
g0 = f0["phi_scy"] * inv0
oil = kap > 0
li = _trapz(np.where(oil, g0, 0), Y)
lm = _trapz(np.where(~oil, g0, 0), Y)
print(f"  oil lobe {li:+.4f}   mud lobe {lm:+.4f}   net {li+lm:+.4e}   net/oil={abs((li+lm)/li)*100:.1f}%")
print(f"  amplification 1/(net/oil) = {abs(li/(li+lm)):.2f}x")

print("\nTARGET: what perturbation reaches He's 122.82?")
for name, mk in (
    ("uniform h x(1+e)", lambda e: H0 * (1 + e)),
    ("mud-side h x(1+e)", lambda e: np.where(~oil, H0 * (1 + e), H0)),
    ("oil-side h x(1+e)", lambda e: np.where(oil, H0 * (1 + e), H0)),
):
    es = np.linspace(-0.30, 0.30, 2401)
    Qs = np.array([solve(mk(e))[0] for e in es])
    i = np.argmin(np.abs(Qs - 122.82))
    print(f"  {name:20s} e={es[i]:+.4f}  -> Q={Qs[i]:.2f}")

print("\nslopes (per 1% input, at the baseline):")
for name, mk in (
    ("uniform h", lambda e: H0 * (1 + e)),
    ("mud h", lambda e: np.where(~oil, H0 * (1 + e), H0)),
    ("oil h", lambda e: np.where(oil, H0 * (1 + e), H0)),
):
    qp, qm = solve(mk(+0.01))[0], solve(mk(-0.01))[0]
    print(f"  {name:10s} +1% -> {100*(qp-Q0)/Q0:+6.2f}%   -1% -> {100*(qm-Q0)/Q0:+6.2f}%")

print("\nangle-convention spread at fixed h,kappa:")
for n, ang in (("exact主轴", TH0), ("linear -1.125k", np.pi / 2 - 1.125 * kap),
               ("-atan(k)", np.pi / 2 - np.arctan(kap)), ("-k", np.pi / 2 - kap)):
    Q, *_ = solve(H0, ang)
    print(f"  {n:16s} Q={Q:7.2f}  ({100*(Q-Q0)/Q0:+6.1f}%)")