"""Benchmark He Fig. 13: peak-shear candidates vs normalized contact length.

He et al. (2025) Fig. 13a plots the shear deformation u_t against the
normalized contact length and Fig. 13b extracts the peak position (0.90-0.96,
mud-sand side at dP=0.10-0.22 MPa).  Their text says "the closer proximity of
the peak shear deformation to the mud sand side results in a stronger suction
effect" (Section 3.2).

This figure plots four candidate "peak shear" quantities on the same normalized
axis and marks each peak, to show that the peak location is definition
dependent:

  (a) u_t (um)                 -- exactly what He Fig. 13a plots
  (b) kappa = du_t/dy          -- the texture-angle driver
  (c) theta deflection (deg)   -- the angle actually used by the flow factors
  (d) phi_scy and 6*xi*F*dphi_scy/dY -- the shear source entering Reynolds

Run: python analysis/fig13_peak_candidates.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from params import Config
from physics import rotate_flow
from plots import _font

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def peak(Y, q, sign=1.0):
    i = int(np.argmax(sign * q))
    return i, float(Y[i]), float(q[i])


def main() -> None:
    cfg = Config()
    d = np.load(HERE.parent / "outputs" / "step1_fields.npz")
    y = np.asarray(d["y"], dtype=float)
    Y = y / y[-1]
    h = np.asarray(d["h"], dtype=float)
    angle = np.asarray(d["angle"], dtype=float)
    theta = np.asarray(d["theta"], dtype=float).mean(axis=1)
    ut = np.asarray(d["ut"], dtype=float)
    mu = float(d["mu"])

    kappa = np.gradient(ut, y)
    dtheta = np.degrees(angle - 0.5 * np.pi)
    rot = rotate_flow(h, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    phi_scy = np.asarray(rot["phi_scy"], dtype=float)
    dphi = np.gradient(phi_scy, Y)
    xi = cfg.xi(mu)
    source = 6.0 * xi * theta * dphi

    rows = []
    for name, q, sgn in (
        ("u_t", ut * 1e6, +1.0),
        ("|kappa|", np.abs(kappa), +1.0),
        ("|dtheta|", np.abs(dtheta), +1.0),
        ("|phi_scy|", np.abs(phi_scy), +1.0),
        ("|6xi F dphi_scy/dY|", np.abs(source), +1.0),
    ):
        i, Yp, qp = peak(Y, q, sgn)
        rows.append({"quantity": name, "peak_Y": Yp, "peak_y_mm": float(y[i] * 1e3),
                     "peak_value": qp, "value_at_Y0.933": float(
                         q[np.argmin(np.abs(Y - 0.933))])})

    _font()
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.4), sharex=True)
    ax = axes.ravel()
    he_band = (0.90, 0.96)

    # (a) u_t, He Fig. 13a style
    ax[0].plot(Y, ut * 1e6, color="C0", lw=1.8)
    i = int(np.argmax(ut))
    ax[0].plot(Y[i], ut[i] * 1e6, "o", color="C0", ms=6)
    ax[0].annotate(f"u_t 峰 ({Y[i]:.3f}, {ut[i]*1e6:.1f} µm)",
                   (Y[i], ut[i] * 1e6), xytext=(10, -28),
                   textcoords="offset points", fontsize=9, color="C0")
    ax[0].axvspan(*he_band, color="C7", alpha=0.25, label="He Fig.13b 峰值 0.90–0.96")
    ax[0].set_ylabel(r"剪切变形 $u_t$ / µm")
    ax[0].set_title("(a) $u_t$（He Fig.13a 的量）")

    # (b) kappa
    ax[1].plot(Y, kappa, color="C1", lw=1.8)
    i = int(np.argmax(np.abs(kappa)))
    ax[1].plot(Y[i], kappa[i], "o", color="C1", ms=6)
    ax[1].annotate(f"|κ|max ({Y[i]:.3f}, {kappa[i]:+.3f})",
                   (Y[i], kappa[i]), xytext=(-110, -18),
                   textcoords="offset points", fontsize=9, color="C1")
    ax[1].axhline(0.0, color="0.6", lw=0.8)
    ax[1].axvspan(*he_band, color="C7", alpha=0.25)
    ax[1].set_ylabel(r"$\kappa=du_t/dy$")
    ax[1].set_title(r"(b) $\kappa$（纹理角驱动量）")

    # (c) theta deflection
    ax[2].plot(Y, dtheta, color="C2", lw=1.8)
    i = int(np.argmax(np.abs(dtheta)))
    ax[2].plot(Y[i], dtheta[i], "o", color="C2", ms=6)
    ax[2].annotate(f"|Δθ|max ({Y[i]:.3f}, {dtheta[i]:+.2f}°)",
                   (Y[i], dtheta[i]), xytext=(-150, -28),
                   textcoords="offset points", fontsize=9, color="C2")
    ax[2].axhline(0.0, color="0.6", lw=0.8)
    ax[2].axvspan(*he_band, color="C7", alpha=0.25)
    ax[2].set_ylabel(r"$\theta-90°$ / °")
    ax[2].set_title(r"(c) $\theta$ 偏转（流量因子实际用的角）")

    # (d) phi_scy + shear source
    ax3 = ax[3]
    ax3.plot(Y, phi_scy, color="C3", lw=1.8, label=r"$\phi_{scy}$")
    i = int(np.argmax(np.abs(phi_scy)))
    ax3.plot(Y[i], phi_scy[i], "o", color="C3", ms=6)
    ax3.annotate(f"|φ_scy|max ({Y[i]:.3f}, {phi_scy[i]:+.3f})",
                 (Y[i], phi_scy[i]), xytext=(-155, -32),
                 textcoords="offset points", fontsize=9, color="C3")
    ax3.set_ylabel(r"$\phi_{scy}$", color="C3")
    ax3.axvspan(*he_band, color="C7", alpha=0.25)
    twin = ax3.twinx()
    twin.plot(Y, source, color="C4", lw=1.3, ls="--",
              label=r"$6\xi F\,\partial_Y\phi_{scy}$")
    j = int(np.argmax(np.abs(source)))
    twin.plot(Y[j], source[j], "s", color="C4", ms=6)
    twin.annotate(f"源峰 ({Y[j]:.3f}, {source[j]:+.1f})",
                  (Y[j], source[j]), xytext=(-80, 10),
                  textcoords="offset points", fontsize=9, color="C4")
    twin.set_ylabel(r"$6\xi F\,\partial_Y\phi_{scy}$", color="C4")
    ax3.set_title(r"(d) $\phi_{scy}$ 与剪切源")

    ax[3].set_xlabel(r"归一化接触长度 $Y=y/L_y$")
    ax[2].set_xlabel(r"归一化接触长度 $Y=y/L_y$")
    for a in ax:
        a.grid(True, alpha=0.3)
        a.set_xlim(0.0, 1.0)

    fig.suptitle(
        f"峰值位置候选量对比（V=3 m/s, ΔP=0.10 MPa, μ={mu:.4f} Pa·s）\n"
        rf"He: 峰值 0.90–0.96（泥砂侧），$\kappa\sim0.01$–$0.03$；"
        rf"本模型 $\kappa$ 峰值 {np.abs(kappa).max():.2f}",
        fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_png = HERE.parent / "outputs" / "figures" / "16_peak_shear_candidates.png"
    fig.savefig(out_png, dpi=170)

    out_csv = HERE.parent / "outputs" / "csv" / "16_peak_shear_candidates.csv"
    with out_csv.open("w") as fh:
        fh.write("quantity,peak_Y,peak_y_mm,peak_value,value_at_Y0.933\n")
        for r in rows:
            fh.write(f"{r['quantity']},{r['peak_Y']:.6f},{r['peak_y_mm']:.6f},"
                     f"{r['peak_value']:.8g},{r['value_at_Y0.933']:.8g}\n")

    print(f"mu={mu:.6f} xi={xi:.2f} 6xi={6*xi:.1f}")
    for r in rows:
        print(f"{r['quantity']:24s} peak Y={r['peak_Y']:.4f} "
              f"(y={r['peak_y_mm']:.3f} mm) value={r['peak_value']:.6g}")
    print(f"wrote {out_png}\nwrote {out_csv}")


if __name__ == "__main__":
    main()
