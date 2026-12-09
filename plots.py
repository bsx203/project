"""Figures for one step-1 result.

`run_step1.py` calls `save_figures` after it writes the npz and the history.
`python3 plots.py` redraws the figures from those files without training again.
A figure is written only when its fields are already in the result. Traction,
leakage, torque and temperature appear after the outer loop has accepted the load.
"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from pathlib import Path

# Matplotlib writes a font cache under $MPLCONFIGDIR (default ~/.config/matplotlib)
# the moment `matplotlib` is imported. On some nodes that path is not writable —
# the PBS log showed "is not a writable directory" and Matplotlib silently
# relocated to /tmp, rebuilding the cache on every run. Point it somewhere
# writable *before* importing matplotlib, not after.
if not os.environ.get("MPLCONFIGDIR"):
    _cache_root = Path(tempfile.gettempdir()) / f"mplconfig-{os.getuid()}"
    try:
        _cache_root.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(_cache_root)
    except OSError:
        pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

from params import Config


Q_REF_MM3S = 122.82
TORQUE_REF = 79304.0

# ---------------------------------------------------------------------------
# CJK font resolution.
#
# The compute nodes are NOT the login node: cn7 (gpuq7, the RTX 4090 box) has no
# /usr/share/fonts/google-noto-cjk and no google-droid-sans-fonts, so every
# absolute system path below is missing there and the old code silently fell back
# to DejaVu Sans — Chinese labels rendered as □□□ with 162 "missing from font(s)"
# warnings (measured in PINN.o5864343; verified by a probe job on cn7).
#
# So the face is vendored into the repo (fonts/, on the shared /data filesystem
# every node can read) and that copy is tried FIRST. The system paths stay as a
# fallback for workstations that have them.
#
# NOT DroidSansFallbackFull.ttf: it is smaller (3.9 MB vs 19 MB) but it is a
# CJK-only fallback face with *zero* Latin coverage — it has no a-z, A-Z, digits
# or punctuation, so it must sit after a Latin font, never as the primary. Using
# it here re-broke every axis tick and unit label. NotoSansCJK is the only single
# file that covers both scripts.
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_CJK_FONT_CANDIDATES = (
    _HERE / "fonts" / "NotoSansCJK-Regular.ttc",
    Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Medium.ttc"),
    Path("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc"),
)


def _font():
    chosen = None
    chosen_path = None
    for path in _CJK_FONT_CANDIDATES:
        if not path.is_file():
            continue
        try:
            fm.fontManager.addfont(str(path))
            chosen = fm.FontProperties(fname=str(path)).get_name()
            chosen_path = path
            break
        except (OSError, RuntimeError, ValueError):
            continue
    # If none of the explicit files exist, let Matplotlib look for an already
    # indexed CJK family rather than giving up (e.g. a box whose font paths differ).
    if chosen is None:
        for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"):
            try:
                found = fm.findfont(name, fallback_to_default=False)
            except ValueError:
                continue
            if found and Path(found).is_file():
                chosen, chosen_path = name, Path(found)
                break
    # Keep known family names as further fallbacks after the explicitly added face.
    family_order = [chosen] if chosen else []
    family_order += [
        # Latin-capable families must come before Droid Sans Fallback: that face is
        # CJK-only, so anything after it never gets a chance at a-z/0-9.
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "WenQuanYi Zen Hei",
        "DejaVu Sans",
        "Droid Sans Fallback",
    ]
    families = []
    for name in family_order:
        if name and name not in families:
            families.append(name)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = families
    plt.rcParams["axes.unicode_minus"] = False
    if chosen is None:
        print(
            "warning: no CJK font file found; Chinese figure labels may render as boxes. "
            "Vendored copy expected at "
            f"{_HERE / 'fonts' / 'DroidSansFallbackFull.ttf'}",
            flush=True,
        )
    else:
        # Report the resolved face so a wrong-node/missing-font run is diagnosable
        # from the PBS log alone.
        print(f"figure CJK font: {chosen} ({chosen_path})", flush=True)


def _mm(y) -> np.ndarray:
    return np.asarray(y, dtype=float) * 1e3


def _scalar(value):
    if value is None:
        return None
    array = np.asarray(value)
    if array.shape == ():
        if np.isnan(array):
            return None
        return float(array)
    return array


def _series(history: list, key: str):
    xs, ys = [], []
    for i, record in enumerate(history):
        if key not in record or record[key] is None:
            continue
        xs.append(record.get("outer", i))
        ys.append(float(record[key]))
    return np.asarray(xs), np.asarray(ys)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _axial(payload: dict, fig_dir: Path) -> Path:
    y = _mm(payload["y"])
    h0 = np.asarray(payload["h0"], dtype=float)
    h = np.asarray(payload["h"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharex=True)
    # Draw H first, then H0 on top with a distinct style. Early outers only move H
    # by O(β)·‖ΔH‖, so solid gray under blue looked like "H0 missing".
    axes[0].plot(y, h, color="C0", lw=2.0, label=r"$H$", zorder=2)
    axes[0].plot(
        y, h0, color="0.15", ls="--", lw=1.6, label=r"$H_0$", zorder=3,
    )
    if "h_next" in payload and np.max(np.abs(payload["h_next"] - h)) > 1e-8:
        axes[0].plot(y, payload["h_next"], color="C1", ls=":", lw=1.4, label=r"下一轮 $H$", zorder=4)
    dmax = float(np.max(np.abs(h - h0)))
    axes[0].set_ylabel(r"名义间距 $H=h/\sigma$")
    axes[0].legend(title=rf"$\|H-H_0\|_\infty={dmax:.3g}$")
    axes[1].plot(y, np.asarray(payload["psc"]) / 1e6, color="k", label=r"$p_{sc}$")
    if "pf" in payload:
        axes[1].plot(y, np.asarray(payload["pf"]) / 1e6, color="C0", label=r"$p_f$")
    if "pasp" in payload:
        axes[1].plot(y, np.asarray(payload["pasp"]) / 1e6, color="C3", label=r"$p_{asp}$")
    axes[1].set_ylabel("压力 / MPa")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
        ax.grid(True, alpha=0.3)
    fig.suptitle("轴向膜厚与压力")
    return _save(fig, fig_dir / "01_axial_gap_pressure.png")


def _load_split(payload: dict, fig_dir: Path) -> Path | None:
    """Load split: fluid p_f, asperity p_asp, their sum, and the static target.

    The cavitated film carries almost nothing in the contact; the load is taken
    by the asperities. This figure makes that explicit: p_f + p_asp tracks p_sc
    pointwise, and the integral fractions show how much each carries.
    """
    if "pf" not in payload or "pasp" not in payload:
        return None
    cfg = Config()
    y = _mm(payload["y"])
    pf = np.asarray(payload["pf"], dtype=float)
    pasp = np.asarray(payload["pasp"], dtype=float)
    psc = np.asarray(payload["psc"], dtype=float)
    total = pf + pasp

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.0), sharex=True)
    panels = (
        (pf, r"流体压力 $p_f$", "C0"),
        (pasp, r"微凸体压力 $p_{asp}$", "C3"),
        (total, r"总压力 $p_f+p_{asp}$", "C2"),
    )
    for ax, (val, title, color) in zip(axes, panels):
        ax.plot(y, val / 1e6, color=color, lw=2.0, label=title)
        ax.plot(y, psc / 1e6, color="k", ls="--", lw=1.5, label=r"$p_{sc}$（目标）")
        ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(title)

    ax = axes[0]
    ax.axhline(cfg.p_oil / 1e6, color="C2", ls=":", lw=1.2, label=r"$p_{oil}$")
    ax.axhline(cfg.p_mud / 1e6, color="C3", ls=":", lw=1.2, label=r"$p_{mud}$")
    ax.axhline(cfg.p_cav / 1e6, color="0.4", ls="-.", lw=1.2, label=r"$p_{cav}$")
    ax.legend(fontsize=7)
    ax.set_ylabel("压力 / MPa")

    den = float(np.trapz(psc, y))
    ff = float(np.trapz(pf, y)) / den if den else 0.0
    fa = float(np.trapz(pasp, y)) / den if den else 0.0
    axes[2].text(
        0.03, 0.95,
        f"载荷占比：流体 {100*ff:.1f}% / 微凸体 {100*fa:.1f}%\n"
        f"∫(p_f+p_asp)/∫p_sc = {(ff+fa):.4f}",
        transform=axes[2].transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85),
    )
    fig.suptitle(r"载荷分配：$p_f+p_{asp}=p_{sc}$（空化区流体卸载，微凸体承载）")
    fig.tight_layout()
    return _save(fig, fig_dir / "14_load_split.png")


def _fields(payload: dict, fig_dir: Path) -> Path:
    x = _mm(payload["x"])
    y = _mm(payload["y"])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True)
    panels = (
        (payload["psi"], r"无量纲压力 $\Psi$", "viridis"),
        (payload["theta"], r"空化变量 $\theta$", "cividis"),
    )
    for ax, (field, title, cmap) in zip(axes, panels):
        if title.startswith("空化"):
            limits = {"vmin": 0.0, "vmax": 1.0}
        else:
            lo = float(np.min(field))
            hi = float(np.max(field))
            # A span below 1e-3 is roundoff around a constant field. Keep the
            # color bar wide enough that it does not look like a real structure.
            if hi - lo < 1.0e-3:
                mid = 0.5 * (lo + hi)
                lo, hi = mid - 0.05, mid + 0.05
            limits = {"vmin": lo, "vmax": hi}
        mesh = ax.pcolormesh(x, y, field, shading="nearest", cmap=cmap, **limits)
        ax.set_title(title)
        ax.set_xlabel("周向位置 / mm")
        fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("轴向位置 / mm（下：油侧）")
    fig.suptitle("一个周期内的流体场")
    return _save(fig, fig_dir / "02_psi_theta.png")


def _texture(payload: dict, fig_dir: Path) -> Path:
    y = _mm(payload["y"])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharex=True)
    axes[0].plot(y, np.degrees(np.asarray(payload["angle"])), color="C0")
    axes[0].axhline(90.0, color="0.4", ls="--", lw=1, label=r"初始 $\theta_0=90^\circ$")
    axes[0].set_ylabel(r"纹理角 $\theta$ / °")
    axes[0].legend()
    axes[1].plot(y, payload["kappa"], color="C3")
    axes[1].set_ylabel(r"剪切应变 $\kappa$")
    for ax in axes:
        ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
        ax.grid(True, alpha=0.3)
    fig.suptitle("纹理角与切向剪切")
    return _save(fig, fig_dir / "03_texture.png")


def _traction(payload: dict, fig_dir: Path) -> Path | None:
    if "tau_f" not in payload or "tau_asp" not in payload:
        return None
    y = _mm(payload["y"])
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(y, np.asarray(payload["tau_f"]) / 1e6, label=r"流体 $\tau_f$")
    ax.plot(y, np.asarray(payload["tau_asp"]) / 1e6, label=r"微凸体 $\tau_{asp}$")
    ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
    ax.set_ylabel("切应力 / MPa")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("唇口切应力")
    return _save(fig, fig_dir / "04_traction.png")


def _flow(payload: dict, fig_dir: Path) -> Path | None:
    if "q_y" not in payload:
        return None
    y = _mm(payload["y"])
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(y, payload["q_y"], color="C0")
    ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
    ax.set_ylabel(r"轴向流量 $q_Y$（He 约定：$+$ 为反向泵送）")
    ax.grid(True, alpha=0.3)
    ax.set_title("轴向流量沿接触宽度的分布")
    return _save(fig, fig_dir / "05_axial_flow.png")


def _film_pressure(payload: dict, fig_dir: Path) -> Path | None:
    """Dimensional fluid pressure recovered from the network's Ψ field.

    p_f(y) = mean_x Ψ · Δp_ref + p_cav, the same reconstruction the solver uses
    (pinn.axial_pressure). The shaded band is the spread over one circumferential
    period, so a wide band means Ψ varies strongly in x at that axial station.
    """
    if "psi" not in payload:
        return None
    cfg = Config()
    psi = np.asarray(payload["psi"], dtype=float)
    y = _mm(payload["y"])
    dp = cfg.delta_p

    mean_p = psi.mean(axis=1) * dp + cfg.p_cav
    lo_p = psi.min(axis=1) * dp + cfg.p_cav
    hi_p = psi.max(axis=1) * dp + cfg.p_cav

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    ax = axes[0]
    ax.fill_between(y, lo_p / 1e6, hi_p / 1e6, color="C0", alpha=0.22,
                    label=r"$x$ 方向极值区间")
    ax.plot(y, mean_p / 1e6, color="C0", lw=2.0, label=r"$p_f=\overline{\Psi}\,\Delta p_{ref}+p_{cav}$")
    ax.plot(y, np.asarray(payload["psc"]) / 1e6, color="k", ls="--", lw=1.5, label=r"$p_{sc}$")
    ax.plot(y, np.full_like(y, cfg.p_oil / 1e6), color="C2", ls=":", lw=1.4, label=r"$p_{oil}$")
    ax.plot(y, np.full_like(y, cfg.p_mud / 1e6), color="C3", ls=":", lw=1.4, label=r"$p_{mud}$")
    ax.plot(y, np.full_like(y, cfg.p_cav / 1e6), color="0.4", ls="-.", lw=1.2, label=r"$p_{cav}$")
    ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
    ax.set_ylabel(r"流体压力 $p_f$ / MPa")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(r"由 $\Psi$ 还原的流体压力")

    # Where the film pressure dips below the cavitation threshold the field is
    # in the cavitated branch, so p_f is not the physical fluid pressure there.
    ax = axes[1]
    total = mean_p + np.asarray(payload["pasp"], dtype=float) if "pasp" in payload else mean_p
    psc = np.asarray(payload["psc"], dtype=float)
    ax.plot(y, total / 1e6, color="C0", lw=2.0, label=r"$p_f+p_{asp}$")
    ax.plot(y, psc / 1e6, color="k", ls="--", lw=1.5, label=r"$p_{sc}$（目标）")
    ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
    ax.set_ylabel("压力 / MPa")
    ax.grid(True, alpha=0.3)
    residual = total - psc
    twin = ax.twinx()
    twin.plot(y, residual / 1e6, color="C3", lw=1.4)
    twin.set_ylabel(r"残差 $p_f+p_{asp}-p_{sc}$ / MPa", color="C3")
    twin.tick_params(axis="y", colors="C3")
    twin.axhline(0.0, color="C3", ls=":", lw=1.0)
    lines = ax.get_lines()
    ax.legend(lines, [line.get_label() for line in lines],
              title=rf"$\|p_f+p_{{asp}}-p_{{sc}}\|_\infty={np.abs(residual).max()/1e6:.4g}$ MPa",
              loc="upper left", fontsize=8)
    ax.set_title("压力平衡")
    fig.suptitle(r"由 $\Psi$ 还原的流体压力分布")
    return _save(fig, fig_dir / "10_film_pressure_from_psi.png")


def _asperity_pressure(payload: dict, fig_dir: Path) -> Path | None:
    """Forward GW contact pressure from the current nominal film H^(n).

    p_asp = gw.pressure_of(H) with H = h/σ taken straight from the saved film,
    so this is the contact branch recomputed independently of the stored pasp.
    """
    if "h" not in payload:
        return None
    from physics import GreenwoodWilliamson

    cfg = Config()
    h = np.asarray(payload["h"], dtype=float)
    y = _mm(payload["y"])
    gw = GreenwoodWilliamson(cfg)
    pasp = gw.pressure_of(h)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    ax = axes[0]
    ax.plot(y, pasp / 1e6, color="C3", lw=2.0, label=r"GW 正算 $p_{asp}(H^{(n)})$")
    if "psc" in payload:
        ax.plot(y, np.asarray(payload["psc"]) / 1e6, color="k", ls=":", lw=1.3, label=r"$p_{sc}$")
    # The solver recomputes p_asp from H every outer, so the stored field should
    # reproduce this curve exactly. Plot the difference instead of a duplicate
    # line that would sit on top of it and read as "one curve is missing".
    if "pasp" in payload:
        stored = np.asarray(payload["pasp"], dtype=float)
        gap = float(np.max(np.abs(pasp - stored)))
        ax.annotate(
            rf"与保存的 $p_{{asp}}$ 差 $\|e\|_\infty={gap:.2e}$ Pa",
            xy=(0.02, 0.02), xycoords="axes fraction", fontsize=8, color="0.25",
        )
    below = h < cfg.h_min
    if below.any():
        ax.plot(y[below], pasp[below] / 1e6, color="C3", lw=0, marker="o", ms=4.5,
                zorder=5, label=f"$H<{cfg.h_min:g}$（{int(below.sum())} 点）")
    ax.set_xlabel("轴向位置 / mm（左：油侧，右：泥沙侧）")
    ax.set_ylabel(r"微凸体压力 $p_{asp}$ / MPa")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("沿接触宽度的微凸体压力")

    # The GW law itself, with the current film's operating points on it.
    ax = axes[1]
    hg = gw.h_grid
    ax.plot(hg, gw.pressure / 1e6, color="0.5", lw=1.6, label="GW 表")
    ax.plot(h, pasp / 1e6, color="C3", lw=0, marker="o", ms=3.5, label=r"$H^{(n)}$ 工作点")
    ax.axvline(cfg.h_min, color="C0", ls="--", lw=1.2, label=rf"$H={cfg.h_min:g}$")
    ax.axvline(cfg.flow_fit_h, color="C2", ls=":", lw=1.2, label=rf"拟合下界 ${cfg.flow_fit_h:g}$")
    ax.set_yscale("log")
    ax.set_xlim(float(h.min()) - 0.5, min(6.0, float(h.max()) + 0.5))
    ax.set_xlabel(r"名义间距 $H=h/\sigma$")
    ax.set_ylabel(r"$p_{asp}$ / MPa")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(r"GW 本构与当前工作点 （$H^{(n)}\in[%.2f,%.2f]$）" % (h.min(), h.max()))
    fig.suptitle(r"GW 正算：由当前膜厚 $H^{(n)}$ 逐点求 $p_{asp}$")
    return _save(fig, fig_dir / "11_asperity_pressure_gw.png")


def _flow_factor_data(payload: dict):
    """Every flow factor of one run, evaluated on the saved film.

    The unrotated Patir–Cheng factors φ_x, φ_y and the single-surface shear factor
    φ_sc are functions of the effective fluid gap H_fl = fluid_gap(H) alone. The
    texture rotation then mixes them into the tensor components the average
    Reynolds equation actually uses. Returns (y_mm, H_fl, dict).
    """
    from physics import fluid_gap, phi_x, phi_sc_single, rotate_flow

    cfg = Config()
    h_nom = np.asarray(payload["h"], dtype=float)
    h = fluid_gap(h_nom, cfg)
    angle = np.asarray(payload["angle"], dtype=float)
    fac = rotate_flow(h, angle, cfg.gamma, cfg.sigma1, cfg.sigma2)
    unrotated = {
        "phi_x": phi_x(h, cfg.gamma),
        "phi_y": phi_x(h, 1.0 / cfg.gamma),
        "phi_sc": phi_sc_single(h, cfg.gamma),
    }
    rotated = {
        # φ_yx = φ_xy by construction (the rotated pressure tensor is symmetric);
        # both are plotted so the symmetry is visible rather than asserted.
        "phi_xx": fac["phi_xx"],
        "phi_yy": fac["phi_yy"],
        "phi_xy": fac["phi_xy"],
        "phi_yx": fac["phi_yx"],
        "phi_cc": np.zeros_like(h),
        "phi_scx": fac["phi_scx"],
        "phi_scy": fac["phi_scy"],
    }
    return cfg, _mm(payload["y"]), h, unrotated, rotated


# The γ values of the Patir–Cheng tables, in the order the reference figure stacks
# its curves. The run's own γ sits at 1/3, so it is highlighted rather than added.
_PHI_FAMILY = (1.0 / 9.0, 1.0 / 6.0, 1.0 / 3.0, 1.0, 3.0, 6.0, 9.0)


def _gap_axis(cfg: Config):
    """Physical H = h/σ window for the fit curves.

    Curves start at H = 0.75 (where every Patir–Cheng fit is valid) and stop at
    min(h_max, 7) — the tables are not defined past H = 7. Callers widen the drawn
    axis with `_xlim` so the run's own operating points are never clipped.
    """
    lo = 0.75
    hi = min(float(cfg.h_max), 7.0)
    return np.linspace(lo, hi, 400)


def _xlim(grid: np.ndarray, *point_sets) -> tuple[float, float]:
    """Axis window covering the fit grid and every operating-point set."""
    lo, hi = float(grid[0]), float(grid[-1])
    for points in point_sets:
        values = np.asarray(points, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        lo = min(lo, float(values.min()))
        hi = max(hi, float(values.max()))
    pad = 0.02 * (hi - lo)
    return lo - pad, hi + pad


def _family_ax(ax, kind: str, cfg: Config, *, ylabel: str, xlim=None):
    """One flow-factor panel drawn as a family of curves over γ, x-axis H = h/σ."""
    from physics import phi_sc_single, phi_x

    grid = _gap_axis(cfg)
    for gamma in _PHI_FAMILY:
        if kind == "phi_x":
            values = phi_x(grid, gamma)
        else:  # "phi_sc"
            values = phi_sc_single(grid, gamma)
        mine = np.isclose(gamma, cfg.gamma)
        ax.plot(
            grid, values,
            color=("C3" if mine else "0.62"),
            lw=(2.4 if mine else 1.1),
            zorder=(4 if mine else 2),
            label=(rf"$\gamma={gamma:g}$（本次）" if mine else rf"$\gamma={gamma:g}$"),
        )
    ax.axhline(0.0, color="0.4", ls=":", lw=0.9, zorder=1)
    ax.set_xlabel(r"$H=h/\sigma$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(*(xlim if xlim is not None else (grid[0], grid[-1])))
    ax.grid(True, alpha=0.3)


def _operating_points(payload: dict, cfg: Config):
    """The current film's (H_fl, a) pairs, for the overlay scatter.

    `a` is the document's texture angle: the angle between the texture main
    direction and the circumferential sliding direction x, measured absolutely
    (a0 = π/2 is the initial axial texture). This is exactly payload["angle"].
    """
    from physics import fluid_gap

    h_fl = fluid_gap(np.asarray(payload["h"], dtype=float), cfg)
    a = np.asarray(payload["angle"], dtype=float)
    return h_fl, a


def _flow_factors_unrotated(payload: dict, fig_dir: Path) -> Path | None:
    """φ_x, φ_y, φ_sc as functions of H = h/σ, one curve per γ."""
    if "h" not in payload or "angle" not in payload:
        return None
    from physics import phi_x, phi_sc_single

    cfg = Config()
    grid = _gap_axis(cfg)
    h_pts, _ = _operating_points(payload, cfg)
    xlim = _xlim(grid, h_pts)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))

    # φ_x is the transverse fit for γ ≤ 1 and the longitudinal fit for γ > 1 —
    # this single panel is the left half of the reference figure.
    _family_ax(axes[0], "phi_x", cfg, ylabel=r"$\phi_x$", xlim=xlim)
    axes[0].set_title(r"$x$（滑动）向压力流量因子")

    # φ_y(H, γ) = φ_x(H, 1/γ), so the γ labels swap sides relative to φ_x.
    for gamma in _PHI_FAMILY:
        values = phi_x(grid, 1.0 / gamma)
        mine = np.isclose(gamma, cfg.gamma)
        axes[1].plot(
            grid, values, color=("C3" if mine else "0.62"), lw=(2.4 if mine else 1.1),
            zorder=(4 if mine else 2),
            label=(rf"$\gamma={gamma:g}$（本次）" if mine else rf"$\gamma={gamma:g}$"),
        )
    axes[1].axhline(0.0, color="0.4", ls=":", lw=0.9)
    axes[1].set_xlabel(r"$H=h/\sigma$")
    axes[1].set_ylabel(r"$\phi_y$")
    axes[1].set_xlim(*xlim)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title(r"$y$（轴向）向压力流量因子")

    _family_ax(axes[2], "phi_sc", cfg, ylabel=r"$\phi_{sc}$", xlim=xlim)
    axes[2].set_title(r"单面剪切流量因子")

    for ax, fn in (
        (axes[0], lambda gm: phi_x(h_pts, gm)),
        (axes[1], lambda gm: phi_x(h_pts, 1.0 / gm)),
        (axes[2], lambda gm: phi_sc_single(h_pts, gm)),
    ):
        ax.plot(h_pts, fn(cfg.gamma), color="C0", lw=0, marker="o", ms=2.6, alpha=0.6,
                zorder=5, label=r"本次 $H_{fl}^{(n)}$")
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper right")

    a = np.degrees(np.asarray(payload["angle"], dtype=float))
    a0 = np.degrees(cfg.theta0)
    fig.suptitle(
        rf"未旋转流量因子随 $H=h/\sigma$ 的变化：本次 $\gamma={cfg.gamma:g}$（红），"
        rf"$H_{{fl}}\in[{h_pts.min():.3f},{h_pts.max():.3f}]$，"
        rf"纹理角 $a\in[{a.min():.2f}^\circ,{a.max():.2f}^\circ]$（$a_0={a0:.0f}^\circ$）"
    )
    fig.tight_layout()
    return _save(fig, fig_dir / "12_flow_factors_unrotated.png")


def _rotated_pack(H, a, gamma: float, cfg: Config) -> dict:
    """All seven rotated factors for a gap array H and texture angle array `a`.

    Routed through the solver's own `rotate_flow` so the figure can never drift
    from the physics. `a` is the document's absolute texture angle.
    """
    from physics import rotate_flow

    fac = rotate_flow(H, a, gamma, cfg.sigma1, cfg.sigma2)
    fac["phi_cc"] = np.zeros_like(np.asarray(H, dtype=float))
    return fac


def _flow_factors_rotated(payload: dict, fig_dir: Path) -> Path | None:
    """φ_xx, φ_yy, φ_xy, φ_yx, φ_cc, φ_scx, φ_scy vs H = h/σ.

    A rotated factor depends on both H and the texture angle a (document §4: the
    angle between the texture main direction and the circumferential sliding
    direction x). Each panel therefore shows curves at the run's own γ scanned over
    a = 0°, 15°, …, 90°; the a = 90° curve is this run's initial (axial) texture,
    marked in red, and the run's real (H_fl, a) locus is the scatter overlay.
    """
    if "h" not in payload or "angle" not in payload:
        return None

    cfg = Config()
    grid = _gap_axis(cfg)
    h_pts, a_pts = _operating_points(payload, cfg)
    a_mean = float(np.mean(a_pts))
    xlim = _xlim(grid, h_pts)

    # Cover the run's own angle range: the axial texture is a0=90 deg, but the
    # shear tilt pushes the nodes to ~76..115 deg, so a 0..90 family leaves the
    # a>90 branch (negative phi_xy / phi_scy) with no curve to sit on.
    a_deg_all = np.degrees(a_pts)
    a_hi = int(np.ceil(max(90.0, float(a_deg_all.max())) / 15.0) * 15.0)
    scan_deg = tuple(float(d) for d in range(0, a_hi + 1, 15))
    panels = (
        ("phi_xx", r"$\phi_{xx}$"),
        ("phi_yy", r"$\phi_{yy}$"),
        ("phi_xy", r"$\phi_{xy}$"),
        ("phi_yx", r"$\phi_{yx}$"),
        ("phi_scx", r"$\phi_{scx}$"),
        ("phi_scy", r"$\phi_{scy}$"),
        ("phi_cc", r"$\phi_{cc}$"),
    )

    fig, axes = plt.subplots(2, 4, figsize=(15.8, 7.2))
    flat = axes.ravel()
    run_true = _rotated_pack(h_pts, a_pts, cfg.gamma, cfg)

    for i, (key, label) in enumerate(panels):
        ax = flat[i]
        if key == "phi_cc":
            ax.axhline(0.0, color="0.4", ls=":", lw=0.9)
            ax.set_xlim(*xlim)
            ax.set_xlabel(r"$H=h/\sigma$")
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
            ax.annotate(r"$\phi_c=0$（文档 §3）", xy=(0.5, 0.5), xycoords="axes fraction",
                        ha="center", va="center", fontsize=9, color="0.4")
            continue
        for deg in scan_deg:
            pack = _rotated_pack(grid, np.full_like(grid, np.radians(deg)), cfg.gamma, cfg)
            mine = abs(deg - np.degrees(a_mean)) < 7.5
            ax.plot(
                grid, pack[key],
                color=("C3" if mine else "0.62"), lw=(2.4 if mine else 1.1),
                zorder=(4 if mine else 2),
                label=(rf"$a={deg:.0f}^\circ$（本次 $a_0$）" if mine else rf"$a={deg:.0f}^\circ$"),
            )
        pack_mean = _rotated_pack(grid, np.full_like(grid, a_mean), cfg.gamma, cfg)
        ax.plot(grid, pack_mean[key], color="C1", ls="--", lw=1.5, zorder=5,
                label=rf"$\bar a={np.degrees(a_mean):.1f}^\circ$（本次平均）")
        ax.plot(h_pts, run_true[key], color="C0", lw=0, marker="o", ms=2.4, alpha=0.55,
                zorder=5, label=r"本次真实 $(H_{fl},a)$")
        ax.axhline(0.0, color="0.4", ls=":", lw=0.9)
        ax.set_xlabel(r"$H=h/\sigma$")
        ax.set_ylabel(label)
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.3)

    flat[0].legend(fontsize=7.5, ncol=2, loc="best")
    last = flat[len(panels)]
    last.axis("off")
    last.annotate(
        rf"曲线族：固定本次 $\gamma={cfg.gamma:g}$，扫纹理角 $a=0^\circ\to{int(scan_deg[-1])}^\circ$" "\n"
        r"红：$a=a_0=90^\circ$；橙虚线：本次平均角；蓝点：各节点真实 $(H_{fl},a)$" "\n"
        r"$\phi_{scy}$ 括号次序与 $\phi_{xy}$ 相反（Lo 式 [10] vs [8]）" "\n"
        r"$\phi_{yx}=\phi_{xy}$（旋转后压力张量对称）",
        xy=(0.02, 0.92), xycoords="axes fraction", va="top", fontsize=8.2, color="0.3",
    )

    a_deg = np.degrees(a_pts)
    fig.suptitle(
        rf"旋转后流量因子随 $H=h/\sigma$ 的变化：本次 $\gamma={cfg.gamma:g}$，"
        rf"纹理角 $a\in[{a_deg.min():.2f}^\circ,{a_deg.max():.2f}^\circ]$（$a_0={np.degrees(cfg.theta0):.0f}^\circ$），"
        rf"$\sigma_1={cfg.sigma1:g}$，$\sigma_2={cfg.sigma2:g}$"
    )
    fig.tight_layout()
    return _save(fig, fig_dir / "13_flow_factors_rotated.png")


def _history(payload: dict, fig_dir: Path) -> Path | None:
    history = payload.get("history") or []
    if not history:
        return None
    cfg = Config()
    specs = (
        ("res_scaled", r"$\max|R|/(6\xi)$", 1.0e-3),
        ("load", "载荷相对误差", cfg.load_tol),
        ("film_inc", r"$\|\Delta H\|_\infty$", cfg.film_tol),
        ("kappa_err", r"$|\Delta\kappa|_\infty$", cfg.kappa_tol),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4), sharex=True)
    outers = [record.get("outer", i) for i, record in enumerate(history)]
    span = float(max(outers) - min(outers))
    pad = 0.5 if span == 0.0 else 0.08 * span
    for ax, (key, label, tol) in zip(axes.ravel(), specs):
        xs, ys = _series(history, key)
        if xs.size == 0:
            ax.set_title(label + "（本轮未计算）")
            ax.grid(True, alpha=0.3)
            continue
        ax.semilogy(xs, np.maximum(ys, 1e-16), marker="o", ms=3.5)
        ax.axhline(tol, color="0.35", ls="--", lw=1, label=f"阈值 {tol:g}")
        ax.set_title(label)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    axes[0, 0].set_xlim(float(min(outers)) - pad, float(max(outers)) + pad)
    for ax in axes[1]:
        ax.set_xlabel("外环步")
    fig.suptitle("外环收敛")
    return _save(fig, fig_dir / "06_outer_history.png")


def _inner(payload: dict, fig_dir: Path) -> Path | None:
    trace = payload.get("trace") or []
    if not trace:
        return None
    step = np.array([row["global_step"] for row in trace], dtype=float)
    loss = np.array([row["loss"] for row in trace], dtype=float)
    pde = np.array([row["L_pde"] for row in trace], dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.semilogy(step, np.maximum(loss, 1.0e-16), color="C0", lw=1.2, label="loss")
    ax.semilogy(step, np.maximum(pde, 1.0e-16), color="C1", lw=1.0, label=r"$L_{pde}$")
    ax.set_xlabel("累计内层步")
    ax.set_ylabel("损失")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    ax.set_title("内层收敛")
    return _save(fig, fig_dir / "09_inner_convergence.png")


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        return f"{float(value):.10g}"
    return str(value)


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in columns})
    return path


_STEP_RE = re.compile(
    r"outer\s+(?P<outer>\d+)/(?P<outer_max>\d+)\s+"
    r"pass\s+(?P<pass>\d+)/(?P<passes>\d+)\s+"
    r"step\s+(?P<step>\d+)/(?P<steps>\d+)\s+"
    r"loss=(?P<loss>\S+)\s+L_pde=(?P<L_pde>\S+)\s+L_per=(?P<L_per>\S+)\s+"
    r"L_bc=(?P<L_bc>\S+)\s+L_theta=(?P<L_theta>\S+)\s+L_cav=(?P<L_cav>\S+)\s+"
    r"eps=(?P<eps>\S+)\s+lr=(?P<lr>\S+)"
    r"(?:\s+psi_max=(?P<psi_max>\S+)\s+psi_std_x=(?P<psi_std_x>\S+))?"
    r"(?:\s+res_scaled=(?P<res_scaled>\S+))?"
    r"(?:\s+grad_norm=(?P<grad_norm>\S+))?"
)


def parse_training_log(path: Path) -> list[dict]:
    """Rows logged by train_inner. outer is zero-based, matching the history file."""
    rows = []
    base = 0
    previous = None
    for line in Path(path).read_text(errors="replace").splitlines():
        match = _STEP_RE.search(line)
        if match is None:
            continue
        step = int(match.group("step"))
        key = (int(match.group("outer")), int(match.group("pass")))
        if previous is not None and key != previous:
            base += int(rows[-1]["steps"])
        previous = key
        row = {
            "global_step": base + step,
            "outer": int(match.group("outer")) - 1,
            "pass": int(match.group("pass")),
            "step": step,
            "steps": int(match.group("steps")),
            "loss": float(match.group("loss")),
            "L_pde": float(match.group("L_pde")),
            "L_per": float(match.group("L_per")),
            "L_bc": float(match.group("L_bc")),
            "L_theta": float(match.group("L_theta")),
            "L_cav": float(match.group("L_cav")),
            "eps": float(match.group("eps")),
            "lr": float(match.group("lr")),
        }
        for name in ("psi_max", "psi_std_x", "res_scaled", "grad_norm"):
            raw = match.group(name)
            row[name] = None if raw is None else float(raw)
        rows.append(row)
    return rows


def save_tables(payload: dict, csv_dir: Path) -> list[Path]:
    """One CSV per figure, with the columns Origin plots directly."""
    csv_dir = Path(csv_dir)
    written = []
    y = _mm(payload["y"])
    axial_rows = []
    h_next = payload.get("h_next")
    pf = payload.get("pf")
    pasp = payload.get("pasp")
    for i, y_mm in enumerate(y):
        axial_rows.append({
            "y_mm": float(y_mm),
            "H0": float(payload["h0"][i]),
            "H": float(payload["h"][i]),
            "H_next": None if h_next is None else float(h_next[i]),
            "p_sc_MPa": float(payload["psc"][i]) / 1e6,
            "p_f_MPa": None if pf is None else float(pf[i]) / 1e6,
            "p_asp_MPa": None if pasp is None else float(pasp[i]) / 1e6,
        })
    written.append(_write_csv(
        csv_dir / "01_axial_gap_pressure.csv",
        ["y_mm", "H0", "H", "H_next", "p_sc_MPa", "p_f_MPa", "p_asp_MPa"],
        axial_rows,
    ))

    if pf is not None and pasp is not None:
        split_rows = [
            {
                "y_mm": float(y_mm),
                "p_f_MPa": float(pf[i]) / 1e6,
                "p_asp_MPa": float(pasp[i]) / 1e6,
                "p_f_plus_pasp_MPa": float(pf[i] + pasp[i]) / 1e6,
                "p_sc_MPa": float(payload["psc"][i]) / 1e6,
            }
            for i, y_mm in enumerate(y)
        ]
        written.append(_write_csv(
            csv_dir / "14_load_split.csv",
            ["y_mm", "p_f_MPa", "p_asp_MPa", "p_f_plus_pasp_MPa", "p_sc_MPa"],
            split_rows,
        ))

    x = _mm(payload["x"])
    psi = np.asarray(payload["psi"])
    theta = np.asarray(payload["theta"])
    field_rows = [
        {
            "x_mm": float(x[j]),
            "y_mm": float(y[i]),
            "Psi": float(psi[i, j]),
            "theta": float(theta[i, j]),
        }
        for i in range(psi.shape[0])
        for j in range(psi.shape[1])
    ]
    written.append(_write_csv(csv_dir / "02_psi_theta.csv", ["x_mm", "y_mm", "Psi", "theta"], field_rows))

    angle = np.degrees(np.asarray(payload["angle"]))
    ut = payload.get("ut")
    texture_rows = [
        {
            "y_mm": float(y[i]),
            "angle_deg": float(angle[i]),
            "kappa": float(payload["kappa"][i]),
            "u_t_mm": None if ut is None else float(ut[i]) * 1e3,
        }
        for i in range(y.size)
    ]
    written.append(_write_csv(
        csv_dir / "03_texture.csv",
        ["y_mm", "angle_deg", "kappa", "u_t_mm"],
        texture_rows,
    ))

    if "tau_f" in payload and "tau_asp" in payload:
        traction_rows = [
            {
                "y_mm": float(y[i]),
                "tau_f_MPa": float(payload["tau_f"][i]) / 1e6,
                "tau_asp_MPa": float(payload["tau_asp"][i]) / 1e6,
            }
            for i in range(y.size)
        ]
        written.append(_write_csv(
            csv_dir / "04_traction.csv",
            ["y_mm", "tau_f_MPa", "tau_asp_MPa"],
            traction_rows,
        ))

    if "q_y" in payload:
        flow_rows = [{"y_mm": float(y[i]), "q_Y": float(payload["q_y"][i])} for i in range(y.size)]
        written.append(_write_csv(csv_dir / "05_axial_flow.csv", ["y_mm", "q_Y"], flow_rows))

    if "h" in payload and "angle" in payload:
        from physics import fluid_gap

        cfg = Config()
        h_nom = np.asarray(payload["h"], dtype=float)
        h_fl = fluid_gap(h_nom, cfg)
        _, _, _, unrotated, rotated = _flow_factor_data(payload)
        factor_rows = []
        for i in range(y.size):
            row = {
                "y_mm": float(y[i]),
                "H_nom": float(h_nom[i]),
                "H_fl": float(h_fl[i]),
                "angle_deg": float(np.degrees(payload["angle"][i])),
            }
            row.update({key: float(value[i]) for key, value in unrotated.items()})
            row.update({key: float(value[i]) for key, value in rotated.items()})
            factor_rows.append(row)
        columns = ["y_mm", "H_nom", "H_fl", "angle_deg"]
        columns += list(unrotated.keys()) + list(rotated.keys())
        written.append(_write_csv(csv_dir / "12_flow_factors.csv", columns, factor_rows))

    history = payload.get("history") or []
    if history:
        columns = [
            "outer", "action", "res_scaled", "load", "film_inc", "kappa_err",
            "theta_min", "cav_frac",
            "beta", "applied", "mu", "temperature", "q_ring_mm3s", "torque",
            "p_max_MPa", "p_max_over_Q", "h_nom_min", "on_floor",
            "Q_shear_mm3s", "Q_pres_mm3s", "per_psi_max", "per_dpsi_max",
        ]
        written.append(_write_csv(csv_dir / "06_outer_history.csv", columns, history))

    heat_rows = [
        {"outer": record.get("outer"), "temperature_C": record.get("temperature"), "mu_Pa_s": record.get("mu")}
        for record in history
        if record.get("temperature") is not None
    ]
    if heat_rows:
        written.append(_write_csv(
            csv_dir / "07_heat_history.csv",
            ["outer", "temperature_C", "mu_Pa_s"],
            heat_rows,
        ))

    q_ring = _scalar(payload.get("q_ring"))
    torque = _scalar(payload.get("torque"))
    if q_ring is not None and torque is not None:
        written.append(_write_csv(
            csv_dir / "08_leakage_torque.csv",
            ["name", "value", "reference"],
            [
                {"name": "leakage_mm3_s", "value": q_ring * 1e9, "reference": Q_REF_MM3S},
                {"name": "torque_Nm", "value": torque, "reference": TORQUE_REF},
            ],
        ))

    trace = payload.get("trace") or []
    if trace:
        written.append(_write_csv(
            csv_dir / "09_inner_convergence.csv",
            [
                "global_step", "outer", "pass", "step", "steps",
                "loss", "L_pde", "L_per", "L_bc", "L_theta", "L_cav",
                "eps", "lr", "psi_max", "psi_std_x", "res_scaled", "grad_norm",
            ],
            trace,
        ))
    return written


def _heat(payload: dict, fig_dir: Path) -> Path | None:
    history = payload.get("history") or []
    xs, temp = _series(history, "temperature")
    if xs.size == 0:
        return None
    mu = np.array([
        float(record["mu"])
        for record in history
        if record.get("temperature") is not None
    ])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(xs, temp, color="C3", marker="o", ms=3.5, label="温度")
    ax.set_xlabel("外环步")
    ax.set_ylabel("整体温度 / °C")
    ax.grid(True, alpha=0.3)
    twin = ax.twinx()
    twin.plot(xs, mu, color="C0", marker="s", ms=3.5, label="粘度")
    twin.set_ylabel(r"粘度 $\mu$ / Pa·s")
    lines = ax.get_lines() + twin.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="best")
    ax.set_title("温度与粘度")
    return _save(fig, fig_dir / "07_heat_history.png")


def _scalars(payload: dict, fig_dir: Path) -> Path | None:
    q_ring = _scalar(payload.get("q_ring"))
    torque = _scalar(payload.get("torque"))
    if q_ring is None or torque is None:
        return None
    q_mm3s = q_ring * 1e9
    labels = ["反向泵送率（油侧 y=0, He 约定）/ mm³/s", "摩擦力矩 / N·m"]
    predicted = [q_mm3s, torque]
    reference = [Q_REF_MM3S, TORQUE_REF]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4))
    for ax, name, pred, ref in zip(axes, labels, predicted, reference):
        ax.bar([0, 1], [pred, ref], color=["C0", "0.65"], width=0.62)
        ax.set_xticks([0, 1], ["本次", "He 等 2025"])
        ax.set_ylabel(name)
        ax.grid(True, axis="y", alpha=0.3)
        low = min(0.0, pred, ref)
        high = max(0.0, pred, ref)
        pad = 0.22 * max(high - low, 1.0)
        ax.set_ylim(low - (pad if low < 0.0 else 0.0), high + pad)
        number = (lambda value: f"{value:.0f}") if "力矩" in name else (lambda value: f"{value:.2f}")
        ax.text(0, pred, number(pred), ha="center", va="bottom" if pred >= 0 else "top")
        ax.text(1, ref, number(ref), ha="center", va="bottom" if ref >= 0 else "top")
    temperature = _scalar(payload.get("temperature"))
    mu = _scalar(payload.get("mu"))
    extra = []
    if temperature is not None:
        extra.append(f"整体温度 {temperature:.2f} °C")
    if mu is not None:
        extra.append(f"粘度 {mu:.4f} Pa·s")
    q_mean = _scalar(payload.get("q_ring_mean"))
    q_contact = _scalar(payload.get("q_ring_contact"))
    if q_mean is not None:
        extra.append(f"Y 平均 {q_mean*1e9:.1f} / 接触线 {0.0 if q_contact is None else q_contact*1e9:.1f} mm³/s")
    fig.suptitle("反向泵送率（油侧，He 约定）与摩擦力矩" + ("\n" + "，".join(extra) if extra else ""))
    fig.tight_layout()
    return _save(fig, fig_dir / "08_leakage_torque.png")


def save_figures(payload: dict, fig_dir: Path) -> list[Path]:
    """Write every figure the saved fields can support. Returns the file paths."""
    _font()
    fig_dir = Path(fig_dir)
    written = []
    skipped = []
    makers = (
        ("轴向膜厚与压力", lambda: _axial(payload, fig_dir)),
        ("载荷分配", lambda: _load_split(payload, fig_dir)),
        ("压力与空化场", lambda: _fields(payload, fig_dir)),
        ("纹理角", lambda: _texture(payload, fig_dir)),
        ("切应力", lambda: _traction(payload, fig_dir)),
        ("由 Ψ 还原 p_f", lambda: _film_pressure(payload, fig_dir)),
        ("GW 正算 p_asp", lambda: _asperity_pressure(payload, fig_dir)),
        ("流量因子（未旋转）", lambda: _flow_factors_unrotated(payload, fig_dir)),
        ("流量因子（旋转后）", lambda: _flow_factors_rotated(payload, fig_dir)),
        ("轴向流量", lambda: _flow(payload, fig_dir)),
        ("外环收敛", lambda: _history(payload, fig_dir)),
        ("内层收敛", lambda: _inner(payload, fig_dir)),
        ("温度与粘度", lambda: _heat(payload, fig_dir)),
        ("泄漏与力矩", lambda: _scalars(payload, fig_dir)),
    )
    for name, maker in makers:
        path = maker()
        if path is None:
            skipped.append(name)
        else:
            written.append(path)
    if skipped:
        print("未写出（对应的量还没有算到）：" + "、".join(skipped))
    written.extend(save_tables(payload, fig_dir.parent / "csv"))
    return written


def load_result(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    with np.load(out_dir / "step1_fields.npz") as data:
        payload = {key: np.array(data[key]) for key in data.files}
    history_path = out_dir / "step1_history.json"
    payload["history"] = json.loads(history_path.read_text()) if history_path.exists() else []
    trace_path = out_dir / "inner_trace.json"
    if trace_path.exists():
        payload["trace"] = json.loads(trace_path.read_text())
    else:
        log_path = out_dir.parent / "out.log"
        if log_path.exists():
            payload["trace"] = parse_training_log(log_path)
    return payload


def main():
    cfg = Config()
    written = save_figures(load_result(cfg.out_dir), cfg.out_dir / "figures")
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
