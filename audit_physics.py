"""Reproducible audit of the step-1 physics.

Every number quoted in AUDIT_physics.md comes from this script. It never
trains the network; it only evaluates the deterministic pieces (GW table,
flow factors, influence matrices, the exact 1-D Reynolds solution, the
thermal balance) plus the saved fields from the last run.

    python audit_physics.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from params import Config
from run_step1 import load_psc
from physics import (
    GreenwoodWilliamson,
    asperity_traction,
    average_gap,
    fluid_gap,
    friction_torque,
    greenwood_integral,
    initial_gap,
    lip_traction,
    load_ratio,
    normal_matrix,
    phi_f,
    phi_fp,
    phi_fs_single,
    pumping_rate,
    rotate_flow,
    tangential_matrix,
    temperature_rise,
)

CFG = Config()
SIGMA = CFG.sigma
HERE = Path(__file__).resolve().parent


def _banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def load_case():
    y, psc = load_psc(CFG)
    gw = GreenwoodWilliamson(CFG)
    h0 = np.clip(initial_gap(CFG, psc, y, gw), gw.h_grid[0], CFG.h_max)
    return psc, y, gw, h0


# ---------------------------------------------------------------------------
def sec0_scales(psc, y, gw, h0):
    _banner("0) 基本尺度")
    print(f"  sigma        = {SIGMA:.3e} m   (sigma1={CFG.sigma1}, sigma2={CFG.sigma2})")
    print(f"  Lx=Ly        = {CFG.length_x:.3e} m   K=Lx/Ly = {CFG.aspect:.4f}")
    print(f"  xi           = {CFG.xi(CFG.mu_ref):.4f}   6xi (轴承数) = {6 * CFG.xi(CFG.mu_ref):.4f}")
    print(f"  p_oil/p_mud  = {CFG.p_oil/1e6:.4f} / {CFG.p_mud/1e6:.4f} MPa   dp = {CFG.delta_p/1e6:.4f} MPa")
    print(f"  Psi          = [{CFG.phi_oil:.4f}, {CFG.phi_mud:.4f}]   Dirichlet 跨度 {CFG.phi_mud-CFG.phi_oil:.4f}")
    print(f"  H0           = [{h0.min():.4f}, {h0.max():.4f}]")
    print(f"    H0 < 0     : {int((h0 < 0).sum())}/{CFG.n_y}")
    print(f"    H0 < {CFG.flow_fit_h}  : {int((h0 < CFG.flow_fit_h).sum())}/{CFG.n_y}   (流量因子拟合域外)")
    print(f"    H0 < {CFG.h_min}   : {int((h0 < CFG.h_min).sum())}/{CFG.n_y}   (流体地板下)")
    print(f"  最小平均间隙 = {h0.min()*SIGMA*1e6:.4f} um  (干涉)")


def sec1_cavitation(psc, y, gw, h0):
    _banner("1) 空化可达性")
    lo = min(CFG.phi_oil, CFG.phi_mud)
    print(f"  Psi 下界(Dirichlet) = {lo:.4f}  ->  p = {lo*CFG.delta_p+CFG.p_cav:.4f} Pa")
    print(f"  空化阈值 Psi        = {(CFG.p_cav-CFG.p_cav)/CFG.delta_p:.4f}")
    print(f"  需要压力下降        = {lo*CFG.delta_p/1e6:.4f} MPa 才能空化")
    print(f"  而 Psi 动态范围只有  = {(CFG.phi_mud-CFG.phi_oil):.4f}")
    print("  => 本工况下 JFO 空化子模型不激活")


def sec2_pretilt_rhs(psc, y, gw, h0):
    _banner("2) 倾角前 RHS 是否恒为 0")
    xi6 = 6.0 * CFG.xi(CFG.mu_ref)
    for adeg in (0.0, -1.0, -2.0, -19.2):
        ang = np.full_like(h0, 0.5 * math.pi + math.radians(adeg))
        fac = rotate_flow(fluid_gap(h0, CFG), ang, CFG.gamma, CFG.sigma1, CFG.sigma2)
        dphi = np.gradient(fac["phi_scy"], np.linspace(0.0, 1.0, CFG.n_y))
        print(
            f"  alpha={adeg:7.2f} deg : max|phi_scy|={np.abs(fac['phi_scy']).max():.4e}  "
            f"max|dphi_scy/dY|={np.abs(dphi).max():.4e}  "
            f"剪切源 6xi*max|dphi|={xi6*np.abs(dphi).max():.4e}"
        )
    print("  H_T 只随 Y 变化 => d(H_T)/dX = 0；无空化时 density=1 => Couette 项恒为 0")
    print("  => alpha=0 时 RHS ≡ 0，Reynolds 退化为纯椭圆型，解沿 X 必须严格均匀")


def sec3_compliance(psc, y, gw, h0):
    _banner("3) 柔度矩阵 C 的增益与谱")
    C = normal_matrix(CFG, y)
    Cmu = C / SIGMA * 1e6            # sigma/MPa
    row = Cmu.sum(axis=1)
    print(f"  行和 C_rowsum : mean={row.mean():.1f}  max={row.max():.1f}  min={row.min():.1f}  [sigma/MPa]")
    print(f"  对角 C_ii     : mean={np.diag(Cmu).mean():.2f} sigma/MPa")
    print(f"  行和/对角      = {row.mean()/np.diag(Cmu).mean():.1f} 倍 (远场主导)")
    sv = np.linalg.svd(Cmu, compute_uv=False)
    print(f"  奇异值 sigma_1={sv[0]:.1f}  sigma_2={sv[1]:.1f}  sigma_mid={sv[len(sv)//2]:.4f}  sigma_min={sv[-1]:.4f}  [sigma/MPa]")
    print(f"  条件数 = {sv[0]/sv[-1]:.2e}  (近奇异模态)")
    tol_p = CFG.film_tol / (sv[0] / 1e6)
    print(f"  film_tol={CFG.film_tol} sigma 对应逐点压力容差 = {tol_p:.4e} Pa")
    print(f"  press_tol={CFG.press_tol} * dp 对应          = {CFG.press_tol*CFG.delta_p:.4e} Pa")
    print(f"  => 两个判据差 {CFG.press_tol*CFG.delta_p/tol_p:.1f} 倍")


def sec4_gw_stiffness(psc, y, gw, h0):
    _banner("4) GW 刚度 dp_asp/dH")
    dp = -np.gradient(gw.pressure, gw.h_grid)
    d0 = np.interp(h0, gw.h_grid, dp)
    print(f"  @H0 : median={np.median(d0)/1e6:.4f} MPa/sigma   max={d0.max()/1e6:.4f} MPa/sigma")
    print(f"  @H=0: {np.interp(0.0, gw.h_grid, dp)/1e6:.4f} MPa/sigma")
    print(f"  p_asp(H=0)={gw.pressure_of(0.0)/1e6:.4f} MPa ; p_asp(H={gw.h_grid[0]:.1f})={gw.pressure_max/1e6:.4f} MPa")
    print(f"  psc 峰值={psc.max()/1e6:.4f} MPa")
    print(f"  => 0.10 MPa 的流体压力只能推动 {0.1e6/np.median(d0):.4f} sigma 的膜厚")
    print(f"     而 film_tol = {CFG.film_tol} sigma  -> 耦合信号 ~ 容差")


def sec5_film_spectrum(psc, y, gw, h0):
    _banner("5) 膜厚迭代 Jacobian 谱与 beta 稳定界")
    C = normal_matrix(CFG, y)
    dp = -np.gradient(gw.pressure, gw.h_grid)
    D = np.diag(np.interp(h0, gw.h_grid, dp))
    A = (C @ D) / SIGMA
    ev = np.linalg.eigvals(A).real
    ev = np.sort(ev)
    print(f"  A = C*(dp_asp/dH)/sigma : lam_max={ev.max():.3f}  lam_min={ev.min():.3e}")
    print(f"  条件数 = {ev.max()/max(abs(ev.min()), 1e-30):.3e}")
    print(f"  线性稳定界 2/lam_max = {2/ev.max():.6f}   (params 注释 0.0061)")
    for beta in (CFG.omega_h, 3e-3, 4e-3, 5e-3, CFG.beta_max):
        vals = np.abs(1.0 - beta * ev)
        k = int(np.argmax(vals))
        tag = "稳定" if vals.max() < 1.0 else "不稳定"
        print(
            f"  beta={beta:.4f}: rho={vals.max():.6f} {tag}  最慢模态 lam={ev[k]:.4f} "
            f"-> 每外环 x{vals[k]:.6f}"
        )
    slow = np.abs(1.0 - CFG.omega_h * ev).max()
    if slow < 1.0:
        need = math.log(CFG.film_tol / 5.774) / math.log(slow)
        print(f"  从 film_inc=5.774 降到 film_tol={CFG.film_tol}：需 {need:.0f} 个外环")
        print("  => 但实际每外环施加 |dH| = beta*film_inc ~ 1e-2 sigma，而需要移动 O(1) sigma")


def sec6_dual_norm(psc, y, gw, h0):
    _banner("6) 双重范数不一致的构造")
    C = normal_matrix(CFG, y)
    frac = (y - y[0]) / (y[-1] - y[0])
    pf = CFG.p_oil + (CFG.p_mud - CFG.p_oil) * frac
    r = pf + gw.pressure_of(h0) - psc
    print(f"  H0 构造残差: max|r|={np.abs(r).max()/1e6:.6f} MPa, load_ratio={load_ratio(pf, gw.pressure_of(h0), psc, y):.3e}")
    pert = 0.30e6 * np.sin(2.0 * math.pi * frac)
    r2 = r + pert
    print(f"  叠加整周期正弦扰动(幅值 0.30 MPa, 积分为 0):")
    print(f"     max|r2|={np.abs(r2).max()/1e6:.4f} MPa   load_ratio={load_ratio(pf + pert, gw.pressure_of(h0), psc, y):.3e}")
    print(f"     对应 film_inc = max|C r2|/sigma = {np.max(np.abs(C @ r2))/SIGMA:.4f} sigma")
    print(f"     => load 判据通过(<{CFG.load_tol}),  film 判据失败(>{CFG.film_tol})")


def sec7_exact_1d(psc, y, gw, h0):
    _banner("7) 精确 1D 解（解析残差恒为 0）")
    xi6 = 6.0 * CFG.xi(CFG.mu_ref)
    N = 20001
    Yf = np.linspace(0.0, 1.0, N)
    hf = np.interp(Yf, np.linspace(0.0, 1.0, CFG.n_y), fluid_gap(h0, CFG))

    def solve(kappa: float):
        ang = np.full(N, 0.5 * math.pi - math.atan(kappa))
        fac = rotate_flow(hf, ang, CFG.gamma, CFG.sigma1, CFG.sigma2)
        Kyy = fac["phi_yy"] * hf ** 3
        src = xi6 * fac["phi_scy"]
        inv = 1.0 / Kyy
        C = ((CFG.phi_mud - CFG.phi_oil) - np.trapz(src * inv, Yf)) / np.trapz(inv, Yf)
        dP = (src + C) * inv
        Psi = np.concatenate([[CFG.phi_oil], CFG.phi_oil + np.cumsum((dP[:-1] + dP[1:]) * 0.5 * np.diff(Yf))])
        return fac, dP, Psi

    hdr = f"{'kappa':>7} | {'phi_scy 范围':>26} | {'6xi*phi_scy':>26} | {'|Psi_prime|max':>14} | {'内层宽':>10} | {'Psi 跨度':>10}"
    print(hdr)
    print("-" * len(hdr))
    for kappa in (0.0, 0.012, 0.035, 0.10, 0.349):
        fac, dP, Psi = solve(kappa)
        w = 0.1 / max(abs(dP).max(), 1e-30)
        print(
            f"{kappa:7.3f} | [{fac['phi_scy'].min():+.3e},{fac['phi_scy'].max():+.3e}] | "
            f"[{xi6*fac['phi_scy'].min():+11.2f},{xi6*fac['phi_scy'].max():+11.2f}] | "
            f"{abs(dP).max():14.2f} | {w:10.4e} | {Psi.max()-Psi.min():10.6f}"
        )
    kappa = 0.035
    fac, dP, Psi = solve(kappa)
    print()
    print(f"  kappa = {kappa} (日志实测值) 时：")
    print(f"    |dPsi/dY|max = {abs(dP).max():.4f}   Dirichlet 跨度只有 {CFG.phi_mud-CFG.phi_oil:.4f}")
    print(f"    压力降集中宽度 = {0.1/abs(dP).max():.4e}   网格 dy = {1.0/CFG.n_y:.4e}")
    print(f"    => 内层只有 {0.1/abs(dP).max()/(1.0/CFG.n_y):.2f} 个采样点")
    print(f"    Psi 峰值 = {Psi.max():.6f}  (远超 Dirichlet 上界 {CFG.phi_mud:.4f})")
    print(f"  把 Kyy*Psi'=6xi*phi_scy+C 代回原方程 => 解析残差严格为 0")
    print("  => out.log 卡在 res=2e-2 是表示误差，不是方程无解")
    print("  => pinn.features() 中 Y 只有裸 y 一个线性输入（pinn.py:69）")


def sec8_residual_decomp():
    _banner("8) 保存状态的残差分解")
    path = CFG.out_dir / "step1_fields.npz"
    if not path.exists():
        print(f"  跳过：{path} 不存在")
        return
    d = np.load(path)
    psi, angle, h = d["psi"], d["angle"], d["h"]
    ny, nx = psi.shape
    K = CFG.aspect
    xi6 = 6.0 * CFG.xi(float(d["mu"]))
    yn = np.linspace(0.0, 1.0, ny)
    dx = 1.0 / nx
    hf = fluid_gap(h, CFG)
    fac = rotate_flow(hf, angle, CFG.gamma, CFG.sigma1, CFG.sigma2)
    h3 = hf ** 3
    kxx, kyy, kxy = fac["phi_xx"] * h3, fac["phi_yy"] * h3, fac["phi_xy"] * h3
    dkyy = np.gradient(kyy, yn)
    dkxy = np.gradient(kxy, yn)
    dphi = np.gradient(fac["phi_scy"], yn)
    ht = np.maximum(average_gap(h), 0.0)

    def residual(P):
        dPx = (np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)) / (2.0 * dx)
        ddPx = (np.roll(P, -1, axis=1) - 2.0 * P + np.roll(P, 1, axis=1)) / dx ** 2
        dPy = np.gradient(P, yn, axis=0)
        ddPy = np.gradient(dPy, yn, axis=0)
        ddx_dPy = np.gradient(dPx, yn, axis=0)
        div = (
            kxx[:, None] * ddPx
            + kxy[:, None] * K * ddx_dPy
            + kyy[:, None] * K ** 2 * ddPy
            + dkyy[:, None] * K ** 2 * dPy
            + kxy[:, None] * K * dPx
            + dkxy[:, None] * K * dPx
        )
        rhs = xi6 * K * dphi[:, None]
        return div - rhs

    R = residual(psi)
    Pbar = np.broadcast_to(psi.mean(axis=1, keepdims=True), psi.shape).copy()
    Rb = residual(Pbar)
    print(f"  max|R| 原始        = {np.abs(R).max():.4e}   res_scaled = {np.abs(R).max()/xi6:.4e}")
    print(f"  max|R| X-均值      = {np.abs(Rb).max():.4e}   res_scaled = {np.abs(Rb).max()/xi6:.4e}")
    stdx = np.std(psi, axis=1)
    share = (np.abs(R).max() - np.abs(Rb).max()) / np.abs(R).max() * 100.0
    print(f"  psi 沿 X 的 std    : mean={stdx.mean():.4e}  max={stdx.max():.4e}  (跨度的 {100*stdx.max()/0.1:.1f}%)")
    print(f"  => X 向虚假波动贡献了 {share:.0f}% 的残差；精确解沿 X 严格常数")


def sec9_gap_table(psc, y, gw, h0):
    _banner("9) 双 gap 不一致表")
    print(f"  {'H_nom':>7} {'H_fl':>8} {'phi_xx':>8} {'phi_yy':>8} {'H_fl^3':>10} {'p_asp(MPa)':>12} {'平均间隙':>10}")
    for H in (-1.16, -0.5, 0.0, 0.5, 0.75, 1.5, 3.5):
        a = np.array([H])
        fl = float(fluid_gap(a, CFG)[0])
        fc = rotate_flow(np.array([fl]), np.array([0.5 * math.pi]), CFG.gamma, CFG.sigma1, CFG.sigma2)
        print(
            f"  {H:7.2f} {fl:8.4f} {float(fc['phi_xx'][0]):8.4f} {float(fc['phi_yy'][0]):8.4f} "
            f"{fl**3:10.5f} {float(gw.pressure_of(a)[0])/1e6:12.4f} {float(average_gap(a)[0]):10.4f}"
        )
    hf = fluid_gap(h0, CFG)
    nom = h0[h0 < CFG.h_min]
    print(f"  H_nom 在 [0,{CFG.h_min}] 的节点 ({nom.size} 个): 跨度 {nom.max()-nom.min():.3f} sigma")
    print(f"  对应 H_fl 跨度 : {hf[h0<CFG.h_min].max()-hf[h0<CFG.h_min].min():.4f}  (变化 {hf[h0<CFG.h_min].max()/hf[h0<CFG.h_min].min():.4f} 倍)")


def sec10_gw_fit(psc, y, gw, h0):
    _banner("10) GW 数值积分 vs 文档拟合式")
    # pref multiplies the NORMALISED G(H) = ∫_H^∞ (z−H)^{3/2} φ(z) dz.
    # The 1/√(2π) lives inside G, so it must NOT appear here again. (It used to,
    # which suppressed every "code" entry in this table by √(2π)=2.5066 — the
    # chi columns were unaffected, so only the MPa magnitudes were wrong.)
    pref = (4.0 / 3.0) * CFG.young_star * CFG.eta * math.sqrt(CFG.asperity_radius) * SIGMA ** 1.5
    assert abs(pref * greenwood_integral(0.0) / math.sqrt(2.0 * math.pi) - float(gw.pressure_of(0.0))) < 1.0e-6
    print("  文档第 3277 行自述：拟合值比数值计算大 10 倍")
    print(f"  {'H':>7} {'代码(MPa)':>12} {'fitA(MPa)':>12} {'chi_A':>8} {'fitB(MPa)':>12} {'chi_B':>8}")
    for H in (-1.17, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0):
        Gc = greenwood_integral(H) / math.sqrt(2.0 * math.pi)
        A = 10.0 ** (-0.1973 * H ** 2 - 0.4199 * H ** 2 + 0.4929)
        B = 10.0 ** (-0.1973 * H ** 2 - 0.4199 * H + 0.4929)
        print(
            f"  {H:7.2f} {pref*Gc/1e6:12.4f} {pref*A/1e6:12.4f} {A/Gc:8.2f} "
            f"{pref*B/1e6:12.4f} {B/Gc:8.2f}"
        )
    print()
    Hg = np.linspace(-2.0, 12.0, 281)
    num = np.array([greenwood_integral(h) for h in Hg]) / math.sqrt(2.0 * math.pi)
    fitA = 10.0 ** (-0.6172 * Hg ** 2 + 0.4929)
    frac = (y - y[0]) / (y[-1] - y[0])
    pf = CFG.p_oil + (CFG.p_mud - CFG.p_oil) * frac
    need = np.maximum(psc - pf, 1e-3)
    for name, pres in (("代码:数值积分", pref * num), ("文档:拟合式", pref * fitA)):
        dec = np.minimum.accumulate(pres)
        H0 = np.interp(need, dec[::-1], Hg[::-1])
        print(
            f"  {name:14s}: H0 in [{H0.min():6.3f},{H0.max():5.3f}]  "
            f"H0<0: {int((H0<0).sum())}/{CFG.n_y}  H0<0.75: {int((H0<0.75).sum())}/{CFG.n_y}"
        )
    print("  => 最上游输入未定，结果不可比")


def sec11_traction(psc, y, gw, h0):
    _banner("11) 牵引分解")
    tau_f, phifs = lip_traction(CFG, h0, np.full_like(h0, 0.5 * math.pi), CFG.mu_ref, np.zeros(CFG.n_y))
    tau_a = asperity_traction(CFG, gw.pressure_of(h0))
    Itf, Ita = np.trapz(tau_f, y), np.trapz(tau_a, y)
    print(f"  tau_f in [{tau_f.min()/1e3:.2f},{tau_f.max()/1e3:.2f}] kPa   int = {Itf:.3f} N/m")
    print(f"  tau_a in [{tau_a.min()/1e3:.2f},{tau_a.max()/1e3:.2f}] kPa   int = {Ita:.3f} N/m ({100*Ita/(Itf+Ita):.1f}%)")
    print(f"  => 纹理倾角 {100*Ita/(Itf+Ita):.0f}% 由 tau_a = 0.2*p_asp 驱动")
    print(f"  => p_asp>0 只在 nominal H<0 的干涉区 ({int((h0<0).sum())}/{CFG.n_y} 节点)")
    print()
    print(f"  {'H_fl':>7} {'phi_f':>9} {'phi_fs':>9} {'phi_fp':>9} {'muU/h (Pa)':>13} {'tau_f (MPa)':>13}")
    for H in (0.70, 0.75, 1.0, 2.0, 3.5):
        a = np.array([H])
        gap = a * SIGMA
        print(
            f"  {H:7.2f} {float(phi_f(a)[0]):9.4f} {float(phi_fs_single(a, CFG.gamma)[0]):9.4f} "
            f"{float(phi_fp(a, CFG.gamma)[0]):9.4f} {CFG.mu_ref*CFG.speed/gap[0]:13.3e} "
            f"{CFG.mu_ref*CFG.speed/gap[0]*(float(phi_f(a)[0])-float(phi_fs_single(a, CFG.gamma)[0]))/1e6:13.4f}"
        )
    print("  => phi_f - phi_fs 在 H~0.7 只剩 0.126，把 muU/h ~ 3.4e5 Pa 压掉 90%")
    print("  => 文档表 4 定义 Phi_fs 的域为 0.5<H<7；138 个干涉节点全在外推边界上")
    Ct = tangential_matrix(CFG, y)
    ut = Ct @ (tau_f + tau_a)
    kap = np.gradient(ut, y)
    print(f"  C_t 最大行和 = {np.abs(Ct).sum(axis=1).max():.4e} m/Pa")
    print(f"  u_t in [{ut.min()*1e6:.3f},{ut.max()*1e6:.3f}] um ; max|kappa| = {np.abs(kap).max():.4f}")
    print(f"  1D 研究收敛边界 |kappa|<=0.0125 -> 物理想要的是它的 {np.abs(kap).max()/0.0125:.1f} 倍")
    print(f"  angle_step_max={CFG.angle_step_max} rad/外环 -> 需 {np.abs(kap).max()/CFG.angle_step_max:.0f} 个外环")


def sec12_saved_balance():
    _banner("12) 保存状态的逐点载荷平衡")
    path = CFG.out_dir / "step1_fields.npz"
    if not path.exists():
        print(f"  跳过：{path} 不存在")
        return
    d = np.load(path)
    y, psc, pf, pasp = d["y"], d["psc"], d["pf"], d["pasp"]
    r = pf + pasp - psc
    print(f"  int pf dy   = {np.trapz(pf, y)/1e3:.4f} kN/m")
    print(f"  int pasp dy = {np.trapz(pasp, y)/1e3:.4f} kN/m")
    print(f"  int psc dy  = {np.trapz(psc, y)/1e3:.4f} kN/m")
    print(f"  残差 max = {np.abs(r).max()/1e6:.4f} MPa  rms = {np.sqrt(np.mean(r**2))/1e6:.4f} MPa")
    print(f"  load_ratio = {load_ratio(pf, pasp, psc, y):.4e}")
    if y.size % 2 == 0:
        print(
            f"  => ∞-范数判据跳过：保存状态在 {y.size} 点网格上，"
            "二次柔度组装要求奇数网格；重跑 step-1 后再看"
        )
    else:
        print(f"  => 积分判据说完全平衡，∞-范数判据说差 {np.max(np.abs(normal_matrix(CFG, y) @ r))/SIGMA/CFG.film_tol:.1f}x film_tol")
    print(f"  h in [{d['h'].min():.4f},{d['h'].max():.4f}]  kappa max = {np.abs(d['kappa']).max():.4e}")
    print(f"  psi in [{d['psi'].min():.4f},{d['psi'].max():.4f}]  psi_std_x mean = {np.mean(np.std(d['psi'],axis=1)):.4e}")


def sec13_thermal(psc, y, gw, h0):
    _banner("13) 热平衡量级")
    tau_f, _ = lip_traction(CFG, h0, np.full_like(h0, 0.5 * math.pi), CFG.mu_ref, np.zeros(CFG.n_y))
    tau_a = asperity_traction(CFG, gw.pressure_of(h0))
    M = friction_torque(CFG, tau_f + tau_a, y)
    P = M * CFG.speed / CFG.radius
    dpsi_dy = np.gradient(
        CFG.phi_oil + (CFG.phi_mud - CFG.phi_oil) * np.linspace(0.0, 1.0, CFG.n_y),
        np.linspace(0.0, 1.0, CFG.n_y),
    )
    flow = pumping_rate(CFG, h0, np.full_like(h0, 0.5 * math.pi), CFG.mu_ref, np.zeros(CFG.n_y), dpsi_dy)
    q = flow["q_ring"]
    rise = temperature_rise(CFG, P, q)
    struct = 2.0 * math.pi * CFG.radius * CFG.heat_length * CFG.h_eff
    leak = CFG.density * abs(q) * CFG.cp
    print(f"  M = {M:.2f} N.m   P = M*U/R = {P:.2f} W")
    print(f"  Q_ring = {q*1e9:.4e} mm^3/s")
    print(f"  结构散热 = 2*pi*R*L_h*h_eff = {struct:.1f} W/K")
    print(f"  泄漏携热 = rho*|Q|*cp        = {leak:.4e} W/K   (差 {struct/leak:.1e} 倍)")
    print(f"  dT = {rise:.4f} K   dmu = {CFG.mu_ref*(1-math.exp(-CFG.beta*rise)):.4e}  vs mu_tol={CFG.mu_tol}")
    print("  >> 力矩 1e5 N.m 量级需核对几何常数 (R=6 m?)")
    print("  >> Q_ring 依赖 H_fl^3；H_fl 被压到 0.700 => H_fl^3=0.345，泄漏可能被低估 ~10x")


def main():
    psc, y, gw, h0 = load_case()
    sec0_scales(psc, y, gw, h0)
    sec1_cavitation(psc, y, gw, h0)
    sec2_pretilt_rhs(psc, y, gw, h0)
    sec3_compliance(psc, y, gw, h0)
    sec4_gw_stiffness(psc, y, gw, h0)
    sec5_film_spectrum(psc, y, gw, h0)
    sec6_dual_norm(psc, y, gw, h0)
    sec7_exact_1d(psc, y, gw, h0)
    sec8_residual_decomp()
    sec9_gap_table(psc, y, gw, h0)
    sec10_gw_fit(psc, y, gw, h0)
    sec11_traction(psc, y, gw, h0)
    sec12_saved_balance()
    sec13_thermal(psc, y, gw, h0)
    print()
    print("=" * 78)
    print("审计完成。见 AUDIT_physics.md")
    print("=" * 78)


if __name__ == "__main__":
    main()
