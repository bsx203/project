# 代码 vs He et al. (2025) 一致性审计

- 对照对象：
  - He et al., *Lubricants* 2025, 13, 413，Table 1（MDPI 原文）
  - He et al. 补充材料 File S1，式 (S1)–(S12)（`docs/theory/总结/lubricants-3791075-supplementary-File S1.md`）
  - 课题理论文档 `docs/theory/总结/PINN求解多物理场理论.md`
- 代码：`params.py`、`physics.py`、`pinn.py`、`run_step1.py`
- 结论：**方程形式大多与 S1–S12 一致；但剪切流量因子的符号链不是 He 补充材料给出的，当前取法导致负压/负 Q；另有一组参数/归一化与 He 或理论文档不一致。**

---

## 1. 关键结论（会改变压力/Q 符号的）

### 1.1 单表面 φ_sc 被误套了两面合成（首要问题，已修正）

He S1 直接使用单表面 **φ_scx、φ_scy**；本工况轴光滑/刚体（σ1=0），只有唇面粗糙（σ2=σ），因此只需要唇面的 φ_sc，**不需要**两面合成 φ_s = Vr1 φ1 − Vr2 φ2。

旧代码 `physics.py`：

```python
sign = vr1 - vr2          # σ1=0, σ2=σ -> -1
scx = sign * phi_sc_single(h, gamma)
scy = sign * phi_sc_single(h, 1/gamma)
phi_scy = sc * (scy - scx)
```

这个 `sign=-1` 是把两面合成公式误用到单表面上，给 φ_sc 多加了一个负号。后果（he_iso，κ=0.0434，angle=87.5°）：

- φ_scx、φ_scy 被整体乘 −1；
- 文档/Lo 的旋转公式给出 φ_scy<0；
- He S2 的 q_Y 剪切项 6ξφ_scy<0，Q<0；
- 剪切源把压力往下推（−0.212 MPa 谷）。

**修正（2026-12-02）**：移除 sign，直接用单表面 φ_sc：

```python
scx = phi_sc_single(h, gamma)
scy = phi_sc_single(h, 1.0/gamma)
phi_scx = c2*scx + s2*scy
phi_scy = sc * (scy - scx)   # 文档/Lo 旋转公式，未改
```

验证（he_iso 一维 ODE）：峰值 **+2.338 MPa @ Y=0.8625**，Q_ring=**+602.5 mm³/s**；PINN 300 步倾角冒烟 Q=**+1265.1 mm³/s**（符号已对，幅值未收敛）。旋转公式与文档一致，不再有“翻括号”的问题。

### 1.2 Q 的符号/定义

- He S2：`Q_y = (1/(12μ))σ³(P_ref−P_cav)∫q_Y dX`，`q_Y = −H³[...] + 6ξφ_scy`；补充材料称 `Q_y` 为 **reverse pumping rate**。
- **用户已确认 Q 就是 S2 的 reverse pumping rate**；代码 `physics.pumping_rate` 完全按 S2，取 `q_period[0]`（油侧 Y=0）乘 `periods`，没有额外负号。
- 理论文档 §11.1 的“泄漏率”公式带负号且只有压力项，是另一个量；不能拿它来给 S2 的 Q 加负号。
- 因此 Q<0 的责任完全在 \(q_Y<0\)，即 φ_scy<0；方案 1 修正后 Q 已变正（+602.5 mm³/s，油侧）。
- 仍待确认：He 的 Q 是取油侧 Y=0、泥侧 Y=1 还是 Y 平均；这会影响幅值，不影响本次符号结论。

### 1.3 压力归一化与边界值

三处来源不一致：

| 来源 | Δp 尺度 | 边界无量纲压力 |
|---|---|---|
| He Table 1（MDPI） | P_ref−P_cav = 1.0 MPa | P_o=1.0, P_ms=1.1 → 1.0/1.1 |
| He S1 补充材料 | 未明示 | **Φ=0（油侧），Φ=1（泥侧）** |
| 理论文档 §1.3 | **Δp_ref = p_sc,max^(0) − p_c** | Φ_L=(p_L−p_c)/Δp_ref, Φ_M=(p_M−p_c)/Δp_ref |

代码 `params.py`：
- `p_ref=1.0e6`，`delta_p=p_ref−p_cav=1.0 MPa`；
- `phi_oil=1.0`，`phi_mud=1.1`。

这与 He Table 1 一致，但与 S1 的 0/1 边界、理论文档的 `p_sc,max` 归一化不一致。对 **X 均匀 full-film 的 dimensional pressure**，我们验证过：把 `p_ref` 从 1.0 改成 5.12 MPa，dimensional 压力曲线完全不变（方程线性、ξ 和边界同比缩放）。因此它不是负压的根因，但会影响：
- F-Φ 的空化判据（Φ>0/<0 的绝对水平）；
- `xi`、无量纲残差、`L_pde` 的归一化；
- 与 He S1 边界条件的逐字一致性。

---

## 2. 参数表逐项对照

| 参数 | 代码 | He Table 1 / 文档 | 状态 |
|---|---|---|---|
| p_oil | 1.0 MPa | 1.0 MPa | ✅ |
| p_mud | 1.1 MPa | 1.1 MPa | ✅ |
| p_cav | 0 | 0 | ✅ |
| p_ref | 1.0 MPa | Table 1: 1.0 MPa；理论文档 Δp_ref=p_sc,max | ⚠️ 归一化冲突 |
| speed | 3.0 m/s | 3 m/s | ✅（方向未定义） |
| friction | 0.2 | 0.2 | ✅ |
| E1/E2, ν1/ν2 | 轴 210 GPa/0.29；唇 6.93 MPa/0.499 | 同 | ✅ |
| R（轴半径） | 6.0 m | 6 m | ⚠️ 物理上疑似 6 mm；按原文照录 |
| μ | 0.08 Pa·s | 0.08 | ✅ |
| ρ | 890 kg/m³ | 0.89 g/cm³ | ✅ |
| γ | 1/3 | 1/3 | ✅ |
| λx, λy | 1.667, 5.0 μm | 同 | ✅ |
| σ1, σ2 | 0, 1 μm | 同 | ✅ |
| T_ref | 25 ℃ | 25 | ✅ |
| h_c | 200 W/(m²·K) | Table 1: 200；S10 文字称“转轴导热系数” | ⚠️ 单位/含义冲突 |
| C_oil | 2000 J/(kg·K) | 2000 | ✅ |
| α | 0.024 K⁻¹ | 0.024 | ✅ |
| η（微凸体密度） | **1e12 m⁻²** | 原文档/用户核对 **1e12**；旧摘录 1e11 为转录差异；He Table 1 未列 | ✅ 采用 1e12；1e11 会使 137/240 节点 H0<0 |
| R_a（微凸体半径） | 4 μm | 理论文档 4 μm | ✅ |
| L_h（换热长度） | 0.230 m | He S10 只说 L；理论文档“原文未给出取值” | ⚠️ 无出处 |
| Lx=Ly | 1.68 mm | 理论文档 1.68 mm；He Table 未列 | ✅/待核 |

---

## 3. 方程逐条对照

| He | 代码 | 状态 |
|---|---|---|
| S1 平均雷诺 | `pinn.residual`：div = kxx ψxx + kyy K²ψyy + 2kxy Kψxy + 变系数项；RHS = 6ξ∂(ρH_T)/∂X + 6ξF[∂φ_scx/∂X + K∂φ_scy/∂Y] | ✅ 形式、符号一致（φ_cc=0） |
| S2 q_Y | `−H³[φ_yx ψx + φ_yy Kψy] + 6ξφ_scy` | ✅ 公式一致；Q 的符号/取线见 §1.2 |
| S3 τ_f | `μU/(Hσ)(φ_f−φ_fss) + φ_fpp(Hσ/2)(Δp/Lx)∂(FΦ)/∂X` | ✅ 代码与 S3 均为 +；理论文档 §7.21 原印 −，已更正 |
| S4 GW | `(4/3)E*ησ^1.5√R/√(2π)∫...` | ✅ 形式；η=1e12 已定 |
| S5 τ_c | `fP_c` | ✅（当前 U>0；反转需 sgn(U)） |
| S6 H_def | `−2/(πE*)∫[P_f+P_c−P_sc]ln(y−s)² ds` | ✅ 代码 `normal_scale=2` + `2/(πE*)` 等价 |
| S7 τ_def | `−π/(2E*)∫[τ_f+τ_c]ln(x−s)² ds` | ✅ 代码 `2.47/(πG)` 校准到 `π/E*` |
| S8/S9 影响系数 | 代码 `normal_matrix`/`tangential_matrix` | ✅ |
| S10 热平衡 | `T−T_ref=Q/(R_v ρ C_oil + 2πR L h_c)` | ✅ 形式；h_c 单位 ⚠️；L_h 无出处 ⚠️ |
| S11 总发热 | `∫∫(τ_f+τ_c)U dxdy` | ✅ 代码 `torque*U/R` 与整周积分一致 |
| S12 黏温 | `μ=μ0 exp[−α(T−T_ref)]` | ✅ |

### 其他符号/表格问题

- `_PHI_X_TRANSVERSE[1.0] = (0.90, 0.56)`，理论文档 Table 1 的 γ=1 行是 `(1.18, 0.42)`；当前 γ=1/3 行 `(1.18,0.42)` 正确，γ=1 行是休眠项，但仍是表值不一致。
- `_PHI_FP`、`_PHI_FS` 表值在 He 补充材料 S1 中没有给出（只引 Rocke/Salant），无法从现有 PDF 溯源；需要原文才能确认。
- `phi_f` 的 Patir–Cheng 多项式与文献形式一致，但未在补充材料中逐字给出。
- `eta=1e12` 与原文档一致；旧摘录 `1e11` 会让 `initial_gap` 出现 137/240 个负 H0，`1e12` 为 0 个。η 只改变同一 p_asp 对应的 H，不改变 τ_a=f p_asp 或 κ_eq；因此采用 1e12。

---

## 4. 对“没有动压 / Q 为负”的判定

1. **根因是单表面 φ_sc 被误乘了两面合成的 `sign=vr1−vr2=−1`**，不是空化、不是 Q 积分、也不是旋转公式。
2. 移除 `sign`（直接用 φ_sc(lip)）后，文档/Lo 旋转公式给出 φ_scy>0，压力峰 +2.338 MPa，Q=+602.5 mm³/s（一维 ODE）；符号与 He 一致。
3. **Q 定义已确认**：He 的 Q 是 S2 reverse pumping；代码 Q 公式不需要加负号。
4. **压力归一化、R、L_h、h_c** 会改变幅值（Q 仍约 10× 偏高），但不会把负压变正压。

## 5. 已做的修正与剩余验证

1. **已修正单表面符号**（2026-12-02）：删除 `physics.rotate_flow` 里的 `sign=vr1−vr2`，直接使用 `scx=φ_sc(lip,γ)`、`scy=φ_sc(lip,1/γ)`；`phi_scy=sc*(scy−scx)` 保持文档/Lo 旋转公式。he_iso 一维 ODE：峰值 +2.338 MPa @ Y=0.8625，Q_ring=+602.5 mm³/s；PINN 300 步倾角冒烟 Q=+1265.1 mm³/s。
2. **Q 定义已确认**：He 的 Q 是 S2 reverse pumping；代码 Q 公式不加负号。
3. 剩余幅值问题需复核（Q 仍约 10× 偏高）：
   - η：已定为 1e12（旧摘录 1e11 会造成负 H0）；
   - R：6 m vs 6 mm/6 cm（Q 随 periods∝R 线性变化；Lx 不能简单放大：Lx=16.8 mm 会让 K=10、峰值 13.8 MPa，Q 仍约 617 mm³/s，不是简单修正项）；
   - L_h=0.230 m 无出处；
   - h_c 单位/含义（W/m²K vs He S10 的“导热系数”）；
   - Q 取油侧/泥侧/Y 平均；
   - φ_x γ=1 行、φ_fp/φ_fs 表值出处。
4. 这些幅值项确认后，再跑 3-outer 冒烟/全流程；符号链已不再是阻塞项。