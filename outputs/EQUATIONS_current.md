# 当前代码里的方程（2026-11-26）

变量：`X=x/Lx`，`Y=y/Ly`，`H=h/σ`，`K=Lx/Ly`，
`Ψ=(p_f−p_cav)/(p_ref−p_cav)`，`ξ=μULx/[(p_ref−p_cav)σ²]`。
`φ_oil=1.0`，`φ_mud=1.1`（Table 1 物理值）。

## 1. 平均雷诺方程（`pinn.residual`，生产用 X 均匀分支）

```
∂/∂X [ kxx ∂Ψ/∂X + kxy K ∂Ψ/∂Y ]
+ ∂/∂Y [ kyy K² ∂Ψ/∂Y + kyx K ∂Ψ/∂X ]
= 6ξ ∂/∂X [ ρ H_T ] + 6ξ F [ ∂φ_scx/∂X + K ∂φ_scy/∂Y ]
```

其中：

```
kxx = φ_xx H³,  kyy = φ_yy H³,  kxy = kyx = φ_xy H³
ρ   = 1 + (1−F) Φ
H_T = 0.5 H (1+erf(H/√2)) + exp(−H²/2)/√(2π)     # average_gap，用 nominal H
φ_cc = 0                                          # 与 He S1 一致
```

代码里展开为：

```
div  = kxx Ψ_XX + kyy K² Ψ_YY + 2 kxy K Ψ_XY
     + (dkxx/dX + K dkxy/dY) Ψ_X
     + (K² dkyy/dY + K dkyx/dX) Ψ_Y
rhs  = 6ξ ∂(ρ H_T)/∂X + 6ξ F (∂φ_scx/∂X + K ∂φ_scy/∂Y)
R    = div − rhs
```

`textured=True`（2-D 局部纹理）时用完整乘积法则；生产 `run_step1.py` 传的是 1-D
`h(Y)`，所以 `∂/∂X=0`、`∂φ_scx/∂X=0`，退化为 1-D。

边界：`Ψ(X,0)=1.0`，`Ψ(X,1)=1.1`，X 方向周期。

## 2. F–Φ 空化闭合

### 2.1 F-Φ 模式（`--fluid-mode pinn`）

```
Φ = (1−Y)φ_oil + Y φ_mud + Y(1−Y)·raw
F = sigmoid(Φ/ε)
Ψ = ε·softplus(Φ/ε)      (Φ⁺)
θ = 1 − ε·softplus(−Φ/ε) (1+Φ⁻)
ρ = 1 + (1−F)Φ
```

### 2.2 前跟踪模式（`--fluid-mode pinn-front`，生产/组会用）

```
P_lift = (1−Y)φ_oil + Y φ_mud
P      = P_lift + Y(1−Y)·softplus(P_raw)

y1 = σ(a1),   y2 = y1 + (1−y1)σ(a2)
w1 = w_min + softplus(lw1),  w2 = w_min + softplus(lw2)
S1 = ½[1+tanh((Y−y1)/w1)]
S2 = ½[1+tanh((Y−y2)/w2)]
mask = (1−e^{−Y/δ})(1−e^{−(1−Y)/δ}),  δ=0.01
C    = S1 (1−S2) mask
θ    = 1−C
Ψ    = (1−C) P
Φ    = Ψ + θ − 1
F    = 1−C
```

`--front-flooded` 把 `y1=0.999, y2=0.9995`（C≈0）；`--freeze-angle` 把
`κ=0, a=90°` 并跳过 `traction→u_t→κ`。

## 3. 流量因子（`physics.rotate_flow`，γ=1/3）

```
φ_x = 1 − 1.18 exp(−0.42 H)                 # γ≤1, transverse
φ_y = φ_x(H, 1/γ) = 1 + 0.225 H^(−1.5)      # γ=1/3
φ_sc = 1.858 H^1.01 exp(−0.76H + 0.03H²)    # single-surface, H≤5
Δa   = a − π/2,  sc = sinΔa cosΔa
φ_xx = cos²Δa φ_x + sin²Δa φ_y
φ_yy = sin²Δa φ_x + cos²Δa φ_y
φ_xy = φ_yx = sc (φ_x − φ_y)
φ_scx = cos²Δa scx + sin²Δa scy
φ_scy = sc (scy − scx)
a = θ0 − arctan κ,  θ0=π/2
```

这些系数与 Patir–Cheng 1978/79、Lo 1992 的标准表**逐值一致**（γ=1/3）。

## 4. 弹性变形 / 膜厚 / 纹理角

```
δH     = C_n (p_f + p_asp − p_sc)
C_n    = normal_scale · log_influence(Y, 2/(πE*))     # δh = C_n Δp
H_new  = H + β δH/σ,   β∈[β_min, β_max]
film_inc = max|δH|/σ
applied  = max|β δH|/σ
```

切向（未冻结时）：

```
u_t = C_t (τ_f + τ_a)
C_t = tangential_scale · log_influence(Y, 1/(πG))
κ   = du_t/dY
a   = θ0 − arctan κ
```

默认 `normal_scale = tangential_scale = 1`；He 对账的标定值是 2.0 / 2.4723，
但平衡态 `p_f+p_asp=p_sc` 与 `C_n` 无关，标定不改变 H_min。

## 5. 接触 / 摩擦 / 力矩 / 热

```
p_asp(H) = (4/3) E* η √R σ^{3/2} / √(2π) · ∫_H^∞ (z−H)^{3/2} e^{−z²/2} dz
τ_a      = f p_asp
τ_f      = (μU/(Hσ)) (φ_f − φ_fs) + φ_fp (Hσ/2) (dp/dx)
M        = 2πR² ∫ τ dY,    power = M U/R
ΔT       = power / (2πR L_h h_eff + ρ |Q_ring| c_p)
T        = T_ref + ΔT
μ(T)     = μ_ref exp(−α ΔT),   α=0.024 K⁻¹
```

## 6. 泵送率（现已对齐 He S2）

```
q_Y     = −H³ [ φ_yx ∂Ψ/∂X + φ_yy K ∂Ψ/∂Y ] + 6ξ φ_scy
Q_period = σ³ Δp/(12μ) · ∫₀¹ q_Y dX
Q_ring   = Q_period · 2πR/Lx
```

注意：当前代码的 `q_ring` 是 **He S2 符号**。旧运行（`he_base2` 等）保存的是
对齐前的相反数；例如 `he_base2` 的 +245.8 → He S2 的 −245.8。

## 7. 收敛判据

He 判据（当前代码）：

```
h_def = film_inc · σ ≤ 0.01 mm        (He 步骤 3)
ΔT_eq = |μ_target − μ|/(α μ) ≤ 1 °C  (He 步骤 4)
load ≤ 1e-2
```

另外保留的数值判据：`applied ≤ 2e-4`、`dh(5) ≤ 5e-3`、`press_inc ≤ 1e-3`、
`|Δμ| ≤ 2e-4`、`κ_err ≤ 2e-3`；`film_inc_mm ≤ 0.01 mm` 也作为 film 门。
