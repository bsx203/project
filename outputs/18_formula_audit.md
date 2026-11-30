# He S1 ↔ 代码公式对账表

对比对象：`lubricants-3791075-supplementary-File S1.pdf` Eq. (S1)–(S2)，与 `pinn.residual` / `ref2d.py` / `physics.pumping_rate`。

| # | He S1 项 | He 公式 | 代码 | 结论 |
|---|---|---|---|---|
| 1 | 压力项 X | ∂/∂X[φ_xx H³ ∂(FΦ)/∂X + φ_xy H³ K ∂(FΦ)/∂Y] | `Kxx·ψ_xx + Kxy·K·ψ_xy + (dKxx/dx + K·dKxy/dy)·ψ_x` | ✅ 一致（Kxx=φ_xx H³） |
| 2 | 压力项 Y | ∂/∂Y[φ_yy H³ K² ∂(FΦ)/∂Y + φ_yx H³ K ∂(FΦ)/∂X] | `Kyy·K²·ψ_yy + dKyy·K²·ψ_y + Kyx·K·ψ_xy + dKyx·K·ψ_x` | ✅ 一致（φ_yx=φ_xy） |
| 3 | Couette | 6ξ ∂/∂X[(1+(1−F)Φ)(H_T − F·φ_cc)] | `6ξ ∂/∂X[(1+(1−F)Φ)·H_T]`，φ_cc=0 | ✅ He 的 φ_cc 取 0，代码一致 |
| 4 | 剪切源 | 6ξ F [∂φ_scx/∂X + K ∂φ_scy/∂Y] | `6ξ F [dφ_scx/dx + K·dφ_scy/dy]` | ✅ 一致（X 均匀：dφ_scx/dx=0） |
| 5 | F / Φ | 硬开关 F=1/0，p=FΦ | `F=sigmoid(Φ/ε)`，`p=ε softplus(Φ/ε)`，ε=0.05 | ⚠️ 正则化；全膜 F≈1，空化前沿不同 |
| 6 | 流量因子 | φ_xx…φ_scy，Lo 任意角 | `rotate_flow`（PC/Lo） | ✅ 数值一致（H=1/2/3，γ=1/3） |
| 7 | 边界条件 | S1：油侧 Φ=0，泥侧 Φ=1 | 油侧 1.0 MPa，泥侧 1.1 MPa（Table 1 物理值） | ⚠️ 基准平移；全膜梯度/流量不变，空化阈值不同 |
| 8 | q_Y | −H³[φ_yx ∂(FΦ)/∂X + φ_yy K ∂(FΦ)/∂Y] + 6ξφ_scy | `−H³[φ_yx ψ_x + φ_yy K ψ_y] + 6ξφ_scy` | ✅ 已对齐 He S2 |
| 9 | Q | (1/(12μ))σ³(P_ref−P_cav)∫q_Y dX | `σ³Δp/(12μ)·q_bar`，×2πR/Lx | ✅ 归一化与符号均一致 |
| 10 | H_T | H + H·erf(H/√2)/2 + exp(−H²/2)/√(2π) | `average_gap` 同式 | ✅ 一致 |

## 关键结论

1. **方程主体、流量因子、Q 归一化、q_Y 符号都已对齐**；flow factor 数值与 PC/Lo 一致。
2. **φ_cc = 0 与 He 一致**（He 的 φ_cc 取 0），代码无需补。
3. **#7 BC 基准**只改变绝对压力和空化阈值，不改变全膜压力梯度/流量；不是 p_f 幅值差的主因。
4. 剩余幅值差（p_f 2.1×、Q 3.5×）只能在 **κ(y) 梯度/源强** 或 **真正的 2-D Couette** 里找，二者都是结构性的，不是再调 sign/κ/μ。
