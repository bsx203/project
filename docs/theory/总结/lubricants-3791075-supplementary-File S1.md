# The mechanism of high fluid pressure differential on the sealing performance of rotary lip seals — 补充材料（File S1）

- 原始文件：`原始PDF/lubricants-3791075-supplementary-File S1.pdf`
- 原文页数：7 页（公式集中在第 1–5 页，第 5 页起为参考文献）
- 页码约定：本文所标页码均为 **PDF 物理页**（第 1 页即封面首页）
- 公式编号：沿用原文编号（S1–S12），未重新编号

---

## 1. 平均雷诺方程（average Reynolds equation）

**公式（S1）**

$$
\frac{\partial}{\partial X}\left[\varphi_{xx}H^{3}\frac{\partial(F\Phi)}{\partial X}
+\varphi_{xy}H^{3}\left(\frac{L_x}{L_y}\right)\frac{\partial(F\Phi)}{\partial Y}\right]
+\frac{\partial}{\partial \hat{Y}}\left[\varphi_{yy}H^{3}\left(\frac{L_x}{L_y}\right)^{2}\frac{\partial(F\Phi)}{\partial Y}
+\varphi_{yx}H^{3}\left(\frac{L_x}{L_y}\right)\frac{\partial(F\Phi)}{\partial X}\right]
= 6\xi\frac{\partial}{\partial X}\left[1+(1-F)\Phi\right](\bar{H}_T-F\varphi_{cc})
+6\xi F\left[\frac{\partial\varphi_{scx}}{\partial X}+\left(\frac{L_x}{L_y}\right)\frac{\partial\varphi_{scy}}{\partial Y}\right]
\tag{S1}
$$

【来源：第 1 页，式 (S1)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $X$ | $X=\dfrac{x}{L_x}$ | 第 1 页，式 (S1) 下方 "where" |
| $Y$ | $Y=\dfrac{y}{L_y}$ | 同上 |
| $H$ | $H=\dfrac{h}{\sigma}$ | 同上 |
| $\bar{H}_T$ | $\bar{H}_T=\dfrac{\bar{h}_T}{\sigma}=\dfrac{H}{2}+\dfrac{H}{2}\operatorname{erf}\left(\dfrac{H}{\sqrt{2}}\right)+\dfrac{1}{\sqrt{2\pi}}e^{-\frac{H^{2}}{2}}$ | 同上 |
| $\xi$ | $\xi=\dfrac{\mu U L_x}{(P_{ref}-P_{cav})\sigma^{2}}$ | 同上 |
| $\varphi_{xx},\varphi_{xy},\varphi_{yy},\varphi_{yx},\varphi_{scx},\varphi_{scy},\varphi_{cc}$ | 任意角度的流量因子（flow factors），由 Lo [2] 在 Patir [3,4] 等工作基础上导出 | 同上 |

**未在原文中找到定义的符号**（原文未给出，本文不补充）：$x,\ y,\ L_x,\ L_y,\ h,\ \sigma,\ \mu,\ U,\ P_{ref},\ P_{cav},\ F,\ \Phi$。

**适用条件／前提（原文陈述）**

- 基于统计力学的平均雷诺方程，使用流量因子描述粗糙表面润滑膜动压。【第 1 页】
- 流量因子取任意角度形式，来自 Lo [2]／Patir [3,4]。【第 1 页】

---

## 2. 空化模型（cavitation model）

**公式（未编号，第 1 页）**

泥沙区（mud sand region）：

$$
\Phi \ge 0,\quad F=1,\quad \hat{p}_f=\frac{P_f-P_{cav}}{P_{ref}-P_{cav}}=F\Phi,\quad \hat{\rho}=\frac{\rho}{\rho_f}=1
$$

润滑油区（lubricant oil region）：

$$
\Phi < 0,\quad F=0,\quad \hat{p}_f=\frac{P_f-P_{cav}}{P_{ref}-P_{cav}}=0,\quad \hat{\rho}=\frac{\rho}{\rho_f}=1+(1-F)\Phi
$$

【来源：第 1 页，式 (S1) 下方、边界条件之前；原文未编号】

**符号定义**

- $\Phi$：原文未单独给出文字定义（仅以分段条件出现）。
- $F$：原文未单独给出文字定义（仅以分段条件出现）。
- $P_f$：原文未给出文字定义。
- $P_{cav},\ P_{ref},\ \rho,\ \rho_f$：原文未给出文字定义。

**适用条件（原文陈述）**

- 采用 Payvar 与 Salant [5] 提出的空化理论模型。【第 1 页】

---

## 3. 边界条件（boundary conditions）

**公式（未编号，第 1 页）**

$$
\hat{y}=0:\ \Phi=0;\qquad \hat{y}=1:\ \Phi=1;\qquad \Phi(\hat{x}=0)=\Phi(\hat{x}=1)
$$

【来源：第 1 页，空化模型之后；原文未编号】

**符号定义**

- $\hat{y}=0$：油侧（oil side）。【第 1 页】
- $\hat{y}=1$：泥沙侧（mud sand side）。【第 1 页】
- 周向（circumferential）采用周期边界条件。【第 1 页】
- $\hat{x}$：原文未给出文字定义。

**适用条件**

- 原文未给出该边界条件的适用条件说明。

---

## 4. 反向泵送率（reverse pumping rate）

**公式（S2）**

$$
Q_y=\frac{1}{12\mu}\sigma^{3}\left(P_{ref}-P_{cav}\right)\int_{0}^{1}q_Y\,dX
\tag{S2}
$$

其中

$$
q_Y=-H^{3}\left[\varphi_{yx}\frac{\partial(F\Phi)}{\partial X}+\varphi_{yy}\left(\frac{L_x}{L_y}\right)\frac{\partial(F\Phi)}{\partial Y}\right]+6\xi\varphi_{scy}
$$

【来源：第 2 页，式 (S2) 及其下方 "With" 式】

**符号定义（原文给出的部分）**

- $q_Y$：由上式定义。【第 2 页】
- $-H^{3}\left[\varphi_{yx}\dfrac{\partial(F\Phi)}{\partial X}+\varphi_{yy}\left(\dfrac{L_x}{L_y}\right)\dfrac{\partial(F\Phi)}{\partial Y}\right]$：压力驱动流（pressure-driven flow）。【第 2 页】
- $6\xi\varphi_{scy}$：剪切驱动流（shear-driven flow）。【第 2 页】
- 其余符号（$Q_y$ 的名称除外）原文未再给出文字定义。

**未在原文中找到定义的符号**：$Q_y$（原文仅称 "reverse pumping rate"）。

**适用条件**：原文未给出。

---

## 5. 黏性剪切应力（viscous shear stress）

**公式（S3）**

$$
\tau_f=\frac{\mu U}{H\sigma}\left(\varphi_f-\varphi_{fss}\right)
+\varphi_{fpp}*\frac{H\sigma}{2}*\frac{(P_{ref}-P_{cav})}{L_x}\frac{\partial(F\Phi)}{\partial X}
\tag{S3}
$$

【来源：第 2 页，式 (S3)】

**符号定义（原文给出的部分）**

- $\varphi_f$：取自文献 [4]。【第 2 页】
- $\varphi_{fss},\ \varphi_{fpp}$：剪切应力因子（shear stress factors），由 Rocke 与 Salant [6] 进一步定义。【第 2 页】

**未在原文中找到定义的符号**：$\tau_f,\ \mu,\ U,\ H,\ \sigma,\ P_{ref},\ P_{cav},\ L_x,\ F,\ \Phi$。

**适用条件**：原文未给出。

---

## 6. 粗糙峰接触力（Greenwood–Williamson 模型）

**公式（S4）**

$$
P_c=\frac{4}{3}E^{*}\eta\sigma^{\frac{3}{2}}R^{\frac{1}{2}}\frac{1}{\sqrt{2\pi}}\int_{H}^{\infty}(z-H)^{\frac{3}{2}}e^{-\frac{1}{2}z^{2}}\,dz
\tag{S4}
$$

【来源：第 2 页，式 (S4)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\eta$ | 粗糙峰密度（asperity density） | 第 2 页，式 (S4) 下方 "where" |
| $E^{*}$ | 等效弹性模量（equivalent elastic modulus） | 同上 |
| $R$ | 粗糙峰半径（asperity radius） | 同上 |
| $z$ | 粗糙峰高度（asperity height） | 同上 |

**未在原文中找到定义的符号**：$P_c,\ H,\ \sigma$。

**适用条件（原文陈述）**

- 按混合润滑理论，当润滑膜厚度与唇封表面粗糙度之比低于 3 时出现粗糙峰接触。【第 2 页】
- 采用 Greenwood–Williamson 统计接触模型确定粗糙峰接触力 $P_c$ [7]。【第 2 页】

---

## 7. 粗糙峰接触摩擦剪切应力

**公式（S5）**

$$
\tau_c=fP_c
\tag{S5}
$$

【来源：第 2 页，式 (S5)】

**符号定义**

- $f$：原文未给出文字定义。
- $P_c$：粗糙峰接触力，见式 (S4)。【第 2 页】

**适用条件（原文陈述）**

- 对象为单唇密封（single-lip seal）表面的粗糙峰接触摩擦剪切应力。【第 2 页】

---

## 8. 法向与切向变形（弹性半无限体、接触理论）

**公式（S6）**

$$
H_{def}=-\frac{2}{\pi E^{*}}\int_{0}^{L_y}\left[P_f(s)+P_c(s)-P_{sc}(s)\right]\ln(y-s)^{2}\,ds
\tag{S6}
$$

**公式（S7）**

$$
\tau_{def}=-\frac{\pi}{2E^{*}}\int_{0}^{L_x}\left[\tau_f(s)+\tau_c(s)\right]\ln(x-s)^{2}\,ds
\tag{S7}
$$

【来源：第 3 页，式 (S6)、(S7)】

**符号定义**

- $P_f$：流体压力（fluid pressure）。【第 3 页】
- $P_c$：粗糙峰接触压力（asperity contact pressure）。【第 3 页】
- $P_{sc}$：静态接触压力（static contact pressure）。【第 3 页】
- $\tau_f$：流体黏性剪切应力，见式 (S3)。【第 2–3 页】
- $\tau_c$：粗糙峰接触摩擦剪切应力，见式 (S5)。【第 2–3 页】
- $H_{def},\ \tau_{def},\ L_x,\ L_y,\ x,\ y,\ s,\ E^{*}$：原文未给出文字定义。

**适用条件（原文陈述）**

- 因唇封尺寸远大于润滑油膜厚度，可建模为弹性半无限体（elastic semi-infinite body）。【第 3 页】
- 基于接触理论 [8]。【第 3 页】
- 稳态服役条件下，主驱动密封的变形主要来自静态接触压力 $P_{sc}$、流体压力 $P_f$ 与粗糙峰接触压力 $P_c$ 的共同作用；该变形远小于唇封与转轴过盈配合产生的宏观接触变形，遵循小变形理论。【第 3 页】

---

## 9. 影响系数法（influence coefficient method）

**公式（S8）**

$$
\left(H_{def}\right)_i=\sum_{k=1}^{m}\left(I_n\right)_{ij}\left(P_f+P_c-P_{sc}\right)_j
\tag{S8}
$$

**公式（S9）**

$$
\left(\tau_{def}\right)_i=\sum_{k=1}^{m}\left(I_s\right)_{ij}\left(\tau_f+\tau_c\right)_j
\tag{S9}
$$

【来源：第 3 页，式 (S8)、(S9)】

> 原文中求和指标写作 $k=1\ldots m$，而项内下标为 $ij$；此处按原文逐字转录，未作改写。

**符号定义（原文给出的部分）**

- $I_n$：法向单位刚度矩阵（normal unit stiffness matrix）。【第 3 页】
- $I_s$：切向单位刚度矩阵（tangential unit stiffness matrix）。【第 3 页】
- 其余符号原文未给出文字定义。

**适用条件（原文陈述）**

- 计算过程中假设密封唇刚度保持不变，采用影响系数法 [9] 确定密封接触区内任意点的法向与切向变形。【第 3 页】

---

## 10. 全局热平衡（global thermal equilibrium）

**公式（S10）**

$$
T-T_{ref}=\frac{Q}{R_v*\rho*C_{oil}+2\pi R L h_c}
\tag{S10}
$$

【来源：第 4 页，式 (S10)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $T$ | 密封区温度 | 第 4–5 页，式 (S10) 下方 "where" |
| $T_{ref}$ | 环境温度 | 同上 |
| $Q$ | 密封区总发热量 | 同上 |
| $R_v$ | 反向泵送率 | 同上 |
| $C_{oil}$ | 润滑油比热容 | 同上 |
| $R$ | 转轴半径 | 第 5 页（承接上页 "where"） |
| $h_c$ | 转轴导热系数（thermal conductivity of the rotary shaft） | 第 5 页 |
| $L$ | 转轴长度 | 第 5 页 |

**未在原文中找到定义的符号**：$\rho$（式中出现但 "where" 未单独解释）。

**适用条件（原文陈述）**

- 轴旋转时，密封接触区因流体黏性剪切应力与粗糙峰接触应力共同作用产生热量，温度升高；系统达到稳态时趋于热平衡。【第 4 页】
- 热量主要通过两条途径向环境耗散：对流将部分热量经轴与油的相互作用传向润滑油侧和泥沙侧；另一部分经泄漏或润滑油反向泵送带走。【第 4 页】
- 采用全局热平衡法 [10] 确定密封区温度。【第 4 页】

---

## 11. 密封区总发热量

**公式（S11）**

$$
Q=\iint_{A}\left(\tau_f+\tau_c\right)U\,dx\,dy
\tag{S11}
$$

【来源：第 5 页，式 (S11)】

**符号定义（原文给出的部分）**

- $A$：计算域（computational domain）。【第 5 页】
- $U$：转轴与单唇密封之间的相对滑动速度（relative sliding velocity）。【第 5 页】
- $\tau_f,\ \tau_c$：见式 (S3)、(S5)。【第 2、5 页】

**未在原文中找到定义的符号**：$Q$（式 (S10) 已定义为密封区总发热量，此处未重复说明）。

**适用条件**：原文未单独给出。

---

## 12. 黏温关系（viscosity–temperature relation）

**公式（S12）**

$$
\mu(T)=\mu_0\exp\left[-\alpha\left(T-T_{ref}\right)\right]
\tag{S12}
$$

【来源：第 5 页，式 (S12)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\mu(T)$ | 温度 $T$ 下的润滑油黏度 | 第 5 页，式 (S12) 下方 "where" |
| $\mu_0$ | 温度 $T_0$ 下的润滑油黏度 | 同上 |
| $T_{ref}$ | 参考温度 | 同上 |
| $\alpha$ | 黏温系数（viscosity–temperature coefficient） | 同上 |

**未在原文中找到定义的符号**：$T_0$（文中出现但未单独解释；原文使用 $T_{ref}$ 作为参考温度，二者关系原文未说明）。

**适用条件（原文陈述）**

- 温度变化主要影响润滑油黏度，进而影响流体压力与油膜厚度；该过程需迭代计算直至温度收敛。【第 5 页】
- 原文称 "Reynolds equation is employed to delineate the relationship between temperature and lubricant viscosity [11]"，并给出式 (S12)。【第 5 页】

---

## 附：原文明确指向但未展开定义的量

以下量在原文中以文献引用形式给出，原文未列出具体表达式：

- 流量因子 $\varphi_{xx},\varphi_{xy},\varphi_{yy},\varphi_{yx},\varphi_{scx},\varphi_{scy},\varphi_{cc}$：由 Lo [2] 基于 Patir [3,4] 导出。【第 1 页】
- $\varphi_f$：取自 [4]。【第 2 页】
- $\varphi_{fss},\varphi_{fpp}$：由 Rocke 与 Salant [6] 定义。【第 2 页】
