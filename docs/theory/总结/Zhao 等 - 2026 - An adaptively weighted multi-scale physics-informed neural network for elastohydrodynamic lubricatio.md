# An adaptively weighted multi-scale physics-informed neural network for elastohydrodynamic lubrication in rough-surface point contacts

- 原始文件：`原始PDF/Zhao 等 - 2026 - An adaptively weighted multi-scale physics-informed neural network for elastohydrodynamic lubricatio.pdf`
- 期刊信息：Tribology International 224 (2026) 112270
- 原文页数：22 页
- 页码约定：本文所标页码均为 **PDF 物理页**（第 1 页即文章首页）
- 公式编号：沿用原文编号 (1)–(55)，未重新编号
- 转录说明：公式以 PDF 页面图像为准逐字转录；符号定义按原文英文表述翻译，原文未给出的写"原文未找到"。

---

## 1. 问题描述与 EHL 控制方程（第 3–4 页）

### 1.1 二维点接触 Reynolds 方程

$$
\frac{\partial}{\partial x}\left(\frac{\rho h^{3}}{\mu}\frac{\partial p}{\partial x}\right)
+\frac{\partial}{\partial y}\left(\frac{\rho h^{3}}{\mu}\frac{\partial p}{\partial y}\right)
=12U\frac{\partial(\rho h)}{\partial x}
\tag{1}
$$

【来源：第 3 页，式 (1)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $p(x,y)$ | 润滑油膜压力（lubricant film pressure） | 第 3 页 |
| $\rho(p)$ | 润滑油密度，随压力变化 | 第 3 页 |
| $\mu(p)$ | 动力黏度，随压力变化 | 第 3 页 |
| $h(x,y)$ | 油膜厚度 | 第 3 页 |
| $U$ | 两接触表面的平均卷吸速度，$U=(U_1+U_2)/2$ | 第 3 页 |
| $U_1,\ U_2$ | 两接触表面的速度 | 第 3 页 |

**适用条件（原文陈述）**

- 二维点接触 EHL；等温、稳态；采用薄膜近似；忽略体积力；考虑润滑油可压缩性（压力相关密度）与压力–黏度效应。【第 3 页】
- 压力场满足非负约束 $p(x,y)\ge0$。【第 3 页】

### 1.2 膜厚方程

$$
h(x,y)=h_0+\frac{x^{2}}{2R_x}+\frac{y^{2}}{2R_y}+u(x,y)+h_r(x,y)
\tag{2}
$$

【来源：第 3 页，式 (2)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $h_0$ | 刚体中心间隙（rigid-body central gap），膜厚参考项 | 第 3 页 |
| $R_x,\ R_y$ | $x$、$y$ 方向的等效曲率半径；圆形点接触时 $R_x=R_y=R$ | 第 3 页 |
| $u(x,y)$ | 接触表面的法向弹性变形 | 第 3 页 |
| $h_r(x,y)$ | 微观表面粗糙度轮廓 | 第 3 页 |

**适用条件（原文陈述）**：膜厚由几何间隙、弹性变形与表面粗糙度三部分组成。【第 3 页】

### 1.3 Boussinesq 弹性变形积分

$$
u(x,y)=\frac{2}{\pi E'}\iint_{\Omega}\frac{p(\xi,\eta)}{\sqrt{(x-\xi)^{2}+(y-\eta)^{2}}}\,d\xi\,d\eta
\tag{3}
$$

【来源：第 3 页，式 (3)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\Omega$ | 计算域 | 第 3 页 |
| $E'$ | 等效弹性模量，由式 (4) 给出 | 第 3 页 |

**适用条件（原文陈述）**：弹性半空间假设；该积分体现 EHL 的全局耦合性质——任意点的膜厚受整个计算域压力分布影响。【第 3 页】

### 1.4 等效弹性模量

$$
\frac{1}{E'}=\frac{1}{2}\left(\frac{1-\nu_1^{2}}{E_1}+\frac{1-\nu_2^{2}}{E_2}\right)
\tag{4}
$$

【来源：第 3 页，式 (4)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $E_1,\ E_2$ | 两接触体的弹性模量 | 第 3 页 |
| $\nu_1,\ \nu_2$ | 两接触体的泊松比 | 第 3 页 |

### 1.5 Roelands 压力–黏度关系

$$
\mu(p)=\mu_0\exp\left\{\left(\ln\mu_0+9.67\right)\left[\left(1+\frac{p}{p_0}\right)^{z}-1\right]\right\}
\tag{5}
$$

【来源：第 3 页，式 (5)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\mu_0$ | 环境压力下的动力黏度 | 第 3 页 |
| $p_0$ | 参考压力，原文取 $1.96\times10^{8}\ \mathrm{Pa}$ | 第 3 页 |
| $z$ | 与润滑油性质有关的经验参数 | 第 3 页 |

**适用条件（原文陈述）**：高压 EHL 条件下润滑油黏度随压力显著变化，采用 Roelands 压力–黏度模型。【第 3 页】

### 1.6 Dowson–Higginson 压力–密度关系

$$
\rho(p)=\rho_0\frac{C_1+C_2p}{C_1+p}
\tag{6}
$$

【来源：第 3 页，式 (6)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\rho_0$ | 环境压力下的参考密度 | 第 3 页 |
| $C_1$ | 经验常数，原文取 $0.59\times10^{9}$ | 第 3 页 |
| $C_2$ | 经验常数，原文取 $1.34$ | 第 3 页 |

**适用条件（原文陈述）**：描述润滑油可压缩性，并增强控制方程组的非线性耦合。【第 3 页】

### 1.7 外加载荷平衡

$$
W-\iint_{\Omega}p(x,y)\,dxdy=0
\tag{7}
$$

【来源：第 3 页，式 (7)】

**符号定义**：$W$ 为施加的外加载荷（applied external load）。【第 3 页】

**适用条件（原文陈述）**：压力场必须满足全局载荷平衡，这是保证问题闭合的关键全局约束；在 PINN 中通常作为全局约束项写入损失函数，权重不当会与 PDE 残差项冲突并导致优化不稳定。【第 3 页】

### 1.8 边界条件

$$
p(x,y)=0,\qquad (x,y)\in\partial\Omega
\tag{8}
$$

【来源：第 3 页，式 (8)】

**符号定义**：$\partial\Omega$ 为计算域边界。【第 3 页】

**适用条件（原文陈述）**：边界压力取环境压力（此处为零表压）。【第 3 页】

### 1.9 空化/压力截断的互补型条件

$$
p(x,y)\ge0,\qquad
p\cdot\left[\nabla\cdot\left(\frac{\rho h^{3}}{\mu}\nabla p\right)-12U\frac{\partial(\rho h)}{\partial x}\right]=0
\tag{9}
$$

【来源：第 3 页，式 (9)】

**适用条件（原文陈述）**

- 用于 EHL 出口区的压力释放过程，属于简化的 Reynolds 型处理：压力约束为非负，并写出互补型条件。【第 3 页】
- 原文明确说明：这不是严格的守恒型空化（JFO）公式；JFO 型空化边界、再形成边界与空穴率演化未显式求解。本文聚焦全膜（fully flooded）点接触 EHL 条件。【第 3 页】
- 常规数值实现中常以压力截断近似（负压置零），在完全浸润条件下简单稳定。【第 3 页】

### 1.10 无量纲化

$$
X=\frac{x}{a},\qquad Y=\frac{y}{a},\qquad P=\frac{p}{p_H},\qquad H=\frac{h}{h_c}
\tag{10}
$$

【来源：第 3 页，式 (10)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $a$ | Hertz 接触半宽（圆形接触时为接触半径） | 第 3 页 |
| $p_H$ | 最大 Hertz 压力 | 第 3 页 |
| $h_c$ | 特征膜厚尺度，例如 $h_c=a^{2}/R_x$ | 第 4 页 |

**适用条件（原文陈述）**：除非另有说明，后文的压力、膜厚、弹性变形、粗糙度幅值与载荷相关量均以无量纲形式表示。【第 3 页】

### 1.11 无量纲载荷平衡

$$
\iint_{\Omega}P(X,Y)\,dXdY=C_W
\tag{11}
$$

【来源：第 4 页，式 (11)】

**符号定义**：$C_W$ 为无量纲载荷常数；圆形 Hertz 接触的经典结果为 $C_W=2\pi/3$。【第 4 页】

### 1.12 初始压力场（Hertz 解）

$$
p^{(0)}=
\begin{cases}
p_H\sqrt{1-\left(\dfrac{x}{a}\right)^{2}-\left(\dfrac{y}{a}\right)^{2}}, & x^{2}+y^{2}\le a^{2}\\[8pt]
0, & \text{elsewhere}
\end{cases}
\tag{12}
$$

【来源：第 4 页，式 (12)】

**符号定义**：$p^{(0)}$ 为初始压力场。【第 4 页】

**适用条件（原文陈述）**：采用 Hertz 接触解作为初始压力场。【第 4 页】

### 1.13 初始中心膜厚（Dowson–Hamrock 经验式）

$$
h_0^{(0)}=3.63\,R\,U^{0.68}G^{0.49}W^{-0.073}
\tag{13}
$$

【来源：第 4 页，式 (13)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $h_0^{(0)}$ | 初始中心膜厚 | 第 4 页 |
| $U,\ G,\ W$ | 无量纲速度、材料与载荷参数 | 第 4 页 |
| $R$ | 等效曲率半径 | 第 4 页 |

**适用条件（原文陈述）**：采用 Dowson–Hamrock 经验公式估算初始中心膜厚。【第 4 页】

---

## 2. PINN 基础（第 4 页）

### 2.1 一般 PDE 与初边值条件

$$
\mathcal{N}[u(x,t)]=f(x,t),\qquad x\in\Omega\subset\mathbb{R}^{d},\ t\in[0,T]
\tag{14}
$$

$$
\mathcal{I}(u(x,0))=g(x),\qquad x\in\Omega
\tag{15}
$$

$$
\mathcal{B}(u(x,t))=b(x,t),\qquad x\in\partial\Omega,\ t\in[0,T]
\tag{16}
$$

【来源：第 4 页，式 (14)–(16)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $u(x,t)$ | 未知状态变量 | 第 4 页 |
| $\mathcal{N}[\cdot]$ | 含微分算子的非线性 PDE 算子 | 第 4 页 |
| $\mathcal{I}(\cdot)$ | 初始条件约束算子 | 第 4 页 |
| $\mathcal{B}(\cdot)$ | 边界条件约束算子 | 第 4 页 |
| $f,g,b$ | 已知函数 | 第 4 页 |

**适用条件（原文陈述）**：稳态问题可省略时间变量，仅在空间域上施加 PDE 与边界条件。【第 4 页】

### 2.2 网络参数化

$$
u_\theta(x,t)=\mathrm{NN}(x,t;\theta)
\tag{17}
$$

【来源：第 4 页，式 (17)】

**符号定义**：$\theta$ 为网络可训练参数，包括权重与偏置。【第 4 页】

### 2.3 MLP 前向传播

$$
z^{(0)}=[x,t]
\tag{18}
$$

$$
z^{(l)}=\sigma\left(W^{(l)}z^{(l-1)}\,\middle|\,b^{(l)}\right),\qquad l=1,\ldots,L
\tag{19}
$$

$$
u_\theta=W^{(L+1)}z^{(L)}+b^{(L+1)}
\tag{20}
$$

【来源：第 4 页，式 (18)–(20)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $z^{(l)}$ | 第 $l$ 层输出 | 第 4 页 |
| $W^{(l)},\ b^{(l)}$ | 第 $l$ 层权重与偏置 | 第 4 页 |
| $\sigma(\cdot)$ | 激活函数（如 Tanh、Sigmoid、Swish） | 第 4 页 |
| $L$ | 隐藏层数 | 第 4 页 |

**适用条件（原文陈述）**：PINN 的关键特征是在反向传播框架内使用自动微分（AD）精确计算 $u_\theta$ 对输入变量的各阶导数，从而消除离散化误差与网格依赖。【第 4 页】

### 2.4 PDE 残差

$$
r_\theta(x,t)=\mathcal{N}(u_\theta(x,t))-f(x,t)
\tag{21}
$$

【来源：第 4 页，式 (21)】

### 2.5 标准 PINN 损失

$$
\mathcal{L}_{res}=\frac{1}{N_r}\sum_{i=1}^{N_r}\left\|r_\theta(x_i,t_i)\right\|_2^{2}
\tag{22}
$$

$$
\mathcal{L}_{bc}=\frac{1}{N_b}\sum_{j=1}^{N_b}\left\|\mathcal{B}\left(u_\theta(x_j,t_j)\right)-b(x_j,t_j)\right\|_2^{2}
\tag{23}
$$

$$
\mathcal{L}_{ic}=\frac{1}{N_0}\sum_{k=1}^{N_0}\left\|\mathcal{I}\left(u_\theta(x_k,0)\right)-g(x_k)\right\|_2^{2}
\tag{24}
$$

$$
\mathcal{L}_{PINN}=\lambda_{res}\mathcal{L}_{res}+\lambda_{bc}\mathcal{L}_{bc}+\lambda_{ic}\mathcal{L}_{ic}
\tag{25}
$$

【来源：第 4 页，式 (22)–(25)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $N_r$ | 内部配点数 | 第 4 页 |
| $N_b$ | 边界采样点数 | 第 4 页 |
| $N_0$ | 初始采样点数 | 第 4 页 |
| $\lambda_{res},\lambda_{bc},\lambda_{ic}$ | 各项损失的权重系数 | 第 4 页 |

**适用条件（原文陈述）**：多项物理约束量级差异会导致严重的梯度病理（gradient pathology），因此权重调节或自适应加权对多物理耦合问题至关重要。【第 4 页】

---

## 3. AWMS-PINN 方法（第 5–7 页）

### 3.1 网络输入/输出

$$
P_\theta(X,Y)=\mathcal{F}_\theta(X,Y)
\tag{26}
$$

【来源：第 5 页，式 (26)】

**符号定义**：$P_\theta$ 为无量纲压力场近似；$\theta$ 为网络参数。【第 5 页】

**适用条件（原文陈述）**：计算域 $\Omega=[X_0,X_E]\times[Y_0,Y_E]$；采用结构化配点以配合 FFT 快速计算弹性变形；虽然使用网格点作为训练支撑，PINN 本质上给出压力场的空间连续表示。【第 5 页】

### 3.2 多尺度表示：稳态椭圆型方程

$$
\nabla\cdot\left(h^{3}(x)\nabla p(x)\right)=s(x)
\tag{27}
$$

【来源：第 5 页，式 (27)】

**符号定义**：$h^3(x)$ 由膜厚决定；$s(x)$ 为源项。【第 5 页】

### 3.3 膜厚的多尺度分解

$$
h(x)=\bar h(x)+\tilde h(x)
\tag{28}
$$

【来源：第 5 页，式 (28)】

**符号定义**：$\bar h(x)$ 为宏观/低频部分；$\tilde h(x)$ 为高频、小尺度振荡部分。【第 5 页】

**适用条件（原文陈述）**：接触区存在强曲率、快速空间过渡、表面粗糙度或微织构时，膜厚可写成上式；$\tilde h$ 导致 $h^3(x)$ 的跨尺度变化。【第 5 页】

### 3.4 多尺度椭圆方程的一般形式

$$
-\nabla\cdot\left(A_\varepsilon(x)\nabla u_\varepsilon(x)\right)=f(x),\qquad x\in\Omega
\tag{29}
$$

【来源：第 5 页，式 (29)】

**符号定义**：$A_\varepsilon$ 含随 $\varepsilon$ 变化的快尺度结构；在 EHL 中可解释为 $h^3(x)$ 引起的等效变系数。【第 5 页】

**适用条件（原文陈述）**：压力场同时具有低频全局压力建立与高频局部波动，标准 MLP 易出现谱偏差，难以分辨高频细节。【第 5 页】

### 3.5 多尺度 Fourier 特征映射

$$
\Phi_{\sigma_k}(x)=\left[\sin\left(2\pi B_kx\right),\ \cos\left(2\pi B_kx\right)\right],\qquad B_k\sim\mathcal{N}\left(0,\sigma_k^{2}\right)
\tag{30}
$$

【来源：第 5 页，式 (30)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\Phi_{\sigma_k}$ | 第 $k$ 个尺度的 Fourier 特征映射 | 第 5 页 |
| $B_k$ | 服从零均值、标准差 $\sigma_k$ 的正态分布 | 第 5 页 |
| $\sigma_k$ | 第 $k$ 个分支的频率带宽控制参数 | 第 5 页 |

**适用条件（原文陈述）**：$\sigma_k$ 越大，特征含越高频分量；本文取 $K=3$，$\sigma=\{1.0,10.0,50.0\}$，Fourier 特征维数 $m$；低频分支捕捉 Hertz 型全局压力包络，中频分支描述中尺度变化，高频分支增强粗糙度引起的微尺度压力振荡。【第 5 页】

### 3.6 并行子网络

$$
z_k(x)=G_{\theta_k}\left(\Phi_{\sigma_k}(x)\right),\qquad k=1,\ldots,K
\tag{31}
$$

【来源：第 5 页，式 (31)】

**符号定义**：$G_{\theta_k}$ 为第 $k$ 个尺度的并行子网络。【第 5 页】

### 3.7 多尺度特征融合与输出

$$
P_\theta(x)=\Psi\left(W\left[z_1(x),\ldots,z_K(x)\right]+b\right)
\tag{32}
$$

【来源：第 5 页，式 (32)】

**符号定义**：$\Psi(\cdot)$ 为输出映射；输出激活采用 Softplus，以平滑地保证 $P_\theta(x)\ge0$。【第 5 页】

**适用条件（原文陈述）**：Softplus 是 Reynolds 型非负压力近似的 PINN 实现，是平滑的非负压力约束，不是严格的 Reynolds 互补条件或守恒型空化公式；其作用是提高全膜 EHL 条件下的优化稳定性并保持压力非负。【第 5 页】

### 3.8 膜厚的物理重构

$$
H(X,Y)=H_0+\frac{1}{2}\left(X^{2}+Y^{2}\right)+V(X,Y)+D_A H_r(X,Y)
\tag{33}
$$

【来源：第 5 页，式 (33)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $H_0$ | 中心膜厚参数，作为可训练标量与网络参数联合优化 | 第 5 页 |
| $V(X,Y)$ | 无量纲弹性变形 | 第 5 页 |
| $H_r(X,Y)$ | 无量纲粗糙度项，由解析函数给定 | 第 5 页 |
| $D_A$ | 原文未在式 (33) 旁单独给出文字定义（仅作为粗糙度项系数出现） | 第 5 页 |

**适用条件（原文陈述）**：不直接输出膜厚场，而是通过物理关系重构膜厚，以显式保留 EHL 的关键耦合路径。【第 5 页】

### 3.9 FFT 弹性变形

$$
\mathcal{F}\left\{V_{pad}\right\}=\mathcal{F}\left\{P_{pad}\right\}\cdot\mathcal{F}\left\{K_{pad}\right\}
\tag{34}
$$

$$
V=\mathcal{F}^{-1}\left\{\mathcal{F}\left\{V_{pad}\right\}\right\}
\tag{35}
$$

【来源：第 6 页，式 (34)–(35)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $V$ | 弹性变形（$V=P*K$，压力场与影响系数核的卷积） | 第 5–6 页 |
| $K$ | 影响系数核（influence coefficient kernel） | 第 5 页 |
| $P_{pad},V_{pad},K_{pad}$ | 零填充后的压力、变形与核 | 第 6 页 |
| $\mathcal{F},\mathcal{F}^{-1}$ | Fourier 变换与逆变换 | 第 6 页 |

**适用条件（原文陈述）**

- 直接离散卷积复杂度 $O(N^4)$，采用 FFT 降至 $O(N^2\log N)$。【第 5 页】
- FFT 隐含周期边界假设，与 EHL 接触的非周期性质不一致；因此在 $X$、$Y$ 两个方向将计算域加倍并零填充，以消除周期卷积的环绕误差。【第 5–6 页】
- FFT 模块在 PyTorch 计算图中保持可微，可端到端联合训练压力预测与弹性变形重构。【第 6 页】

### 3.10 物理约束损失

PDE 残差损失：

$$
\mathcal{L}_{Rey}=\frac{1}{N_r}\sum_{i=1}^{N_r}\left|\frac{\partial}{\partial x}\left(\varepsilon\frac{\partial P_\theta}{\partial x}\right)
+\frac{\partial}{\partial y}\left(\varepsilon\frac{\partial P_\theta}{\partial y}\right)
-\frac{\partial(\rho H)}{\partial x}\right|^{2}
\tag{36}
$$

【来源：第 6 页，式 (36)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\varepsilon$ | 变系数项，$\varepsilon=\lambda\rho H^{3}/\mu$ | 第 6 页 |
| $\rho,\ \mu,\ H$ | 无量纲密度、黏度、膜厚 | 第 6 页 |
| $\lambda$ | 无量纲化过程中产生的一组常数 | 第 6 页 |

载荷平衡损失：

$$
\mathcal{L}_{Load}=\left(\iint_{\Omega}P_\theta\,dXdY-W_{target}\right)^{2}
\tag{37}
$$

【来源：第 6 页，式 (37)】

**符号定义**：$W_{target}$ 为目标外加载荷；载荷积分采用梯形法则计算。【第 6 页】

边界条件损失：

$$
P\big|_{\partial\Omega}=0
\tag{38}
$$

$$
\mathcal{L}_{Bc}=\frac{1}{|\partial\Omega|}\sum_{(i,j)\in\partial\Omega}\left|P_\theta\left(X_i,Y_j\right)\right|^{2}
\tag{39}
$$

【来源：第 6 页，式 (38)–(39)】

**符号定义**：$|\partial\Omega|$ 为边界配点数。【第 6 页】

**适用条件（原文陈述）**：远场压力边界取零，对应无量纲环境压力。【第 6 页】

总损失：

$$
\mathcal{L}_{all}=\lambda_{Rey}\mathcal{L}_{Rey}+\lambda_{Load}\mathcal{L}_{Load}+\lambda_{Bc}\mathcal{L}_{Bc}
\tag{40}
$$

【来源：第 6 页，式 (40)】

### 3.11 自适应加权：逐点残差权重

$$
\mathcal{L}_{r}(\theta,A)=\frac{1}{N_r}\sum_{i,j}\left(A_{ij}f_{res}\left(x_i,y_j;\theta\right)\right)^{2}
\tag{41}
$$

【来源：第 7 页，式 (41)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $A$ | $N\times N$ 逐点权重矩阵，初始值接近常数 | 第 7 页 |
| $f_{res}(x_i,y_j;\theta)$ | 采样点处的 Reynolds 方程残差 | 第 7 页 |

**适用条件（原文陈述）**：网络参数 $\theta$ 通过最小化加权残差逼近物理解，权重矩阵 $A$ 通过最大化加权残差自动强调残差较大的区域（压力峰及其邻域）；实现上通过反向传播时反转 $A$ 的梯度符号，使 $A$ 在梯度下降框架内执行梯度上升。【第 7 页】

### 3.12 幂正则化总损失

$$
\widetilde{\mathcal{L}}(\theta,A)
=\sum_{k=1}^{K}w_k\left(\mathcal{L}_{s,k}(\theta)\right)^{\frac{1}{m_k}}
+w_r\left(\mathcal{L}_{r}(\theta,A)\right)^{\frac{1}{n}},
\qquad m_k>0,\ n>0
\tag{42}
$$

【来源：第 7 页，式 (42)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\mathcal{L}_{s,k}$ | 除 PDE 残差外的各项约束（边界、载荷等） | 第 7 页 |
| $m_k,\ n$ | 尺度正则化参数 | 第 7 页 |
| $w_k,\ w_r$ | 常数权重 | 第 7 页 |

**适用条件（原文陈述）**：基线设置 $m_k=n=3$、$w_k=w_r=1$；对不同量级的损失做幂运算，可在梯度层面软压缩过大的分量，缓解多量级约束之间的优化竞争。【第 7 页】

### 3.13 Min–Max 优化目标

$$
\min_{\theta}\max_{A}\mathcal{L}_{Reynolds}(\theta,A)
=\min_{\theta}\max_{A}\sum_{i,j}\left(A_{ij}f_{res}\left(x_i,y_j\right)\right)^{2}
\tag{43}
$$

【来源：第 7 页，式 (43)】

**符号定义**：同上。【第 7 页】

---

## 4. 三种表面形貌（第 8 页）

### 4.1 光滑表面

$$
h_r(X,Y)\equiv0
\tag{44}
$$

【来源：第 8 页，式 (44)】

**适用条件（原文陈述）**：基线参考工况；膜厚变化主要来自几何项与弹性变形项；用于验证 PINN 捕捉经典 EHL 压力分布与二次压力峰的能力。【第 8 页】

### 4.2 周期粗糙表面

$$
h_r(X,Y)=A_r\cos\left(\frac{2\pi X}{\lambda_x}\right)\sin\left(\frac{2\pi Y}{\lambda_y}\right)
\tag{45}
$$

【来源：第 8 页，式 (45)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $A_r$ | 无量纲粗糙度幅值，原文取 $0.1$ | 第 8 页 |
| $\lambda_x,\ \lambda_y$ | $x$、$y$ 方向波长，原文取 $\lambda_x=\lambda_y=0.08$ | 第 8 页 |

**适用条件（原文陈述）**：确定性周期粗糙度；用于检验网络对给定单频高频扰动的响应与峰值特征保持能力。【第 8 页】

### 4.3 分形粗糙表面（二维 W–M 函数）

$$
\begin{aligned}
h_r={}&\left(\frac{G}{L}\right)^{D-2}\left(\frac{\ln\gamma}{M}\right)^{1/2}
\sum_{m=1}^{M}\sum_{n=0}^{n_{\max}}\gamma^{(D-3)n}\\
&\times\left\{\cos\phi_{m,n}
-\cos\left[\frac{2\pi\gamma^{n}\sqrt{x^{2}+y^{2}}}{L}
\cos\left(\tan^{-1}\left(\frac{y}{x}\right)-\frac{\pi m}{M}\right)+\phi_{m,n}\right]\right\}
\end{aligned}
\tag{46}
$$

【来源：第 8 页，式 (46)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $G$ | 尺度因子（scaling factor） | 第 9 页表 3 |
| $D$ | 分形维数 | 第 9 页表 3 |
| $L$ | 表面采样长度，用于归一化空间坐标 | 第 9 页表 3 |
| $\gamma$ | 频率比 | 第 9 页表 3 |
| $M$ | 角向模态数 | 第 9 页表 3 |
| $n_{\max}$ | 最大频率指数 | 第 9 页表 3 |
| $\phi_{m,n}$ | 随机相位；用固定随机种子生成以保证可重复性 | 第 8 页 |

**参数取值（表 3，第 9 页）**：$G=1\times10^{-10}$，$D=2.0$，$L=4.0$，$\gamma=1.5$，$M=10$，$n_{\max}=10$。

**适用条件（原文陈述）**：用于模拟真实工程表面的自相似、多尺度随机特征；表面呈宽带谱特征；固定随机相位以保证不同方法公平比较。【第 8–9 页】

---

## 5. 误差评价指标（第 9–10 页）

### 5.1 全域相对误差

$$
\varepsilon(P)=\frac{\sum_{i,j}\left|P_{ij}^{pred}-P_{ij}^{ref}\right|\Delta X\Delta Y}
{\sum_{i,j}\left|P_{ij}^{ref}\right|\Delta X\Delta Y}\times100\%
\tag{47}
$$

【来源：第 9 页，式 (47)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $P_{ij}^{ref}$ | FDM 参考解 | 第 9 页 |
| $P_{ij}^{pred}$ | PINN 预测值 | 第 9 页 |

### 5.2 高压区相对误差

$$
\Omega_h=\left\{(X_i,Y_j)\in\Omega\ \middle|\ P_{ij}^{ref}\ge\eta P_{\max}^{ref}\right\}
\tag{48}
$$

$$
\varepsilon_{\Omega_h}(P)
=\frac{\sum_{i,j\in\Omega_h}\left|P_{ij}^{pred}-P_{ij}^{ref}\right|\Delta X\Delta Y}
{\sum_{i,j\in\Omega_h}\left|P_{ij}^{ref}\right|\Delta X\Delta Y}\times100\%
\tag{49}
$$

【来源：第 9 页，式 (48)–(49)】

**符号定义**：$P_{\max}^{ref}$ 为 FDM 参考解的最大压力；$\eta$ 为阈值系数，原文取 $\eta=0.01$。【第 9 页】

**适用条件（原文陈述）**：参考压力不低于参考峰值压力 1% 的区域视为有效高压区；该指标对高压区内的压力误差更敏感。【第 9 页】

### 5.3 中心线相对误差

$$
\varepsilon_{Y=0}(P)
=\frac{\sum_{i=1}^{N_x}\left|P_i^{pred}-P_i^{ref}\right|}
{\sum_{i=1}^{N_x}\left|P_i^{ref}\right|}\times100\%
\tag{50}
$$

【来源：第 9 页，式 (50)】

**符号定义**：$N_x$ 为 $Y=0$ 截线上的采样点数。【第 9 页】

**适用条件（原文陈述）**：EHL 的关键流变特征主要沿中心线分布，用于评价模型重构局部强非线性结构的能力。【第 9 页】

### 5.4 峰值误差

$$
\varepsilon_{\max P}
=\frac{\left|P_{\max}-P_{\max}\right|}{P_{\max}}\times100\%
\tag{51}
$$

【来源：第 9 页，式 (51)】

> 转录说明：原文公式中分子两项均印作 $P_{\max}$，PDF 中未显示区分预测值与参考值的上标；按原样转录，未自行补上标。

**符号定义**：$P_{\max}$ 为峰值压力（原文未在式旁进一步区分预测/参考）。【第 9 页】

### 5.5 物理一致性误差（载荷平衡）

$$
\varepsilon_W=\frac{\left|\iint_{\Omega}P_{PINN}\,d\Omega-W_{target}\right|}{W_{target}}\times100\%
\tag{52}
$$

【来源：第 10 页，式 (52)】

**符号定义**：$P_{PINN}$ 为 PINN 预测压力场；$W_{target}$ 为目标载荷。【第 10 页】

**适用条件（原文陈述）**：通过数值积分预测压力场评估其是否满足规定载荷条件，量化全局载荷平衡意义下的物理一致性。【第 10 页】

---

## 6. 参数敏感性设置（第 19–20 页）

### 6.1 基线权重设置

$$
m_k=3,\qquad n=3,\qquad w_r=w_k=1.0,\qquad A_0=1.0
\tag{53}
$$

【来源：第 19 页，式 (53)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $m_k$ | 非 Reynolds 约束项的幂正则化指数 | 第 19 页 |
| $n$ | Reynolds 残差项的幂正则化指数 | 第 19 页 |
| $w_r,\ w_k$ | 常数权重，敏感性分析中取 1.0 | 第 19 页 |
| $A_0$ | 自适应权重矩阵初值，取 1.0 | 第 19 页 |

### 6.2 敏感性扫描设置

$$
m_k=\{1,2,3\},\qquad n=\{1,2,3\}
\tag{54}
$$

【来源：第 19 页，式 (54)】

**适用条件（原文陈述）**：共九组参数设置；其余网络结构、物理参数与训练设置保持不变。【第 19 页】

### 6.3 初始中心膜厚的扰动

$$
H_0^{(0)}=cH_{DH},\qquad c=\{0.5,0.75,1.0,1.25,1.5\}
\tag{55}
$$

【来源：第 20 页，式 (55)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $H_0^{(0)}$ | 可训练中心膜厚参数的初值 | 第 20 页 |
| $H_{DH}$ | Dowson–Hamrock 经验公式给出的中心膜厚 | 第 20 页 |
| $c$ | 扰动系数 | 第 20 页 |

**适用条件（原文陈述）**：除 $H_0^{(0)}$ 外所有设置保持不变；FDM 参考解只用于最终误差评估，不参与网络训练。【第 20 页】

---

## 附：原文未找到定义的符号与转录说明

| 符号/位置 | 情况 |
|---|---|
| $D_A$（式 (33)） | 原文未在式旁单独给出文字定义；仅作为粗糙度项 $H_r$ 的系数出现。 |
| 式 (51) | 分子中的两个 $P_{\max}$ 在 PDF 中未显示区分预测/参考的上标；按原文转录。 |
| 式 (46) 的 $x,y$ | 公式中写 $x,y$，但表 3 与正文使用无量纲坐标 $X,Y$；原文未说明二者关系，照录。 |
| $\lambda$（式 (36)） | 仅说明为"无量纲化过程中产生的一组常数"，未给出具体表达式。 |
| $H_{DH}$（式 (55)） | 原文未给出具体表达式（指向 Dowson–Hamrock 经验公式）。 |
| 图 1 中的公式框 | 框架图内含 Reynolds 残差、膜厚、变形、黏度/密度等公式的示意，正文未编号；本摘录以正文编号公式为准，未逐条转录图内小字。 |
