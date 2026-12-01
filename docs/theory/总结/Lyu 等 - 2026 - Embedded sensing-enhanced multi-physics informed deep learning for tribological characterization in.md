# Embedded sensing-enhanced multi-physics informed deep learning for tribological characterization in aerospace electro-hydrostatic modules

- 原始文件：`原始PDF/Lyu 等 - 2026 - Embedded sensing-enhanced multi-physics informed deep learning for tribological characterization in.pdf`
- 期刊信息：Computers & Industrial Engineering 219 (2026) 112223
- 原文页数：18 页
- 页码约定：本文所标页码均为 **PDF 物理页**（第 1 页即文章首页）
- 公式编号：沿用原文编号 (1)–(33)。**原文存在重复编号：式 (30) 出现两次**（一次为边界损失 $L_{t2}$，一次为数据损失 $L_d$）；本摘录按原文照录并分别注明。
- 转录说明：公式以 PDF 页面图像为准逐字转录；符号定义按原文英文表述翻译，原文未给出的写"原文未找到"。

---

## 1. 柱塞腔压力与孔口流动模型（第 5–6 页）

### 1.1 腔室压力变化

$$
q(t)=\frac{V}{\beta_C}\frac{dp(t)}{dt}
\tag{1}
$$

$$
\frac{dp(t)}{dt}=\frac{\beta_C}{V}Q_{in}(t)
\tag{2}
$$

【来源：第 5 页，式 (1)–(2)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $q$ | 体积流量，单位 m³/s | 第 5 页 |
| $V$ | 腔室体积（cavity volume），单位 m³ | 第 5 页 |
| $\beta_C$ | 流体体积模量（bulk modulus），单位 Pa | 第 5 页 |
| $p(t)$ | 腔室压力 | 第 5 页 |
| $Q_{in}(t)$ | 通过孔口的体积流量 | 第 5–6 页 |

**适用条件（原文陈述）**

- 柱塞腔经过配流盘的过渡区（dead zone）时，压力可能因微泄漏逐渐降低或升高；为计算方便，原文忽略过渡区泄漏引起的压力变化。【第 5 页】
- 式 (1) 用 $q(t)$、式 (2) 用 $Q_{in}(t)$，原文未说明二者记号差异；照录。

### 1.2 Reynolds 数

$$
R=\frac{\rho\left(Q_{in}/A_0\right)D_h}{\mu}
=\frac{\rho\left(Q_{in}/A_0\right)}{\mu}\frac{4A_0}{S_{dms}}
=\frac{4\rho}{\mu R}\frac{Q_{in}}{S_{dms}}
\tag{3}
$$

【来源：第 6 页，式 (3)】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $R$ | Reynolds 数 | 第 6 页 |
| $A_0$ | 孔口流动截面积，m² | 第 6 页 |
| $S$ | 孔口截面湿周（wetted perimeter），m | 第 6 页 |
| $Q_{in}$ | 通过孔口的体积流量，m³/s | 第 6 页 |
| $S_{dms}$ | 孔口截面的无量纲湿周 | 第 6 页 |

> 转录说明：式 (3) 最右端分母中同时出现 $R$ 与 $S_{dms}$，而 $R$ 在本式左侧为 Reynolds 数；原文如此，未改写。$D_h$ 见式 (4)。

### 1.3 水力直径

$$
D_h=\frac{4A}{S}
\tag{4}
$$

【来源：第 6 页，式 (4)】

**符号定义**：$A$ 为孔口流动截面积；$S$ 为湿周。【第 6 页】

### 1.4 式 (5)

$$
Ra=\frac{4\rho}{\mu R}\frac{Q_{in}}{S_{dms}}
\tag{5}
$$

【来源：第 6 页，式 (5)】

**符号定义**：**原文未找到 $Ra$ 的文字定义**（正文紧接着只解释了 $R$、$A_0$、$S$、$Q$、$S_{dms}$，未解释 $Ra$）。此处按原文照录。

### 1.5 过渡 Reynolds 数

$$
R_t=\left(\frac{0.611}{\delta}\right)^{2}
\tag{6}
$$

【来源：第 6 页，式 (6)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $R_t$ | 过渡 Reynolds 数 | 第 6 页 |
| $\delta$ | 层流流量系数：锐边狭缝孔口取 0.15，锐边圆孔口取 0.2 | 第 6–7 页、表 1 |

**表 1 过渡 Reynolds 数（第 7 页）**

| 孔口类型 | 层流流量系数 $\delta$ | 过渡 Reynolds 数 $R_{et}$ |
|---|---|---|
| 锐边狭缝孔口（sharp-edged slit orifice） | 0.15 | 16.592044 |
| 锐边圆孔口（sharp-edged circular orifice） | 0.2 | 9.333025 |

【来源：第 7 页，表 1；原文未编号】

### 1.6 流入流量（湍流孔口）

$$
Q_{in}=C_dA_0\sqrt{\frac{2}{\rho}\left(P_1-P_2\right)}
=C_dR^{2}\sqrt{\frac{2p_a}{\rho}}A_{dms}\sqrt{P_1-P_2}
\tag{7}
$$

$$
Q_{in}=C_dR^{2}\sqrt{\frac{2p_a}{\rho}}\cdot A_{dms}\sqrt{P_1-P_2}
\tag{8}
$$

【来源：第 6 页，式 (7)–(8)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $C_d$ | 流量系数（discharge coefficient），取 0.611 | 第 6 页 |
| $P_1,\ P_2$ | 孔口上下游压力 | 第 6 页 |
| $p_a$ | 原文未单独给出文字定义（仅以 $\sqrt{2p_a/\rho}$ 出现） | 第 6 页 |
| $A_{dms}$ | 孔口流动截面积（无量纲） | 第 6 页 |

**适用条件（原文陈述）**：阀板孔口面积远大于与柱塞腔的重叠/开口面积，故取 $C_d=0.611$；先按湍流孔口公式计算 $Q_{in}$，再用 $R$ 判断流态。【第 6–7 页】

### 1.7 流出流量（层流孔口）

$$
Q_{in}=\frac{2\delta^{2}D_hA_0}{\mu}\left(P_1-P_2\right)
=\frac{2\delta^{2}\left(R\cdot D_h\right)\cdot\left(R^{2}\cdot A_{dms}\right)}{\mu}\cdot p_a\left(P_1-P_2\right)
\tag{9}
$$

$$
Q_{in}=\frac{8\delta^{2}R^{3}p_aA_{dms}^{2}}{\mu S_{dms}}\left(P_1-P_2\right)
\tag{10}
$$

【来源：第 6 页，式 (9)–(10)】

**符号定义**：同式 (3)–(8)；$\mu$ 为动力黏度。【第 6 页】

**适用条件（原文陈述）**：若 $R$ 判断为层流，则改用层流孔口公式重新计算 $Q_{in}$；在层流–湍流边界处需在两个公式间反复校核。【第 7 页】

### 1.8 初始接触处间隙的纵横比

$$
\frac{W}{b}
=\frac{2\cdot\dfrac{t_p}{2}\cdot\sin\theta}{2\cdot\dfrac{t_p}{2}\cdot\left(1-\cos\theta\right)}\Bigg|_{\theta\to0}
=\frac{\sin\theta}{1-\cos\theta}\Bigg|_{\theta\to0}
=+\infty
\tag{11}
$$

【来源：第 7 页，式 (11)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $W/b$ | 间隙纵横比（aspect ratio） | 第 7 页 |
| $t_p$ | 配流盘腰形孔宽度 | 第 7 页 |
| $\theta$ | 柱塞腔与腰形孔重叠处的圆周角 | 第 7 页 |

### 1.9 狭缝孔口区域的量纲一范围

$$
\frac{\sin\theta}{1-\cos\theta}=K
\;\rightarrow\;
\frac{\sqrt{1-\left(1-\dfrac{2Rl}{t_p}\right)^{2}}}{\dfrac{2Rl}{t_p}}=K
\;\rightarrow\;
l=\frac{t_p}{\left(K^{2}+1\right)R}
\tag{12}
$$

【来源：第 7 页，式 (12)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $K$ | 纵横比（aspect ratio） | 第 7 页 |
| $l$ | 锐边狭缝孔口区域的无量纲范围 | 第 7 页 |
| $R$ | 柱塞腔半径（原文未在本式旁单独说明，沿用几何符号） | 第 7 页 |

**适用条件（原文陈述）**：$K$ 至少取 10，以保证量级差。【第 6–7 页】

---

## 2. 瞬态承载区域的分段（第 7–8 页）

整个圆周区域按柱塞腔的圆周中心位置分为 10 段，每段具有不同的孔口流动特性。【第 7 页】

### 2.1 Segment 1：锐边狭缝孔口（$\delta=0.15$）

$$
\varphi_{hs}\ge\frac{\pi}{2}-\left(\frac{\theta_f}{2}+\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}-\frac{2t_p}{2R};\qquad
\varphi_{hs}<\frac{\pi}{2}-\left(\frac{\theta_f}{2}+\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}-\frac{2t_p}{2R}+l
\tag{13}
$$

【来源：第 7 页，式 (13)】

> 转录说明：原文紧接着的符号说明写的是 $\varphi_{hb}$（柱塞腔中心的量纲一周向位置）、$\theta_{hb}$（柱塞腔圆周角）、$\theta_t$（腰形孔圆周角），而式 (13) 中使用的是 $\varphi_{hs}$、$\theta_f$、$\theta_{hs}$。原文符号不一致，照录。

### 2.2 Segment 2：锐边圆孔口（$\delta=0.2$）

$$
\varphi_{hs}\ge\frac{\pi}{2}-\left(\frac{\theta_f}{2}+\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}-\frac{2t_p}{2R}+l;\qquad
\varphi_{hs}<\frac{\pi}{2}-\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}
\tag{14}
$$

【来源：第 7 页，式 (14)】

### 2.3 Segment 3：锐边圆孔口（$\delta=0.2$，孔口达到最大宽度）

$$
\varphi_{hs}\ge\frac{\pi}{2}-\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360};\qquad
\varphi_{hs}\le\frac{\pi}{2}+\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}
\tag{15}
$$

【来源：第 7 页，式 (15)】

**适用条件（原文陈述）**：该区域关于腰形孔的对称轴对称分布。【第 7 页】

### 2.4 Segment 4：锐边圆孔口（$\delta=0.2$，与 Segment 2 关于腰形孔对称轴对称）

$$
\varphi_{hs}>\frac{\pi}{2}+\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360};\qquad
\varphi_{hs}\le\frac{\pi}{2}+\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}+\frac{2t_p}{2R}-l
\tag{16}
$$

【来源：第 7 页，式 (16)】

### 2.5 Segment 5：锐边狭缝孔口（$\delta=0.15$，与 Segment 1 关于腰形孔对称轴对称）

$$
\varphi_{hs}>\frac{\pi}{2}+\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}+\frac{2t_p}{2R}-l;\qquad
\varphi_{hs}\le\frac{\pi}{2}+\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}+\frac{2t_p}{2R}
\tag{17}
$$

【来源：第 7 页，式 (17)】

**适用条件（原文陈述）**：其余 Segment 6–7 由 Segment 1–5 分别加 90° 相位角确定；以 Segment 1–3 为例给出孔口截面积与湿周计算，其余按对称/中心对称原理转换。【第 7 页】

### 2.6 Segment 1 与 2 的几何关系

$$
\frac{b}{2}=\frac{t_p}{2R}\left(1-\cos\frac{\theta_{fhs}}{2}\right)
\;\rightarrow\;
\sin\frac{\theta_{fhs}}{2}=\sqrt{1-\cos^{2}\frac{\theta_{fhs}}{2}}
\tag{18}
$$

【来源：第 7 页，式 (18)】

**符号定义**：$b$ 为孔口宽度；$\theta_{fhs}$ 为柱塞腔圆弧上重叠区域的圆周角（原文符号说明处写作 $\theta_{ths}$，与式中 $\theta_{fhs}$ 不一致）。【第 7–8 页】

### 2.7 孔口截面积与湿周

$$
A_{in}=\left(\frac{t_p}{2R}\right)^{2}\cdot\left(\theta_{fhs}-\sin\theta_{fhs}\right)
\tag{19}
$$

$$
S_{in}=\frac{t_p\theta_{fhs}}{R}
\tag{20}
$$

【来源：第 8 页，式 (19)–(20)】

**符号定义**：$A_{in}$ 为孔口截面积；$S_{in}$ 为湿周；$\theta_{fhs}$ 的取值范围为 $[0,\pi]$ 弧度。【第 8 页】

### 2.8 Segment 3 的截面积

$$
A_{in}=\left(\frac{t_p}{2R}\right)^{2}\pi
+\frac{1}{2}\theta_{hs}\left[\left(1+\frac{t_p}{2R}\right)^{2}-\left(1-\frac{t_p}{2R}\right)^{2}\right]
=\left(\frac{t_p}{2R}\right)^{2}\pi+\frac{t_p\theta_{hs}}{R}
\tag{21}
$$

【来源：第 8 页，式 (21)】

**符号定义**：$\theta_{hs}$ 为重叠区域的圆周角（原文符号说明处写作 $\theta_{ths}$）；其最大值等于柱塞腔自身的圆周角。【第 8 页】

### 2.9 Segment 3 的圆周范围

$$
\varphi_{hs}\le\frac{\pi}{2}+\left(\frac{\theta_f}{2}-\frac{\theta_{hs}}{2}\right)\frac{2\pi}{360}+\frac{2t_p}{2R}
\tag{22}
$$

【来源：第 8 页，式 (22)】

### 2.10 每个时间步的腔压积分

$$
p=p_0+\int_{t_1}^{t_2}\frac{dp(t)}{dt}\,dt
=p_0+\frac{\beta_c}{V}\int_{t_1}^{t_2}Q_{in}(t)\,dt
=p_0+\frac{\beta_cQ_{in}t}{V}
\tag{23}
$$

$$
p=p_0+\frac{\beta_cQ_{in}t}{V}
\tag{24}
$$

【来源：第 8 页，式 (23)–(24)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $p_0$ | 初始压力 | 第 8 页 |
| $t$ | 时间 | 第 8 页 |
| $\beta_c$ | 体积模量（原文此处小写 $c$，式 (1)(2) 为大写 $C$） | 第 5、8 页 |

> 转录说明：式 (23) 积分上限写作 $t_2$，而结果中写 $t$；原文如此。

---

## 3. 周向连续性的有限差分离散（第 8 页）

环形计算域含两个腰形槽；为便于差分矩阵求解，将环形区域截断为近似矩形求解域，并要求神经网络本身满足周向周期性条件。【第 8 页】

### 3.1 椭圆型 PDE 的差分形式

$$
-c_{ij}\left(\frac{u_{i,j-1}-2u_{ij}+u_{i,j+1}}{h_\varphi^{2}}
+\frac{u_{i-1,j}-2u_{ij}+u_{i+1,j}}{h_\lambda^{2}}\right)
+a_{ij}u_{ij}=f_{ij}
\tag{25}
$$

【来源：第 8 页，式 (25)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $u_{ij}$ | 节点未知函数值 | 第 8 页 |
| $c_{ij},\ a_{ij},\ f_{ij}$ | 椭圆型 PDE 的变系数与源项 | 第 8 页 |
| $h_\varphi,\ h_\lambda$ | 周向与径向网格间距 | 第 8 页 |

### 3.2 矩阵形式

$$
\left[-\mathrm{Diag}_c\left(D_{\varphi\varphi}+D_{\lambda\lambda}\right)+\mathrm{Diag}_a\right]u
=\mathrm{Diag}_f\,u
\tag{26}
$$

【来源：第 8 页，式 (26)】

> 转录说明：右端原文印作 $\mathrm{Diag}_f\,u$（含末尾的 $u$）；按原文照录。按上下文，右端通常应为 $\mathrm{Diag}_f$ 或 $\mathrm{Diag}_f\cdot\mathbf{1}$。

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\mathrm{Diag}_c,\mathrm{Diag}_a,\mathrm{Diag}_f$ | 由系数 $c,a,f$ 组成的对角矩阵 | 第 8 页 |
| $D_{\varphi\varphi},D_{\lambda\lambda}$ | 周向、径向二阶差分算子 | 第 8 页 |
| $u$ | 未知函数值列向量 | 第 8 页 |
| $N$ | 求解域内节点总数 | 第 8 页 |

### 3.3 周向周期性的差分处理

$$
\left.\frac{\partial^{2}u}{\partial\varphi^{2}}\right|_{1,j}
=\frac{u_{X-1,j}-2u_{1,j}+u_{2,j}}{h_\varphi^{2}}
\tag{27}
$$

$$
\left.\frac{\partial^{2}u}{\partial\varphi^{2}}\right|_{X-1,j}
=\frac{u_{X-2,j}-2u_{X-1,j}+u_{1,j}}{h_\varphi^{2}}
\tag{28}
$$

【来源：第 8 页，式 (27)–(28)】

**符号定义**：$X$ 为周向节点总数（原文未单独说明，按式中下标推断）；每行第一个节点与倒数第二个节点互为差分元素，以实现周向周期。【第 8 页】

**适用条件（原文陈述）**：沿周向坐标 $\varphi$，初始压力 $p(\varphi=0,\lambda)$ 与终端压力 $p(\varphi=2\pi,\lambda)$ 在所有时刻必须相等。【第 8 页】

---

## 4. 分层嵌套 PINN 的损失函数（第 9–10 页）

理论残差仅在外层 PINN 中引入，由三部分组成；$u_{nn}$ 表示网络预测值，$N$ 表示全部配点（内部点、边界条件点、周向周期边界点）。【第 9 页】

### 4.1 控制方程残差损失

$$
L_{t1}=\frac{1}{N_{in}}\sum_{i=1}^{N_{in}}\left(f_l\left(u_{nn}\right)-f_r\left(u_{nn}\right)\right)^{2}
\tag{29}
$$

【来源：第 9 页，式 (29)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $N_{in}$ | 内部配点数 | 第 9 页 |
| $f_l(\cdot),\ f_r(\cdot)$ | 控制方程左、右两端 | 第 9 页 |
| $u_{nn}$ | 网络预测值 | 第 9 页 |

**适用条件（原文陈述）**：通过计算对应方程两端之差的均方值来评估控制方程残差。【第 9 页】

### 4.2 边界条件残差损失

$$
L_{t2}=\frac{1}{N_b}\sum_{i=1}^{N_b}\left(u_{nn}\left(\varphi_{b1},\lambda_{b1}\right)-P_b\right)^{2}
\tag{30}
$$

【来源：第 9 页，式 (30)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $N_b$ | 边界配点数 | 第 9 页 |
| $\varphi_{b1},\ \lambda_{b1}$ | 边界配点坐标 | 第 9 页 |
| $P_b$ | 边界处规定的压力值 | 第 9 页 |

**适用条件（原文陈述）**：包含四部分——CB/VP 界面的内、外边界，以及两个腰形槽边界；两个腰形槽分别按高压区与低压区给定压力，其余界边界赋腔室压力。【第 9 页】

### 4.3 周向周期性残差损失

$$
L_{t3}=\frac{1}{N_c}\sum_{i=1}^{N_c}\left(u_{nn}\left(\varphi_{b1},:\right)-u_{nn}\left(\varphi_{br},:\right)\right)^{2}
\tag{31}
$$

【来源：第 9 页，式 (31)】

$$
L'_{t3}=\frac{1}{N_c}\sum_{i=1}^{N_c}\left(\frac{\partial u_{nn}\left(\varphi_{b1},:\right)}{\partial\varphi}
-\frac{\partial u_{nn}\left(\varphi_{br},:\right)}{\partial\varphi}\right)^{2}
\tag{32}
$$

【来源：第 10 页，式 (32)】

$$
L''_{t3}=\frac{1}{N_c}\sum_{i=1}^{N_c}\left(\frac{\partial^{2}u_{nn}\left(\varphi_{b1},:\right)}{\partial\varphi\partial\lambda}
-\frac{\partial^{2}u_{nn}\left(\varphi_{br},:\right)}{\partial\varphi\partial\lambda}\right)^{2}
\tag{33}
$$

【来源：第 10 页，式 (33)】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $N_c$ | 周向周期边界配点数 | 第 9 页 |
| $\varphi_{b1},\ \varphi_{br}$ | 节点矩阵左、右边界 | 第 9–10 页 |

**适用条件（原文陈述）**：CB/VP 界面构成环形计算域；节点矩阵左右边界的节点值及其一阶、二阶偏导数均约束为相同。【第 9–10 页】

### 4.4 数据损失（重复编号 (30)）

$$
L_d=\frac{1}{N_t}\sum_{i=1}^{N_t}\left(u_{nn}-u_d\right)^{2}
\tag{30}
$$

【来源：第 10 页，式 (30)】

> 转录说明：原文在式 (30) 处第二次使用编号 30（前一次为第 9 页的 $L_{t2}$）。此处按原文照录，不重新编号。

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $u_d$ | 给定配点处的参考数据值 | 第 10 页 |
| $N_t$ | 训练集配点总数 | 第 10 页 |

**适用条件（原文陈述）**

- 内层 ANN 的训练数据全部来自 EHM 热实验；外层 PINN 的两个预测变量（动态压力 $P$ 与膜厚 $H$）不直接对应实测温度变量，因此用 TEHD 模型（耦合已训练 ANN）的数值结果作为 PINN 训练参考数据。【第 10 页】
- 数据损失形式对两个网络相同，均为预测值与参考值的均方误差。【第 10 页】

---

## 附：原文未找到定义的符号与转录说明

| 符号/位置 | 情况 |
|---|---|
| $Ra$（式 (5)） | 原文未给出文字定义；紧接的说明只解释 $R$、$A_0$、$S$、$Q$、$S_{dms}$。 |
| $p_a$（式 (7)–(10)） | 仅以 $\sqrt{2p_a/\rho}$ 出现，原文未单独解释。 |
| $D_A$ / $D_A H_r$ | 本文未出现；若与 Zhao 论文混读，注意不是同一符号体系。 |
| 式 (13)–(22) 的符号 | 式 (13) 使用 $\varphi_{hs}$、$\theta_f$、$\theta_{hs}$，而紧随其后的文字解释为 $\varphi_{hb}$、$\theta_{hb}$、$\theta_t$；式 (18)–(21) 使用 $\theta_{fhs}$，文字解释为 $\theta_{ths}$。原文符号不一致，均照录。 |
| 式 (26) 右端 | 原文印作 $\mathrm{Diag}_f\,u$，与通常的矩阵形式不同；照录。 |
| 式 (30) | 原文重复编号：第 9 页 $L_{t2}$ 与第 10 页 $L_d$ 均为 (30)。 |
| 图 9 中的公式框 | 框架图内示意了瞬态 Reynolds 方程、无量纲化、PDE 与接触力积分（$F=\frac{4}{3}E^{*}nR^{1/2}\int(z-h)^{3/2}f(h)\,dh$ 一类），正文未给编号且字号很小；本摘录以正文编号公式为准，未逐条转录图内小字。 |
