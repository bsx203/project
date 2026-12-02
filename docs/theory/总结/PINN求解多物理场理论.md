# PINN 求解多物理场耦合问题理论

- 原始文件：`原始PDF/PINN求解多物理场理论.pdf`
- 原文页数：38 页（PDF 末尾另有 1 页空白）
- 页码约定：本文所标页码均为 **PDF 物理页**（第 1 页即标题页）
- 公式编号：**原文全部公式未编号**。因此凡未编号者只标注页码，并注明"原文未编号"；不虚构公式号。原文中按 (1)(2) 等编号的公式在本文件中不存在。
- 转录说明：公式以 PDF 页面图像为准逐字转录；正文给出的符号定义按原文表述摘录，原文未给出的写"原文未找到"。

---

## 1. 坐标系、几何与无量纲化（第 2–3 页）

### 1.1 坐标与无量纲坐标

$$
X=\frac{x}{L_x},\qquad Y=\frac{y}{L_y}
$$

【来源：第 2 页，原文未编号（"坐标系与几何对象"第 2 条）】

**符号定义（原文给出的部分）**

| 符号 | 定义 | 出处 |
|---|---|---|
| $x$ | 周向坐标（相对滑动方向） | 第 2 页 |
| $y$ | 轴向坐标（泄漏方向） | 第 2 页 |
| $z$ | 膜厚方向（由旋转轴表面指向密封唇） | 第 2 页 |
| $L_x$ | 周向计算域长度；周向采用周期性边界条件 | 第 2 页 |
| $L_y$ | 轴向计算域长度（$0\le y\le L_y$），即静态接触带宽度 | 第 2 页 |

**适用条件**：周向取周期性边界；轴向范围为 $0\le y\le L_y$。【第 2 页】

### 1.2 综合粗糙度与无量纲膜厚

$$
\sigma=\sqrt{\sigma_1^{2}+\sigma_2^{2}},\qquad H=\frac{h}{\sigma}
$$

【来源：第 2 页，原文未编号（"坐标系与几何对象"最后一条）】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\sigma$ | 综合粗糙度标准差，同时作为膜厚特征尺度 | 第 2 页 |
| $\sigma_1$ | 旋转轴表面粗糙度标准差（运动面 1） | 第 2 页 |
| $\sigma_2$ | 密封唇表面粗糙度标准差（静止面 2） | 第 2 页 |
| $h$ | 有量纲膜厚 | 第 2 页 |
| $H$ | 无量纲膜厚，$H=h/\sigma$ | 第 2 页 |

> **编号统一说明（2026-12-01）**：原文第 2 页把 $\sigma_1$ 标为密封唇、$\sigma_2$ 标为旋转轴；He 表 1 与代码均采用相反编号（轴 $\sigma_1$、唇 $\sigma_2$）。为避免 §5.2 两面合成公式的剪切泵送方向随编号翻转，本文档统一为 **$\sigma_1=$ 轴（运动面 1）、$\sigma_2=$ 唇（静止面 2）**，与 Patir–Cheng “surface 1 = 运动面”一致；本工况 $\sigma_1=0$、$\sigma_2=\sigma$。引用原文时保留其页码，但符号编号以本约定为准。

**适用条件**：原文未单独给出。

### 1.3 参考压力与两侧无量纲压力

$$
\Delta p_{ref}=p_{sc,\max}^{(0)}-p_c
$$

$$
\Phi_L=\frac{p_L-p_c}{\Delta p_{ref}},\qquad
\Phi_M=\frac{p_M-p_c}{\Delta p_{ref}}
$$

【来源：第 3 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $p_L$ | 润滑油侧压力（$Y=0$ 侧） | 第 3 页 |
| $p_M$ | 多介质侧压力（$Y=1$ 侧） | 第 3 页 |
| $p_a$ | 环境大气压（原文给出 0.1 MPa） | 第 3 页 |
| $p_c$ | 空化压力 | 第 3 页 |
| $p_{sc,\max}^{(0)}$ | 原文未给出文字定义（仅以上标 $(0)$ 的符号出现） | 第 3 页 |
| $\Delta p_{ref}$ | 参考压力，由上式定义 | 第 3 页 |
| $\Phi_L,\ \Phi_M$ | 润滑油侧、多介质侧的无量纲压力 | 第 3 页 |

**适用条件（原文陈述）**

- 三者均取绝对压力：$p_a$ 为环境大气压，$p_c$ 为空化压力。【第 3 页】
- 原文特别说明：$\Phi_M$ 不恒等于 1。【第 3 页】

### 1.4 两侧压力边界条件

$$
\Phi(X,0)=\Phi_L,\qquad \Phi(X,1)=\Phi_M
$$

【来源：第 3 页，原文未编号】

**符号定义**：$\Phi$ 即后文的 $\Psi$（无量纲压力，见第 11 页）；原文此处写 $\Phi(X,Y)$。【第 3 页】

**适用条件**：$Y=0$ 为润滑油侧，$Y=1$ 为多介质侧。【第 3 页】

### 1.5 膜厚分解

$$
H(Y)=H_0(Y)+\Delta H(Y)
$$

【来源：第 3 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $H_0(Y)$ | 膜厚基准；由静态装配状态（$p_f=0$、$p_{asp}=p_{sc}$）经 GW 关系逐点反算得到 | 第 3 页 |
| $\Delta H(Y)$ | 弹性半空间柔度关系给出的相对膜厚增量 | 第 3 页 |

**适用条件（原文陈述）**

- 由于弹性半空间柔度关系只给出相对增量 $\Delta H$，需补充膜厚基准 $H_0(Y)$。【第 3 页】
- 取静态装配状态（$p_f=0$、$p_{asp}=p_{sc}$）为参考态。【第 3 页】

### 1.6 纹理方向参数

$$
\gamma=\frac{\lambda_{0.5x}}{\lambda_{0.5y}}
$$

【来源：第 3 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $a$ | 纹理主方向与周向滑动方向 $x$ 的夹角 | 第 3 页 |
| $\gamma$ | 两主方向相关长度之比 | 第 3 页 |
| $\lambda_{0.5x},\ \lambda_{0.5y}$ | 原文未单独给出文字定义（仅以上式出现） | 第 3 页 |

**适用条件（原文陈述）**：$\gamma=1$ 各向同性；$\gamma>1$ 相关长度沿 $x$ 更长，纹理沿周向延伸（纵向纹理）；$\gamma<1$ 纹理沿轴向延伸（横向纹理）。【第 3 页】

---

## 2. 三步求解流程（第 3–5 页）

### 2.1 无量纲静接触压力

$$
P_{sc}(Y)=\frac{p_{sc}(y)}{\Delta p_{ref}}
$$

【来源：第 4 页，原文未编号】

**符号定义**：$p_{sc}(y)$ 为静态接触压力（有量纲）；$P_{sc}(Y)$ 为其无量纲形式。【第 4 页】

### 2.2 柔度矩阵更新膜厚（第一步第④步）

$$
\Delta H=I\,\Delta p,\qquad H^{(n+1)}=H^{(n)}+\Delta H^{(n)}
$$

【来源：第 4 页，原文未编号（第④步）】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $I$ | 法向柔度矩阵（第 4 页首次出现；第 24 页记作 $\boldsymbol{I}$） | 第 4、24 页 |
| $\Delta p$ | 压力残差向量（后文第 18 页记为 $\Delta p^{(n)}$） | 第 4、18 页 |
| $H^{(n)}$ | 第 $n$ 次迭代的无量纲膜厚 | 第 4 页 |

### 2.3 载荷校验

$$
\frac{\left|\int_0^1\left(p_f+p_{asp}\right)dY-\int_0^1 p_{sc}\,dY\right|}{\int_0^1 p_{sc}\,dY}<10^{-2}
$$

【来源：第 4 页，原文未编号（第⑤步）】

**符号定义**：$p_f$ 为流体压力；$p_{asp}$ 为微凸体接触压力；$p_{sc}$ 为静态接触压力。【第 4 页】

**适用条件（原文陈述）**：不满足则用同一组压力回到第④步重算增量；膜厚一旦更新，回到第②步。【第 4 页】

### 2.4 黏度外环收敛判据

$$
\left|\mu^{(k+1)}(T)-\mu^{(k)}(T)\right|\ge 10^{-3}
$$

【来源：第 4 页，原文未编号（第⑥步）】

**符号定义**：$\mu(T)$ 为温度相关的动力黏度；$k$ 为热子环迭代序号。【第 4 页】

**适用条件（原文陈述）**：若满足上式则更新后回到第②步重训；若小于 $10^{-3}$，进入第⑦步。【第 4 页】

### 2.5 磨损轮廓更新（第三步最外层）

$$
H_w^{(m+1)}=H_w^{(m)}+P_{sc}\,\Delta\tau_w
$$

【来源：第 5 页，原文未编号】

**符号定义**：$H_w^{(m)}$ 为第 $m$ 个磨损步的无量纲磨损深度；$\Delta\tau_w$ 原文未给出文字定义。【第 5 页】

**适用条件（原文陈述）**：训练完成收敛后计算寿命，在最外层按上式推进；轮廓更新后重回第①步。【第 5 页】

### 2.6 第一步的外环膜厚更新（第 6 页重述）

$$
H^{(n+1)}=H^{(n)}+\omega_{rel}\,\Delta H^{(n)},\qquad \Delta H^{(n)}=I\,\Delta P
$$

【来源：第 6 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\omega_{rel}$ | 膜厚欠松弛系数 | 第 6 页 |
| $\Delta P$ | 压力残差（原文此处大写 $P$） | 第 6 页 |

**适用条件（原文陈述）**：$H_0$ 只是第一步的初值 $H^{(0)}$；第一步的膜厚由外环更新。【第 6 页】

---

## 3. 网络框架（第 5–8 页）

### 3.1 周向倍频输入特征

$$
\left\{\sin\left(2\pi nX\right),\ \cos\left(2\pi nX\right)\right\},\qquad n\in\{1,2,3,6,10,16\}
$$

【来源：第 5 页，原文未编号】

**符号定义**：$n$ 为倍频阶数；低频 $n=1,2,3$ 表示接触区的整体压力分布，中频 $n=6,10,16$ 表示空化界面和唇口端部的陡变。【第 5 页】

**适用条件（原文陈述）**：最高倍频为 16，周向 64 个点保证每个波长至少有 4 个采样点；轴向坐标 $Y$ 直接输入，不做倍频。【第 5 页】

### 3.2 输出层激活与约束

$$
\Psi=\mathrm{softplus}(\cdot),\qquad \theta=\mathrm{sigmoid}(\cdot)
$$

$$
H=H_0+\mathrm{softplus}(\Delta H),\qquad \kappa\ \text{为线性头}
$$

$$
\Theta=\mathrm{softplus}(\cdot),\qquad \text{全场一个标量}
$$

【来源：第 6 页，原文未编号（"输出按步打开"表）】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\Psi$ | 无量纲压力（后文与 $F\Phi$ 等价，见第 11 页） | 第 6、11 页 |
| $\theta$ | 液体分数 | 第 6、11 页 |
| $\kappa$ | 切向扭转量（后文第 30 页定义为 $du_t/dy$ 的无量纲剪切量） | 第 6、30 页 |
| $\Theta$ | 接触区平均温升（标量，不是 $\Theta(Y)$） | 第 6 页 |

**适用条件（原文陈述）**：softplus 只保证 $\Psi\ge 0$；两侧边界不靠 softplus，而由 $L_P$ 和 $L_\theta$ 约束。【第 6 页】

### 3.3 两侧边界条件（网络约束形式）

$$
\Psi(X,0)=\Phi_L,\qquad \Psi(X,1)=\Phi_M,\qquad \theta(X,0)=\theta(X,1)=1
$$

【来源：第 6 页，原文未编号】

**符号定义**：同第 1.3、1.4 节。【第 3、6 页】

### 3.4 微凸体压力由膜厚闭合

$$
P_{asp}(Y)=\Psi_{gw}F_{3/2}(H)
$$

【来源：第 6 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $P_{asp}$ | 无量纲微凸体接触压力 | 第 6 页 |
| $\Psi_{gw}$ | 原文未给出文字定义 | 第 6 页 |
| $F_{3/2}(H)$ | 原文未给出文字定义（后文第 13 页给出有量纲 GW 积分式） | 第 6、13 页 |

**适用条件（原文陈述）**：微凸体压力不是输出头；第二步起由膜厚闭合。【第 6 页】

### 3.5 双层自适应加权：第一层（项与项之间）

$$
L=\sum_k w_k L_k^{1/3}
$$

【来源：第 7 页，原文未编号】

**符号定义**：$w_k$ 为第 $k$ 项损失的权重；$L_k$ 为第 $k$ 项损失。原文说明 $1/3$ 在训练中不变，$w_k$ 也不自动更新。【第 7 页】

**适用条件（原文陈述）**：作用是"把大损失压低、把小损失抬高"，让各项梯度能同时下降。【第 7 页】

### 3.6 双层自适应加权：第二层（雷诺残差配点之间）

$$
L_{pde,lip}=\frac{1}{N_{pde}}\sum_{i,j}\left(A_{ij}R_{lip}(X_i,Y_j)\right)^{2}
$$

【来源：第 7 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $A_{ij}$ | 逐点权重，初值全部为 1，并保持平均值为 1 | 第 7 页 |
| $N_{pde}$ | 配点数 | 第 7 页 |
| $R_{lip}$ | 雷诺方程残差（第 12 页给出定义） | 第 7、12 页 |

**适用条件（原文陈述）**

- 只对 $R_{lip}$ 乘逐点权重 $A_{ij}$；$L_{per}$、$L_P$、$L_\theta$、$L_{cav}$、$L_{def}$、$L_{tan}$、$L_{load}$、$L_{heat}$ 不加 $A_{ij}$。【第 7 页】
- 网络参数沿损失下降方向更新，$A_{ij}$ 沿相反方向更新；平均值固定为 1。【第 7 页】
- 每个输出头打开后分两段：先 Adam（学习率 $10^{-3}\to10^{-4}$，$A_{ij}=1$，$\varepsilon_{cav}$ 从 $10^{-1}$ 退火到 $10^{-3}$），再更新 $A_{ij}$ 并做短程 L-BFGS。【第 7 页】

### 3.7 外环停机条件（第 8 页表）

| 条件 | 第一步 | 第二步 | 第三步 |
|---|---|---|---|
| $\max\|R_{lip}\|/(6\xi\mu^{*})<10^{-3}$ | 用 | 用 | 用 |
| $\max\|\Psi(1-\theta)\|/\max\Psi<10^{-3}$ | 用 | 用 | 用 |
| $\|H^{(n+1)}-H^{(n)}\|_\infty<0.05$ | 用 | 不用 | 不用 |
| $\|\Psi^{(n+1)}-\Psi^{(n)}\|_\infty<0.05$ | 用 | 不用 | 不用 |
| $\|H-H_0-\Lambda I\Delta P\|_\infty<0.05$ | 不用 | 用 | 用 |
| 载荷积分相对偏差 $<10^{-2}$ | 用 | 用 | 用 |
| $\|\mu^{*(k+1)}-\mu^{*(k)}\|<10^{-3}$ | 热子环打开后用 | 用 | 不用 |
| 热平衡相对残差 $<10^{-2}$ | 不用 | 不用 | 用 |

【来源：第 8 页，表；原文未编号】

**符号定义**：$\xi$ 为轴承数（第 11 页定义）；$\mu^{*}$ 原文未给出文字定义；$\Lambda$ 原文未给出文字定义；其余同前。

**适用条件（原文陈述）**：停机条件不由加权代替；能否停仍看雷诺残差、空化互补、载荷积分，以及当前这一步该用的膜厚增量、柔度残差或热平衡。【第 7–8 页】

---

## 4. 固体力学（ANSYS，第 8–9 页）

原文未给出控制方程或离散公式，只给出建模与求解流程：

- 采用 ANSYS 2022 建立二维轴对称有限元模型，评估旋转轴与密封唇之间的静接触压力 $p_{sc}$。【第 8 页】
- 模拟前对密封组件施加 12 mm 过盈配合；随后分别在多介质侧和润滑油侧施加压力 $p_M$、$p_L$。【第 8 页】
- 密封唇材料为丁腈橡胶，力学行为采用 Yeoh 三阶超弹性本构模型描述。【第 8 页】
- 密封唇从自由状态到静态平衡经历三个阶段，全部由有限元完成，不含润滑效应（无流体动压、无摩擦剪切、无温升）。【第 8 页】
  - 状态 a（自由状态）：未变形、未接触，零压力零变形，是所有位移的参考状态。【第 8–9 页】
  - 状态 b（装配后）：装配过盈量使唇口产生宏观法向位移，出现初始接触压力。【第 9 页】
  - 状态 c（加载后）：施加工作压力后接触区变宽、接触压力显著增大，达到静力平衡；得到的 $p_{sc}(y)$ 是整个耦合模型的"载荷目标值"。【第 9 页】

**适用条件**：该步完全由有限元完成，不含任何润滑效应。【第 8 页】

---

## 5. 流体场（含空化的平均雷诺方程，第 9–13 页）

### 5.1 压力流量因子

$$
\gamma\le 1:\quad \varphi_x=1-Ce^{-rH}
$$

$$
\gamma>1:\quad \varphi_x=1+CH^{-r}
$$

$$
\varphi_y(H,\gamma)=\varphi_x\left(H,\frac{1}{\gamma}\right)
$$

【来源：第 9 页，原文未编号】

> 原文转录说明：两处括号内均印作"（横向纹理为主）"，即 $\gamma\le1$ 与 $\gamma>1$ 的说明文字相同。此与第 3 页 $\gamma$ 定义（$\gamma>1$ 为纵向纹理）不一致；此处照录原文，未改写。

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\varphi_x,\ \varphi_y$ | 压力流量因子 | 第 9 页 |
| $C,\ r$ | 拟合参数；按 $\gamma$ 与 $H$ 取值范围查表 1 | 第 9–10 页 |
| $\gamma$ | 纹理方向参数，见第 3 页 | 第 3、9 页 |
| $H$ | 无量纲膜厚 | 第 2 页 |

**适用条件（原文陈述）**：按 $\gamma$ 与 $H$ 的取值范围分段；表 1 给出参数。【第 9–10 页】

**表 1 不同 $H$ 下压力流量因子的参数（第 9–10 页）**

| $\gamma$ | $C$ | $r$ | 范围 |
|---|---|---|---|
| 1/9 | 1.48 | 0.42 | $H>1$ |
| 1/6 | 1.38 | 0.42 | $H>1$ |
| 1/3 | 1.18 | 0.42 | $H>0.75$ |
| 1 | 1.18 | 0.42 | $H>0.5$ |
| 3 | 0.225 | 1.5 | $H>0.5$ |
| 6 | 0.520 | 1.5 | $H>0.5$ |
| 9 | 0.870 | 1.5 | $H>0.5$ |

【来源：第 9–10 页，表 1；原文未编号】

### 5.2 剪切流量因子

$$
\varphi_{sc}=A_1H^{\delta_1}e^{-\delta_2H+\delta_3H^{2}}\qquad H\le 5
$$

$$
\varphi_{sc}=A_2e^{-0.25H}\qquad H>5
$$

$$
\varphi_s=V_{r1}\varphi_{sc}\left(\frac{h}{\sigma},\gamma_1\right)-V_{r2}\varphi_{sc}\left(\frac{h}{\sigma},\gamma_2\right)
$$

$$
V_{r1}=\left(\frac{\sigma_1}{\sigma}\right)^{2},\qquad
V_{r2}=\left(\frac{\sigma_2}{\sigma}\right)^{2}=1-V_{r1}
$$

> **本工况是单表面，不套两面合成**：轴视为光滑/刚体（$\sigma_1=0$），只有唇面粗糙（$\sigma_2=\sigma$）。He S1 直接使用单表面 $\varphi_{scx},\varphi_{scy}$，所以本工况直接取 $\varphi_{sc}(\text{lip})$，**不再乘** $V_{r1}-V_{r2}$ 的两面系数。旧代码 `sign=vr1−vr2=−1` 是把两面合成公式误用到单表面上，给 $\varphi_{sc}$ 多加了一个负号，导致 $\varphi_{scy}<0$、$Q<0$；该 `sign` 已移除（2026-12-02）。

【来源：第 10 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\varphi_{sc}$ | 单面剪切流量因子 | 第 10 页 |
| $\varphi_s$ | 剪切流量因子 | 第 10 页 |
| $A_1,\delta_1,\delta_2,\delta_3,A_2$ | 按 $\gamma$ 查表 2 的参数 | 第 10 页 |
| $V_{r1},V_{r2}$ | 两面粗糙度方差占比 | 第 10 页 |
| $\gamma_1,\gamma_2$ | 原文未单独给出文字定义（仅作为 $\varphi_{sc}$ 的第二变量出现） | 第 10 页 |

**表 2 不同 $H$（$H>0.5$）和 $\gamma$ 下剪切流量因子的参数（第 10 页）**

| $\gamma$ | $A_1$ | $\delta_1$ | $\delta_2$ | $\delta_3$ | $A_2$ |
|---|---|---|---|---|---|
| 1/9 | 2.046 | 1.12 | 0.78 | 0.03 | 1.856 |
| 1/6 | 1.962 | 1.08 | 0.77 | 0.03 | 1.754 |
| 1/3 | 1.858 | 1.01 | 0.76 | 0.03 | 1.561 |
| 1 | 1.899 | 0.98 | 0.92 | 0.05 | 1.126 |
| 3 | 1.560 | 0.85 | 1.13 | 0.08 | 0.556 |
| 6 | 1.290 | 0.62 | 1.09 | 0.08 | 0.388 |
| 9 | 1.01 | 0.54 | 1.07 | 0.08 | 0.295 |

【来源：第 10 页，表 2；原文未编号】

### 5.3 任意纹理角下的张量旋转

$$
\varphi_{xx}=\cos^{2}a\left(\varphi_x\right)_{a=0}+\sin^{2}a\left(\varphi_x\right)_{a=90}
$$

$$
\varphi_{xy}=\varphi_{yx}=\sin a\cos a\left[\left(\varphi_x\right)_{a=0}-\left(\varphi_x\right)_{a=90}\right]
$$

$$
\varphi_{yy}=\cos^{2}a\left(\varphi_y\right)_{a=0}+\sin^{2}a\left(\varphi_y\right)_{a=90}
$$

$$
\varphi_{cc}=\cos^{2}a\left(\varphi_c\right)_{a=0}+\sin^{2}a\left(\varphi_c\right)_{a=90}
$$

$$
\varphi_{scx}=\cos^{2}a\left(\varphi_{sc}\right)_{a=0}+\sin^{2}a\left(\varphi_{sc}\right)_{a=90}
$$

$$
\varphi_{scy}=\sin a\cos a\left[\left(\varphi_{sc}\right)_{a=90}-\left(\varphi_{sc}\right)_{a=0}\right]
$$

> **单面量，不做两面合成**：$\varphi_{sc}$、$(\varphi_{sc})_{a=0}$、$(\varphi_{sc})_{a=90}$ 都是**单表面**量。本工况轴光滑/刚体，只有唇面粗糙，因此直接使用唇面的 $\varphi_{sc}(\text{lip})$，不乘 §5.2 的 $V_{r1}/V_{r2}$。$a$ 是纹理主方向与 $+x$ 的夹角；$a=\pi/2$ 为初始轴向纹理。

> **与 He S2 的 Q 符号（2026-12-02 修正）**：He S2 的 $Q_y$ 是 **reverse pumping rate**，$q_Y=-H^3[\cdots]+6\xi\varphi_{scy}$。直接使用本式（正的单表面 $\varphi_{sc}$）时，$\kappa>0$（$a<90^\circ$）给出 $\varphi_{scy}>0$，$q_Y>0$、$Q>0$，与 He 一致。之前的负号来自误用两面合成 $\text{sign}=-1$，不是本式的问题；该错误已修正。

【来源：第 10 页，原文未编号】

**符号定义（原文给出的部分）**

- $\varphi_{xx},\varphi_{xy},\varphi_{yx},\varphi_{yy}$：压力流量因子。【第 10–11 页】
- $\varphi_{scx},\varphi_{scy}$：剪切流量因子（按单面计算）。【第 11 页】
- $\varphi_{cc}$：密度流量因子。【第 11 页】
- $a$：纹理主方向与周向滑动方向 $x$ 的夹角。【第 3 页】
- $\varphi_c$：原文未给出文字定义（仅作为密度流量因子 $\varphi_{cc}$ 的旋转基量出现）。【第 10 页】

**适用条件（原文陈述）**：利用二阶张量的坐标旋转公式，处理任意角度 $a$ 下的流量因子分量。【第 10 页】

### 5.4 空化模型（Payvar–Salant 的 $F\Phi$ 方法）

$$
\Psi=F\Phi=\frac{p_f-p_c}{\Delta p_{ref}}
$$

$$
\theta=\frac{\rho}{\rho_c}=1+(1-F)\Phi
$$

$$
F=\begin{cases}
1, & p_f>p_c,\ \theta=1\\
0, & p_f\le p_c,\ 0<\theta<1
\end{cases}
$$

【来源：第 11 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\Psi$ | 无量纲压力（$F\Phi$） | 第 11 页 |
| $p_f$ | 流体压力 | 第 11 页 |
| $p_c$ | 空化压力 | 第 11 页 |
| $\theta$ | 液体分数（液相体积占比） | 第 11 页 |
| $\rho$ | 气液两相混合物等效密度 | 第 11 页 |
| $\rho_c$ | 原文未给出文字定义（由 $\theta=\rho/\rho_c$ 反推为参考密度，但原文未明说） | 第 11 页 |
| $F$ | 空化状态标志（1 为完整液膜，0 为空化两相） | 第 11 页 |

**适用条件（原文陈述）**

- 当润滑油膜中的局部压力低于空化压力 $p_c$ 时，流体发生相变，形成气液两相混合物，等效密度降低；通过 Payvar–Salant 的 $F\Phi$ 方法处理空化效应。【第 11 页】
- 完整液膜区：$F=1$，$\Phi>0$，$(p_f-p_c)/\Delta p_{ref}=1\cdot\Phi$，此时 $\Phi$ 代表无量纲压力。【第 11 页】
- 空化两相区：$F=0$，$\Phi<0$，$(p_f-p_c)/\Delta p_{ref}=0\cdot\Phi\Rightarrow p_f=p_c$，空化区压力被强制等于空化压力；$\Phi$ 不再代表无量纲压力，$0<1+\Phi<1$ 代表液膜中液体占比。【第 11 页】

### 5.5 有量纲平均雷诺方程

$$
\begin{aligned}
&\frac{\partial}{\partial x}\left[\frac{\rho h^{3}}{12\mu}\left(\varphi_{xx}\frac{\partial\Psi}{\partial x}+\varphi_{xy}\frac{\partial\Psi}{\partial y}\right)\right]
+\frac{\partial}{\partial y}\left[\frac{\rho h^{3}}{12\mu}\left(\varphi_{yx}\frac{\partial\Psi}{\partial x}+\varphi_{yy}\frac{\partial\Psi}{\partial y}\right)\right]\\
&\quad=\frac{\rho U}{2\Delta p_{ref}}\frac{\partial}{\partial x}\left[\left(1+(1-F)\Phi\right)\left(\bar h_T-F\varphi_{cc}\right)\right]
+\frac{\rho U}{2\Delta p_{ref}}\sigma F\left(\frac{\partial\varphi_{scx}}{\partial x}+\frac{\partial\varphi_{scy}}{\partial y}\right)
\end{aligned}
$$

【来源：第 11 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\mu$ | 动力黏度 | 第 11 页 |
| $U$ | 轴表面线速度 | 第 2 页 |
| $\bar h_T$ | 平均膜厚（有量纲） | 第 11 页 |
| 其余 | 同前 | 第 2、10、11 页 |

**适用条件（原文陈述）**：控制方程为考虑所有角度的含空化平均雷诺方程。【第 9 页】

### 5.6 无量纲化定义

$$
X=\frac{x}{L_x},\quad Y=\frac{y}{L_y},\quad H=\frac{h}{\sigma},\quad
\bar H_T=\frac{\bar h_T}{\sigma},\quad
\xi=\frac{\mu UL_x}{\Delta p_{ref}\sigma^{2}}
$$

$$
\bar H_T=\frac{H}{2}+\frac{H}{2}\,\mathrm{erf}\left(\frac{H}{\sqrt{2}}\right)+\frac{1}{\sqrt{2\pi}}e^{-\frac{H^{2}}{2}}
$$

$$
K=\frac{L_x}{L_y},\quad
K_{xx}=\varphi_{xx}H^{3},\quad
K_{yy}=\varphi_{yy}H^{3},\quad
K_{xy}=\varphi_{xy}H^{3},\quad
K_{yx}=\varphi_{yx}H^{3}
$$

【来源：第 11 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\xi$ | 轴承数 | 第 11 页 |
| $K$ | 长宽比 $L_x/L_y$ | 第 11 页 |
| $K_{xx},K_{yy},K_{xy},K_{yx}$ | 含流量因子与无量纲膜厚的系数 | 第 11 页 |

**适用条件（原文陈述）**：对每个有量纲变量引入特征尺度，定义无量纲变量为"实际值除以特征尺度"。【第 11 页】

### 5.7 无量纲平均雷诺方程

$$
\begin{aligned}
&\frac{\partial}{\partial X}\left[\left(K_{xx}\frac{\partial\Psi}{\partial X}+K_{xy}K\frac{\partial\Psi}{\partial Y}\right)\right]
+\frac{\partial}{\partial Y}\left[\left(K_{yy}K^{2}\frac{\partial\Psi}{\partial Y}+K_{yx}K\frac{\partial\Psi}{\partial X}\right)\right]\\
&\quad=6\xi\frac{\partial}{\partial X}\left[\left(1+(1-F)\Phi\right)\left(\bar H_T-F\varphi_{cc}\right)\right]
+6\xi F\left(\frac{\partial\varphi_{scx}}{\partial X}+K\frac{\partial\varphi_{scy}}{\partial Y}\right)
\end{aligned}
$$

【来源：第 12 页，原文未编号】

**符号定义**：同上。【第 11–12 页】

**适用条件（原文陈述）**：与有量纲方程对应，经 5.6 节无量纲化得到。【第 11–12 页】

### 5.8 空化约束

$$
\begin{cases}
\Psi(X,Y)\ge 0\\
0\le\theta(X,Y)\le 1\\
\Psi(X,Y)\left[1-\theta(X,Y)\right]=0
\end{cases}
$$

【来源：第 12 页，原文未编号】

**符号定义**：同 5.4 节。【第 11–12 页】

**适用条件（原文陈述）**：JFO 空化条件。【第 13 页】

### 5.9 平均膜厚

$$
\bar H_T=\frac{H}{2}+\frac{H}{2}\,\mathrm{erf}\left(\frac{H}{\sqrt{2}}\right)+\frac{1}{\sqrt{2\pi}}e^{-\frac{H^{2}}{2}}
$$

【来源：第 12 页，原文未编号】

**符号定义**：$\bar H_T$ 为平均膜厚；$H$ 为无量纲膜厚。【第 12 页】

### 5.10 PDE 残差定义

$$
\begin{aligned}
R_{lip}(X_i,Y_i)&=\frac{\partial}{\partial X}\left[K_{xx}\frac{\partial\Psi}{\partial X}+K_{xy}K\frac{\partial\Psi}{\partial Y}\right]
+\frac{\partial}{\partial Y}\left[K_{yy}K^{2}\frac{\partial\Psi}{\partial Y}+K_{yx}K\frac{\partial\Psi}{\partial X}\right]\\
&\quad-6\xi\frac{\partial}{\partial X}\left[\left(1+(1-F)\Phi\right)\left(\bar H_T-F\varphi_{cc}\right)\right]
-6\xi F\left(\frac{\partial\varphi_{scx}}{\partial X}+K\frac{\partial\varphi_{scy}}{\partial Y}\right)
\end{aligned}
$$

【来源：第 12 页，原文未编号（"Rom2023 写法"）】

**符号定义**：$R_{lip}$ 为雷诺方程残差；其余同 5.7 节。【第 12 页】

### 5.11 PDE 损失函数

$$
L_{pde,lip}=\frac{1}{N_{pde}}\sum_{i=1}^{N_{pde}}\left[R_{lip}(X_i,Y_i)\right]^{2}
$$

【来源：第 12 页，原文未编号】

**符号定义**：$N_{pde}$ 为配点数。【第 12 页】

### 5.12 周向周期性边界损失

$$
\begin{aligned}
L_{per}&=\frac{1}{N_{per}}\sum_{i=1}^{N_{per}}\left[\Psi(1,Y_i)-\Psi(0,Y_i)\right]^{2}
+\frac{1}{N_{per}}\sum_{i=1}^{N_{per}}\left[\frac{\partial\Psi(1,Y_i)}{\partial X}-\frac{\partial\Psi(0,Y_i)}{\partial X}\right]^{2}\\
&\quad+\frac{1}{N_{per}}\sum_{i=1}^{N_{per}}\left[\theta(1,Y_i)-\theta(0,Y_i)\right]^{2}
\end{aligned}
$$

【来源：第 12 页，原文未编号】

**符号定义**：$N_{per}$ 为周向周期边界配点数。【第 12 页】

**适用条件（原文陈述）**：$X=0$ 与 $X=1$ 为同一条周期边界。【第 5 页】

### 5.13 两侧压力边界损失

$$
L_P=\left\{\frac{1}{N_{Y=0}}\sum_{i=1}^{N_{Y=0}}\left[\Psi(X_i,0)-\Phi_L\right]^{2}
+\frac{1}{N_{Y=1}}\sum_{i=1}^{N_{Y=1}}\left[\Psi(X_i,1)-\Phi_M\right]^{2}\right\}
$$

$$
L_\theta=\left\{\frac{1}{N_{Y=0}}\sum_{i=1}^{N_{Y=0}}\left[1-\theta(X_i,0)\right]^{2}
+\frac{1}{N_{Y=1}}\sum_{i=1}^{N_{Y=1}}\left[1-\theta(X_i,1)\right]^{2}\right\}
$$

【来源：第 13 页，原文未编号】

**符号定义**：$N_{Y=0}$、$N_{Y=1}$ 分别为 $Y=0$、$Y=1$ 边界上的配点数；$\Phi_L,\Phi_M$ 见第 3 页。【第 13 页】

### 5.14 空化约束损失（JFO/FB 函数残差）

$$
L_{cav}=\frac{1}{N_{pde}}\sum_{i=1}^{N_{pde}}\left[\sqrt{\Psi_i^{2}+\left(1-\theta_i\right)^{2}}-\Psi_i-\left(1-\theta_i\right)\right]^{2}
$$

【来源：第 13 页，原文未编号】

**符号定义**：原文注明"JFO 条件引入 FB 函数残差作为损失（引用文献 2023 HL-nets）"；其余符号同前。【第 13 页】

### 5.15 流体场总损失

$$
L_{total,lip}=L_{pde,lip}+L_{per}+L_P+L_\theta+L_{cav}
$$

【来源：第 13 页，原文未编号】

**符号定义**：各项同上。【第 13 页】

**适用条件（原文陈述）**：第一步 PINN 的五项流体损失即为此式。【第 4、13 页】

---

## 6. 接触力学（第 13 页）

### 6.1 综合粗糙度与等效接触模量

$$
\sigma=\sqrt{\sigma_1^{2}+\sigma_2^{2}},\qquad E^{*}=\frac{E_2}{1-\nu_2^{2}}
$$

【来源：第 13 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $E_2$ | 密封唇（较软材料）弹性模量 | 第 13 页 |
| $\nu_2$ | 密封唇泊松比 | 第 13 页 |
| $E^{*}$ | 等效接触模量 | 第 13 页 |

**适用条件（原文陈述）**：混合润滑状态下，润滑膜不能完全分隔旋转轴与密封唇表面，部分微凸体直接接触；界面法向载荷由流体动压 $p_f$ 和微凸体接触 $p_{asp}$ 共同承担；采用 GW 接触模型。【第 13 页】

### 6.2 有量纲微凸体接触压力（GW 模型）

$$
p_{asp}=\frac{4}{3}E^{*}\eta R_a^{\frac{1}{2}}\sigma^{\frac{3}{2}}\frac{1}{\sqrt{2\pi}}\int_{H}^{\infty}\left(Z-H\right)^{\frac{3}{2}}e^{-\frac{1}{2}Z^{2}}\,dZ
$$

【来源：第 13 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $p_{asp}$ | 粗凸体接触压力（有量纲） | 第 13 页 |
| $\eta$ | 微凸体峰面密度 | 第 13、37 页 |
| $R_a$ | 微凸体顶峰曲率半径 | 第 13、38 页 |
| $Z$ | 无量纲微凸体高度（积分变量） | 第 13 页 |
| $H$ | 无量纲膜厚 | 第 2 页 |

**适用条件（原文陈述）**：混合润滑状态；采用 GW 统计接触模型描述粗糙表面的微凸体接触行为。【第 13 页】

---

## 7. 变形（第 13–31 页）

### 7.1 接触模量与剪切模量

$$
E^{*}=\frac{E}{1-\nu^{2}},\qquad G=\frac{E}{2\left(1+\nu\right)}
$$

【来源：第 14 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $E$ | 橡胶杨氏模量 | 第 14 页 |
| $\nu$ | 橡胶泊松比 | 第 14 页 |
| $G$ | 剪切模量 | 第 14 页 |

**适用条件（原文陈述）**：法向计算采用接触模量 $E^{*}$，切向计算采用剪切模量 $G$；在钢轴近似刚性时成立。【第 13–14 页】

### 7.2 Boussinesq 集中力解

$$
w=\frac{1-\nu^{2}}{\pi E}\frac{F}{r}
$$

【来源：第 15 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $F$ | 施加在表面的法向集中力 | 第 15 页 |
| $r$ | 观测点与受力点之间的表面距离 | 第 15 页 |
| $w$ | 观测点的法向位移，以表面退入实体的方向为正 | 第 15 页 |

**适用条件（原文陈述）**：根据 Boussinesq 解，弹性半空间表面受到法向集中力时成立。【第 14–15 页】

### 7.3 分布压力离散为小面积力

$$
dA=d\xi\,d\eta
$$

$$
dF=p(\xi,\eta)\,d\xi\,d\eta
$$

$$
r=\sqrt{\left(x-\xi\right)^{2}+\left(y-\eta\right)^{2}}
$$

$$
dw=\frac{1-\nu^{2}}{\pi E}\frac{p(\xi,\eta)}{\sqrt{\left(x-\xi\right)^{2}+\left(y-\eta\right)^{2}}}\,d\xi\,d\eta
$$

【来源：第 15 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\xi,\eta$ | 载荷点坐标（$\xi$ 周向，$\eta$ 轴向） | 第 15 页 |
| $p(\xi,\eta)$ | 载荷点处的压力分布（油膜压力与微凸体接触压力之和） | 第 15 页 |
| $x,y$ | 观测点坐标 | 第 15 页 |

### 7.4 整个受载面的法向位移

$$
w(x,y)=\frac{1-\nu^{2}}{\pi E}\iint_A\frac{p(\xi,\eta)}{\sqrt{\left(x-\xi\right)^{2}+\left(y-\eta\right)^{2}}}\,d\xi\,d\eta
$$

【来源：第 15 页，原文未编号】

**符号定义**：$A$ 为受载区域。【第 15 页】

**适用条件（原文陈述）**：在线性弹性条件下，各小面积载荷产生的位移可以相加。【第 15 页】

### 7.5 周向压力相同的一维简化

$$
p(\xi,\eta)=p(\eta)
$$

$$
w(y)=\frac{1-\nu^{2}}{\pi E}\int_0^{L_y}p(\eta)\left[\int_{-B}^{B}\frac{d\xi}{\sqrt{\xi^{2}+\left(y-\eta\right)^{2}}}\right]d\eta
$$

【来源：第 16 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $B$ | 用于推导的直条带半长（周向受载范围 $[-B,B]$） | 第 16 页 |

**适用条件（原文陈述）**：二维轴对称模型，压力沿周向相同、沿轴向变化；当接触带宽度相比轴半径足够小时，将环形接触带局部近似为平直长条。【第 16 页】

### 7.6 周向积分与对数项

$$
a=\left|y-\eta\right|>0
$$

$$
I=\int_{-B}^{B}\frac{d\xi}{\sqrt{\xi^{2}+a^{2}}}
$$

$$
I=2\int_{0}^{B}\frac{d\xi}{\sqrt{\xi^{2}+a^{2}}}
$$

$$
\int\frac{d\xi}{\sqrt{\xi^{2}+a^{2}}}=\ln\left(\xi+\sqrt{\xi^{2}+a^{2}}\right)+C
$$

$$
I=2\left[\ln\left(\xi+\sqrt{\xi^{2}+a^{2}}\right)\right]_{0}^{B}
=2\ln\frac{B+\sqrt{B^{2}+a^{2}}}{a}
$$

【来源：第 16 页，原文未编号】

**符号定义**：$a$ 为观测点与载荷点在轴向上的距离；$I$ 为内层周向积分。【第 16 页】

### 7.7 长条近似

$$
\sqrt{B^{2}+a^{2}}\approx B
$$

$$
I\approx 2\ln\frac{2B}{a}=2\ln\frac{2B}{\left|y-\eta\right|}
$$

【来源：第 17 页，原文未编号】

**符号定义**：同上。【第 17 页】

**适用条件（原文陈述）**：对于足够长的条带，$B\gg a$。【第 17 页】

### 7.8 沿轴向积分

$$
w(y)\approx\frac{2\left(1-\nu^{2}\right)}{\pi E}\int_0^{L_y}p(\eta)\ln\frac{2B}{\left|y-\eta\right|}\,d\eta
$$

$$
\ln\frac{2B}{\left|y-\eta\right|}=\ln\frac{2B}{\ell_0}-\ln\frac{\left|y-\eta\right|}{\ell_0}
$$

$$
w(y)\approx-\frac{2\left(1-\nu^{2}\right)}{\pi E}\int_0^{L_y}p(\eta)\ln\frac{\left|y-\eta\right|}{\ell_0}\,d\eta
+\frac{2\left(1-\nu^{2}\right)}{\pi E}\ln\frac{2B}{\ell_0}\int_0^{L_y}p(\eta)\,d\eta
$$

$$
w(y)\approx-\frac{2\left(1-\nu^{2}\right)}{\pi E}\int_0^{L_y}p(s)\ln\frac{\left|y-s\right|}{\ell_0}\,ds+C_n
$$

【来源：第 17 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\ell_0$ | 使对数无量纲的参考长度（$\ell_0>0$） | 第 17 页 |
| $s$ | 载荷位置（原积分变量 $\eta$ 改写为 $s$） | 第 17 页 |
| $C_n$ | 与观测位置 $y$ 无关的均匀位移项 | 第 17 页 |

**适用条件（原文陈述）**：上式第二项与观测位置 $y$ 无关，是有限长直条带近似中分离出的均匀位移项。【第 17 页】

### 7.9 有限长条带的常数项

$$
C_n^{(B)}=\frac{2\left(1-\nu^{2}\right)}{\pi E}\ln\frac{2B}{\ell_0}\int_0^{L_y}p(s)\,ds
$$

【来源：第 17 页，原文未编号】

**符号定义**：$C_n^{(B)}$ 只描述前述有限条带近似；采用无限长条带时，一般以 $C_n$ 表示由位移基准或有限结构支承条件确定的均匀位移项。【第 17 页】

**适用条件（原文陈述）**：非零总线载荷下，不能令条带长度无限大后仍用有限的无穷远绝对位移确定该常数。【第 17 页】

### 7.10 用等效弹性模量表示

$$
E^{*}=\frac{E}{1-\nu^{2}}
$$

$$
\frac{1}{E^{*}}=\frac{1-\nu_1^{2}}{E_1}+\frac{1-\nu_2^{2}}{E_2}
$$

$$
w(y)=-\frac{2}{\pi E^{*}}\int_0^{L_y}p(s)\ln\frac{\left|y-s\right|}{\ell_0}\,ds+C_n
$$

【来源：第 18 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $E_1,E_2$ | 两接触体的弹性模量 | 第 18 页 |
| $\nu_1,\nu_2$ | 两接触体的泊松比 | 第 18 页 |

**适用条件（原文陈述）**：两个接触体都发生弹性变形时，接触模量由两体柔度之和确定；当钢轴近似刚性时，退化为橡胶单体的表达式。【第 17–18 页】

### 7.11 法向变形公式（运行压力与静态压力之差）

$$
\Delta p(s)=p_f(s)+p_{asp}(s)-p_{sc}(s)
$$

$$
\Delta w_n(y)=-\frac{2}{\pi E^{*}}\int_0^{L_y}\Delta p(s)\ln\frac{\left|y-s\right|}{\ell_0}\,ds+\Delta C_n
$$

【来源：第 18 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\Delta p(s)$ | 运行压力与静态压力之差 | 第 18 页 |
| $\Delta w_n(y)$ | 附加法向位移 | 第 18 页 |
| $\Delta C_n$ | 运行状态相对于静止状态的位移常数变化 | 第 18 页 |

**适用条件（原文陈述）**：若初始几何确实取自静态装配后的表面，且静态与运行状态采用同一增量柔度算子，则附加法向位移可由运行压力与静态压力之差计算；扣除 $p_{sc}$ 才能解释为避免重复计入静态变形。【第 18 页】

### 7.12 本文采用的局部压力平衡与压力残差

$$
p_f(y)+p_{asp}(y)\approx p_{sc}(y)
$$

$$
\Delta p^{(n)}(y)=p_f^{(n)}(y)+p_{asp}^{(n)}(y)-p_{sc}(y)
$$

【来源：第 18 页，原文未编号】

**符号定义**：$\Delta p^{(n)}(y)$ 为第 $n$ 次迭代的压力残差。【第 18 页】

**适用条件（原文陈述）**：以静态接触压力曲线作为目标压力分布，采用局部压力平衡近似；逐点满足压力之和等于静态压力是模型近似，比仅要求总载荷相等更强，不能仅由弹性半空间理论推出。【第 18–19 页】

### 7.13 膜厚修正关系

$$
\ell_0=L_y
$$

$$
\Delta h^{(n)}(y)=-\frac{2}{\pi E^{*}}\int_0^{L_y}\Delta p^{(n)}(s)\ln\frac{\left|y-s\right|}{L_y}\,ds
$$

$$
\Delta H^{(n)}(y)=-\frac{2}{\sigma\pi E^{*}}\int_0^{L_y}\Delta p^{(n)}(s)\ln\frac{\left|y-s\right|}{L_y}\,ds
$$

【来源：第 18–19 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\Delta h^{(n)}(y)$ | 本轮准备施加的膜厚修正量（有量纲） | 第 19 页 |
| $\Delta H^{(n)}(y)$ | 无量纲膜厚修正量 | 第 19 页 |

**适用条件（原文陈述）**：在这一数值修正关系中不另加均匀位移项；该修正量不能直接等同于实际结构相对于静态装配状态的总附加位移。【第 18–19 页】

### 7.14 初始膜厚曲线的确定

$$
p_f^{(0)}(y)=p_a+\left(p_b-p_a\right)\frac{y}{L_y}
$$

$$
p_{asp}^{(0)}(y)=\max\left[p_{sc}(y)-p_f^{(0)}(y),\ p_{min}\right]
$$

$$
p_{asp}^{(0)}(y)\rightarrow h_0(y)
$$

$$
p_{min}=\frac{p_a}{10000}
$$

【来源：第 19 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $p_f^{(0)}(y)$ | 线性初始流体压力 | 第 19 页 |
| $p_{asp}^{(0)}(y)$ | 初始微凸体接触压力 | 第 19 页 |
| $p_b$ | **原文未找到定义**（原文仅写"两侧边界压力"，未说明 $p_b$ 对应哪一侧） | 第 19 页 |
| $p_{min}$ | 避免对数反算遇到零或负值的数值下限 | 第 19 页 |
| $h_0(y)$ | 初始膜厚曲线 | 第 19 页 |

**适用条件（原文陈述）**：先利用两侧边界压力构造线性初始流体压力，再将剩余压力分配给微凸体接触，随后利用 GW 接触关系逐点反算 $h_0(y)$。【第 19 页】

### 7.15 子区间对观察节点的贡献

$$
\Delta h_j^{(e)}=-\frac{2}{\pi E^{*}}\int_a^c\Delta p(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

$$
\Delta h_j^{(e)}=-\frac{2}{\pi E^{*}}\int_a^c\left[N_a(s)\Delta p_a+N_b(s)\Delta p_b+N_c(s)\Delta p_c\right]\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

$$
\begin{aligned}
\Delta h_j^{(e)}&=\left[-\frac{2}{\pi E^{*}}\int_a^c N_a(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds\right]\Delta p_a
+\left[-\frac{2}{\pi E^{*}}\int_a^c N_b(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds\right]\Delta p_b\\
&\quad+\left[-\frac{2}{\pi E^{*}}\int_a^c N_c(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds\right]\Delta p_c
\end{aligned}
$$

$$
I_{ja}^{(e)}=-\frac{2}{\pi E^{*}}\int_a^c N_a(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

$$
I_{jb}^{(e)}=-\frac{2}{\pi E^{*}}\int_a^c N_b(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

$$
I_{jc}^{(e)}=-\frac{2}{\pi E^{*}}\int_a^c N_c(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

$$
\Delta h_j^{(e)}=I_{ja}^{(e)}\Delta p_a+I_{jb}^{(e)}\Delta p_b+I_{jc}^{(e)}\Delta p_c
$$

【来源：第 20 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $y_j$ | 观察节点；固定不动，可在子区间内或外 | 第 20 页 |
| $s$ | 载荷位置，从 $a$ 移动到 $c$ | 第 20 页 |
| $a,b,c$ | 子区间的三个节点 | 第 20 页 |
| $N_a,N_b,N_c$ | 二次插值形函数 | 第 20 页 |
| $\Delta p_a,\Delta p_b,\Delta p_c$ | 三个节点的压力残差 | 第 20 页 |

### 7.16 局部柔度系数的解析积分

$$
I_{ja}^{(e)}=-\frac{2}{\pi E^{*}}\int_a^c N_a(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
=-\frac{2}{\pi E^{*}}\frac{1}{(a-b)(a-c)}\int_a^c(s-b)(s-c)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

【来源：第 21 页，原文未编号】

$$
t=s-y_j,\quad s=t+y_j,\quad ds=dt,\quad \left|y_j-s\right|=\left|t\right|
$$

$$
I_{ja}^{(e)}=-\frac{2}{\pi E^{*}}\frac{1}{(a-b)(a-c)}\int_{a-y_j}^{c-y_j}\left[t^{2}+\left(2y_j-b-c\right)t+\left(y_j-b\right)\left(y_j-c\right)\right]\ln\frac{\left|t\right|}{L_y}\,dt
$$

【来源：第 21 页，原文未编号】

**分部积分公式**

$$
u=\ln\frac{\left|t\right|}{L_y},\quad dv=t^{n}dt,\quad du=\frac{1}{t}dt,\quad v=\frac{t^{n+1}}{n+1},\quad \int u\,dv=uv-\int v\,du
$$

$$
\int t^{n}\ln\frac{\left|t\right|}{L_y}\,dt
=\frac{t^{n+1}}{n+1}\ln\frac{\left|t\right|}{L_y}-\frac{1}{n+1}\int t^{n}\,dt
=\frac{t^{n+1}}{n+1}\left[\ln\frac{\left|t\right|}{L_y}-\frac{1}{n+1}\right]+C
$$

【来源：第 21 页，原文未编号】

**三个原函数**

$$
G_0(t)=t\left[\ln\frac{\left|t\right|}{L_y}-1\right]
$$

$$
G_1(t)=\frac{t^{2}}{2}\left[\ln\frac{\left|t\right|}{L_y}-\frac{1}{2}\right]
$$

$$
G_2(t)=\frac{t^{3}}{3}\left[\ln\frac{\left|t\right|}{L_y}-\frac{1}{3}\right]
$$

【来源：第 21 页，原文未编号】

**定积分定义的 $T_n$**

$$
T_n=\int_{a-y_j}^{c-y_j}t^{n}\ln\frac{\left|t\right|}{L_y}\,dt
$$

$$
T_0=G_0(c-y_j)-G_0(a-y_j)
$$

$$
T_1=G_1(c-y_j)-G_1(a-y_j)
$$

$$
T_2=G_2(c-y_j)-G_2(a-y_j)
$$

【来源：第 21–22 页，原文未编号】

**三个局部柔度系数**

$$
I_{ja}^{(e)}=-\frac{2}{\pi E^{*}}\frac{T_2+\left(2y_j-b-c\right)T_1+\left(y_j-b\right)\left(y_j-c\right)T_0}{(a-b)(a-c)}
$$

$$
I_{jb}^{(e)}=-\frac{2}{\pi E^{*}}\frac{T_2+\left(2y_j-a-c\right)T_1+\left(y_j-a\right)\left(y_j-c\right)T_0}{(b-a)(b-c)}
$$

$$
I_{jc}^{(e)}=-\frac{2}{\pi E^{*}}\frac{T_2+\left(2y_j-a-b\right)T_1+\left(y_j-a\right)\left(y_j-b\right)T_0}{(c-a)(c-b)}
$$

【来源：第 22 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $G_n(t)$ | 三个原函数（$n=0,1,2$） | 第 21 页 |
| $T_n$ | 定积分值（$n=0,1,2$） | 第 21–22 页 |
| $I_{ja}^{(e)},I_{jb}^{(e)},I_{jc}^{(e)}$ | 子区间 $e$ 对观察节点 $j$ 的局部柔度系数 | 第 20–22 页 |

**适用条件（原文陈述）**：只需输入节点坐标、$L_y$ 和 $E^{*}$ 便可计算，不需要先知道压力残差或油膜厚度。【第 22 页】

### 7.17 对数奇异性与连续延拓

$$
\lim_{t\to0}t\ln\left|t\right|=0,\qquad
\lim_{t\to0}t^{2}\ln\left|t\right|=0,\qquad
\lim_{t\to0}t^{3}\ln\left|t\right|=0
$$

$$
G_0(0)=G_1(0)=G_2(0)=0
$$

【来源：第 23 页，原文未编号】

**符号定义**：同上。【第 23 页】

**适用条件（原文陈述）**：在计算原函数时采用连续延拓；程序中遇到 $t=0$ 直接返回极限值，不要直接计算 $\log(0)$。原文强调：原函数在零点取零，不代表柔度矩阵的对角元素 $I_{jj}$ 为零。【第 23 页】

### 7.18 完整柔度矩阵组装

$$
\Delta h_j=\sum_{e=1}^{N_e}\Delta h_j^{(e)}
$$

$$
\Delta h_j=\sum_{k=1}^{N}I_{jk}\Delta p_k,\qquad j=1,2,\ldots,N
$$

$$
\begin{bmatrix}
\Delta h_1\\ \Delta h_2\\ \vdots\\ \Delta h_N
\end{bmatrix}
=
\begin{bmatrix}
I_{11}&I_{12}&\cdots&I_{1N}\\
I_{21}&I_{21}&\cdots&I_{2N}\\
\vdots&\vdots&\ddots&\vdots\\
I_{N1}&I_{N2}&\cdots&I_{NN}
\end{bmatrix}
\begin{bmatrix}
\Delta p_1\\ \Delta p_2\\ \vdots\\ \Delta p_N
\end{bmatrix}
$$

$$
\Delta\boldsymbol{h}=\boldsymbol{I}\,\Delta\boldsymbol{p}
$$

【来源：第 23–24 页，原文未编号】

> 转录说明：原矩阵第二行第二列印作 $I_{21}$（原文如此），此处按原文逐字转录，未改成 $I_{22}$。

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $N_e$ | 子区间数 | 第 23 页 |
| $N$ | 轴向节点数 | 第 23–24 页 |
| $I_{jk}$ | 柔度矩阵元素：第 $k$ 个节点单位压力残差按所选插值函数分布后，对第 $j$ 个节点产生的修正量 | 第 24 页 |
| $\boldsymbol{I}$ | 本文定义的柔度矩阵 | 第 24 页 |

**适用条件（原文陈述）**：第 $j$ 行用于计算第 $j$ 个观察节点的膜厚修正量；第 $k$ 列表示第 $k$ 个节点压力残差对各观察节点的影响。【第 24 页】

### 7.19 偶数节点的末段处理

$$
\Delta h_j^{(end)}=-\frac{2}{\pi E^{*}}\int_b^c\Delta p(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

$$
\hat T_n=G_n(c-y_j)-G_n(b-y_j),\qquad n=0,1,2
$$

$$
\hat I_{ja}=-\frac{2}{\pi E^{*}}\frac{\hat T_2+\left(2y_j-b-c\right)\hat T_1+\left(y_j-b\right)\left(y_j-c\right)\hat T_0}{(a-b)(a-c)}
$$

$$
\hat I_{jb}=-\frac{2}{\pi E^{*}}\frac{\hat T_2+\left(2y_j-a-c\right)\hat T_1+\left(y_j-a\right)\left(y_j-c\right)\hat T_0}{(b-a)(b-c)}
$$

$$
\hat I_{jc}=-\frac{2}{\pi E^{*}}\frac{\hat T_2+\left(2y_j-a-b\right)\hat T_1+\left(y_j-a\right)\left(y_j-b\right)\hat T_0}{(c-a)(c-b)}
$$

【来源：第 25 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\hat T_n$ | 末段区间 $[b,c]$ 上的定积分值 | 第 25 页 |
| $\hat I_{ja},\hat I_{jb},\hat I_{jc}$ | 末段三个节点对应的柔度系数 | 第 25 页 |

**适用条件（原文陈述）**：对于偶数 $N\ge4$，先组成 $(N-2)/2$ 个完整三节点子区间，覆盖 $[y_1,y_{N-1}]$，剩余最后一个间隔 $[y_{N-1},y_N]$ 单独积分；节点 $a$ 虽在末段区间左侧，仍可提供确定抛物线的信息，这不代表再次对 $[a,b]$ 内载荷积分。$N=2$ 时只能采用两节点线性插值。【第 24–25 页】

### 7.20 法向膜厚修正与收敛判断

$$
\Delta p_k^{(n)}=p_{f,k}^{(n)}+p_{asp,k}^{(n)}-p_{sc,k}
$$

$$
\Delta h_j^{(n)}=\sum_{k=1}^{N}I_{jk}\Delta p_k^{(n)}
$$

$$
h_j^{(n+1)}=h_j^{(n)}+\omega_h\Delta h_j^{(n)},\qquad 0<\omega_h\le1
$$

$$
H_j^{(n+1)}=H_j^{(n)}+\frac{\omega_h}{\sigma}\sum_{k=1}^{N}I_{jk}\Delta p_k^{(n)}
$$

【来源：第 25–26 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\omega_h$ | 膜厚欠松弛系数 | 第 25 页 |
| $p_{ref}$ | 压力参考值（用于收敛判据） | 第 26 页 |

**收敛判据**

$$
\varepsilon_p=\frac{\max_j\left|\Delta p_j^{(n)}\right|}{p_{ref}},\qquad p_{ref}>0
$$

$$
\varepsilon_h=\max_j\frac{\left|h_j^{(n+1)}-h_j^{(n)}\right|}{\sigma}
$$

【来源：第 26 页，原文未编号】

**适用条件（原文陈述）**

- 该式是本文选择的残差迭代规则，不能仅由半空间公式保证收敛；每轮更新膜厚后都要重新求解雷诺方程、GW 压力及切向载荷，不能重复使用同一残差。【第 26 页】
- 同时检查压力残差和膜厚变化是否低于给定容差，并核查雷诺方程残差及空化模型的质量守恒；欠松弛系数很小时，膜厚变化小并不代表压力已平衡。【第 26 页】

### 7.21 切向变形：载荷与流体剪切应力

$$
U_{rel}=U_s-U_l,\qquad q_x=\tau_{f,lip}+\tau_{asp,lip}
$$

$$
\tau_{f,lip}=\frac{\mu U_{rel}}{h}\left(\varphi_f-\varphi_{fss}\right)+\frac{h}{2}\varphi_{fpp}\frac{\partial p_f}{\partial x}
$$

【来源：第 26 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $U_s$ | 轴表面速度 | 第 26 页 |
| $U_l$ | 唇口速度；唇口静止时 $U_l=0$ | 第 26 页 |
| $U_{rel}$ | 轴与唇口的相对滑动速度 | 第 26 页 |
| $q_x$ | 作用在唇口上的总切向牵引 | 第 26 页 |
| $\tau_{f,lip}$ | 作用在唇口上的流体剪切应力 | 第 26 页 |
| $\tau_{asp,lip}$ | 微凸体摩擦应力 | 第 26–27 页 |
| $\varphi_f,\varphi_{fss},\varphi_{fpp}$ | 前文定义的剪切应力修正因子 | 第 27 页 |

**适用条件（原文陈述）**：采用唇口侧的壁面约定；若 $p_f$ 只随轴向 $y$ 变化，则周向压力梯度 $\partial p_f/\partial x=0$。【第 27 页】

> **方向约定（本工况，2026-12-01 核对）**：固定周向 $+x$ 为轴表面运动方向，$U_s=+3$ m/s、$U_l=0$、$U_{rel}=U_s>0$；$q_x=\tau_{f,lip}+\tau_{asp,lip}$ 是**作用在唇口上的牵引**，沿 $+x$，不是轴受到的反作用（$-x$）。$\tau_{asp,lip}=\mu_c p_{asp}\,\mathrm{sgn}(U_{rel})$，$U_{rel}>0$ 时为正；代码 `asperity_traction=friction*max(p_asp,0)` 只实现了正转分支。反平面剪切的**基础核**是 $-1/(\pi G)$（不是法向的 $2/(\pi E^{*})$）；代码 `log_influence` 用这个基核，`tangential_matrix` 再乘 `tangential_scale=2.47` 对齐 He S7 的 $\pi/E^{*}$——2.47 已确认保留（2026-12-01）。

> **符号已与 He 对齐（2026-12-01）**：$\varphi_{fpp}$ 项统一为 $+\frac{h}{2}\varphi_{fpp}\partial p_f/\partial x$，与 He 补充材料 S3 和代码 `lip_traction` 一致；原式印作减号，按 He 的约定更正。

### 7.22 微凸体摩擦应力

$$
\tau_{asp,lip}=\mu_c p_{asp}\,\mathrm{sgn}\left(U_{rel}\right)
$$

【来源：第 27 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\mu_c$ | 接触摩擦系数（$\mu_c\ge0$） | 第 27 页 |
| $p_{asp}$ | 微凸体接触压力（$p_{asp}\ge0$） | 第 27 页 |

**适用条件（原文陈述）**：无黏着、完全滑动的库仑接触近似；正转时该项为正，反转时为负；$U_{rel}=0$ 时若研究静摩擦或黏着，应另用相应接触规律。【第 27 页】

### 7.23 反平面剪切的材料关系与平衡方程

$$
G=\frac{E}{2\left(1+\nu\right)},\qquad
\tau_{xy}=G\frac{\partial u_t}{\partial y},\qquad
\tau_{x\zeta}=G\frac{\partial u_t}{\partial\zeta}
$$

$$
\frac{\partial^{2}u_t}{\partial y^{2}}+\frac{\partial^{2}u_t}{\partial\zeta^{2}}=0
$$

$$
-G\frac{\partial u_t}{\partial\zeta}\left(y,0\right)=q_x(y)
$$

【来源：第 27 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $u_t$ | 周向位移，仅随 $y$（及 $\zeta$）变化 | 第 27 页 |
| $\zeta$ | 指向橡胶内部的坐标（$\zeta\ge0$） | 第 27 页 |
| $q_x(y)$ | 表面切向牵引 | 第 27 页 |

**适用条件（原文陈述）**：位移只有周向分量 $u_t(y,\zeta)$ 且不随 $x$ 变化，这类问题称为反平面剪切；边界式中的负号来自表面外法线指向 $-\zeta$。【第 27 页】

### 7.24 集中线载荷解

$$
\pi r\tau_{rx}=-Q_x,\qquad \tau_{rx}=-\frac{Q_x}{\pi r}
$$

$$
\frac{du_t}{dr}=\frac{\tau_{rx}}{G}=-\frac{Q_x}{\pi G r}
$$

$$
u_t(r)=-\frac{Q_x}{\pi G}\ln\frac{r}{\ell_t}+C_t
$$

【来源：第 27–28 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $Q_x$ | 沿周向单位长度的切向集中力（N/m），沿 $+x$ 作用 | 第 27 页 |
| $r$ | 距受力线的距离 | 第 27 页 |
| $\ell_t$ | 正参考长度，使对数无量纲 | 第 28 页 |
| $C_t$ | 均匀周向位移常数 | 第 28 页 |

### 7.25 切向位移积分

$$
u_t(y)=-\frac{1}{\pi G}\int_0^{L_y}q_x(s)\ln\frac{\left|y-s\right|}{\ell_t}\,ds+C_t
$$

$$
\ell_t=L_y,\qquad C_t=0
$$

$$
u_t(y)=-\frac{1}{\pi G}\int_0^{L_y}q_x(s)\ln\frac{\left|y-s\right|}{L_y}\,ds
$$

【来源：第 28 页，原文未编号】

**符号定义**：$q_x(s)$ 为轴向位置 $s$ 处的切向牵引；$s$ 为积分变量。【第 28 页】

**适用条件（原文陈述）**

- 反平面切向公式的系数是 $-1/(\pi G)$，不能只把法向公式中的压力换成剪应力而保持系数不变。【第 28 页】
- 本文在固定计算区内取 $\ell_t=L_y$，并将 $C_t=0$ 作为计算位移的基准约定；该约定不等于某个端点被固定，也不提供实际支承结构的绝对周向位移。【第 28 页】

### 7.26 切向柔度矩阵

$$
q_x(s)\approx N_a(s)q_a+N_b(s)q_b+N_c(s)q_c
$$

$$
I_{ja}^{t,(e)}=-\frac{1}{\pi G}\int_a^c N_a(s)\ln\frac{\left|y_j-s\right|}{L_y}\,ds
$$

$$
I_{ja}^{t,(e)}=-\frac{1}{\pi G}\frac{T_2+\left(2y_j-b-c\right)T_1+\left(y_j-b\right)\left(y_j-c\right)T_0}{(a-b)(a-c)}
$$

$$
I_{jb}^{t,(e)}=-\frac{1}{\pi G}\frac{T_2+\left(2y_j-a-c\right)T_1+\left(y_j-a\right)\left(y_j-c\right)T_0}{(b-a)(b-c)}
$$

$$
I_{jc}^{t,(e)}=-\frac{1}{\pi G}\frac{T_2+\left(2y_j-a-b\right)T_1+\left(y_j-a\right)\left(y_j-b\right)T_0}{(c-a)(c-b)}
$$

【来源：第 28–29 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $I_{ja}^{t,(e)},I_{jb}^{t,(e)},I_{jc}^{t,(e)}$ | 切向局部柔度系数 | 第 28–29 页 |
| $T_0,T_1,T_2$ | 仍按法向部分计算 | 第 28 页 |

**适用条件（原文陈述）**：奇数 $N$ 按完整子区间组装；偶数 $N$ 采用第 16）条的末段处理，三个节点不变、积分下限改为 $b$，并用末段 $\hat T$ 替换 $T$。【第 29 页】

### 7.27 切向位移组装与矩阵关系

$$
u_{t,j}=\sum_{k=1}^{N}I_{jk}^{t}q_{x,k}
$$

$$
I_{jk}^{t}=\frac{E^{*}}{2G}I_{jk}=\frac{1}{1-\nu}I_{jk}
$$

【来源：第 29 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $I^{t}$ | 切向柔度矩阵 | 第 29 页 |
| $q_{x,k}$ | 第 $k$ 个节点的切向牵引 | 第 29 页 |

**适用条件（原文陈述）**：最后一个等号仅适用于钢轴刚性、橡胶单体 $E^{*}=E/(1-\nu^{2})$ 且 $G=E/[2(1+\nu)]$ 的假设；该比例比较的是单位应力下的柔度，不能据此说实际切向位移必为法向位移的两倍。【第 29 页】

### 7.28 切向位移的迭代更新

$$
\hat u_{t,j}^{(n)}=\sum_{k=1}^{N}I_{jk}^{t}q_{x,k}^{(n)}
$$

$$
u_{t,j}^{(n+1)}=\left(1-\omega_t\right)u_{t,j}^{(n)}+\omega_t\hat u_{t,j}^{(n)}
$$

【来源：第 29 页，原文未编号】

**符号定义**：$\omega_t$ 为切向位移欠松弛系数。【第 29 页】

**适用条件（原文陈述）**：不能使用"旧切向位移再加 $I^{t}$ 乘当前总剪应力"的累计方式，否则同一载荷会被重复累加；数值迭代次数不是物理时间。【第 29 页】

### 7.29 纹理反馈：无量纲剪切量

$$
\kappa(y)=\frac{du_t}{dy}
$$

$$
\kappa_j\approx\frac{u_{t,j+1}-u_{t,j-1}}{2\Delta y},\qquad 2\le j\le N-1
$$

$$
\kappa_1\approx\frac{u_{t,2}-u_{t,1}}{\Delta y},\qquad
\kappa_N\approx\frac{u_{t,N}-u_{t,N-1}}{\Delta y}
$$

【来源：第 30 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\kappa$ | 无量纲剪切量（位移梯度） | 第 30 页 |
| $\Delta y$ | 等间距网格间距，$\Delta y=L_y/(N-1)$ | 第 30 页 |

**适用条件（原文陈述）**：以上差分用于等间距网格；两端采用一阶单边差分；非等间距网格须使用相应差分公式。位移和坐标均使用米，因此 $\kappa$ 无量纲。【第 30 页】

### 7.30 纹理角度演化

$$
\theta=\mathrm{atan2}\left(\sin\theta_0,\ \cos\theta_0+\kappa\sin\theta_0\right)
$$

$$
\theta_0=\frac{\pi}{2}\ \Rightarrow\ \theta=\frac{\pi}{2}-\arctan\kappa\ (\mathrm{mod}\ \pi)
$$

$$
F_s=\begin{bmatrix}1&\kappa\\0&1\end{bmatrix},\qquad S=F_sS_0F_s^{T}
$$

【来源：第 30 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\theta_0$ | 初始材料线与 $+x$ 的夹角 | 第 30 页 |
| $\theta$ | 变形后的局部纹理角 | 第 30 页 |
| $F_s$ | 局部仿射形貌映射矩阵 | 第 30 页 |
| $S_0$ | 初始相关长度平方矩阵 | 第 30 页 |
| $S$ | 剪切后的矩阵 | 第 30 页 |

**适用条件（原文陈述）**：忽略轴向面内位移时，局部表面映射为 $x'=x+u_t(y)$、$y'=y$；现有程序采用 $\theta_0-\arctan\kappa$ 的形式，在初始纹理沿轴向、角度按材料线方向定义时可与上式一致，它不是任意初始角度都成立的通用式。该映射是形貌输运假设，并不自动计算微凸体压平、峰顶曲率或高度变化。【第 30–31 页】

> **纹理角 vs 流量因子角（已确认，2026-12-01）**：$\theta=\theta_0-\arctan\kappa$（$\theta_0=\pi/2$）是**材料线**的几何角，负号来自恒等式 $\mathrm{atan2}(1,\kappa)=\pi/2-\arctan\kappa$，不是人为符号。流量因子不使用材料线角，而使用相关椭圆 $S=F_sS_0F_s^{T}$ 的主轴：
> $$\theta_e=\frac12\mathrm{atan2}\left(2S_{xy},\,S_{xx}-S_{yy}\right),\qquad \gamma_e=\sqrt{\lambda_{\min}/\lambda_{\max}}.$$
> 代码 `physics.py:161-181` 计算 $\theta_e,\gamma_e$，`pinn.py:453-456` 用它们调用 `rotate_flow`；材料线角只用于由 $\kappa$ 反解纹理几何。此前“用材料线角还是椭圆角”的待核项以此为准。

### 7.31 切向收敛判据

$$
\varepsilon_\kappa=\max_j\left|\kappa_j^{(n+1)}-\kappa_j^{(n)}\right|
$$

【来源：第 31 页，原文未编号】

**符号定义**：$\kappa_j^{(n)}$ 为第 $n$ 轮第 $j$ 个节点的剪切量。【第 31 页】

**适用条件（原文陈述）**：除法向压力残差、膜厚变化和流体质量守恒外，还应检查 $\kappa$ 及实际用于流量因子的角度、纵横比是否收敛；仅角度不变不能保证纵横比或膜厚已收敛。【第 31 页】

---

## 8. 热力学分析（第 31–34 页）

### 8.1 局部摩擦生热

$$
q_f''=\left|\tau_fU_{rel}\right|
$$

$$
q_{asp}''=\left|\tau_{asp}U_{rel}\right|
$$

$$
q_{gen}''=\left|\tau_fU_{rel}\right|+\left|\tau_{asp}U_{rel}\right|
$$

$$
\tau_{asp}=\mu_cp_{asp}
$$

【来源：第 32 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $q_f''$ | 润滑膜黏性剪切产生的单位面积热流密度 | 第 32 页 |
| $q_{asp}''$ | 微凸体接触摩擦产生的单位面积热流密度 | 第 32 页 |
| $q_{gen}''$ | 密封界面的单位面积总摩擦生热率 | 第 32 页 |
| $\mu_c$ | 微凸体接触摩擦系数 | 第 32 页 |
| $p_{asp}$ | 微凸体接触压力 | 第 32 页 |

**适用条件（原文陈述）**：机械摩擦功率等于切向力与相对滑动速度之积；微凸体法向压力本身并不直接产生热量，而是通过摩擦剪切应力产生摩擦功。【第 32 页】

### 8.2 整个密封接触区域的摩擦生热

$$
\dot Q=2\pi R\int_0^{L_y}\left[\left|\tau_fU_{rel}\right|+\left|\tau_{asp}U_{rel}\right|\right]dy
$$

【来源：第 32 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\dot Q$ | 整个环形密封接触区域单位时间内产生的总摩擦热量（W） | 第 32 页 |
| $R$ | 旋转轴半径 | 第 32 页 |
| $L_y$ | 实际发生润滑和摩擦作用的轴向接触宽度 | 第 32 页 |

**适用条件（原文陈述）**：接触状态沿圆周方向近似均匀。【第 32 页】

### 8.3 摩擦力矩校核

$$
\dot Q=M_f\omega
$$

$$
U_{rel}=R\omega
$$

$$
2\pi R\int_0^{L_y}\left[\left|\tau_fU_{rel}\right|+\left|\tau_{asp}U_{rel}\right|\right]dy=M_f\omega
$$

【来源：第 33 页，原文未编号】

**符号定义**：$M_f$ 为整个密封的摩擦力矩；$\omega$ 为旋转轴角速度。【第 33 页】

### 8.4 结构散热

$$
A_h=2\pi RL_h
$$

$$
2\pi RL_hh_{eff}\left(T-T_{ref}\right)
$$

【来源：第 33 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $L_h$ | 参与散热的有效轴向换热长度 | 第 33 页 |
| $A_h$ | 有效圆柱换热面积 | 第 33 页 |
| $h_{eff}$ | 等效换热系数 | 第 33 页 |
| $T$ | 密封界面平均温度 | 第 33 页 |
| $T_{ref}$ | 远离摩擦接触区域的参考温度 | 第 33 页 |

**适用条件（原文陈述）**：摩擦热进入金属轴和密封跑道后沿轴向和径向扩散，实际参与散热的范围大于唇口实际接触宽度。【第 33 页】

### 8.5 润滑剂流动携热

$$
\dot m=\rho\left|Q_y\right|
$$

$$
\rho\left|Q_y\right|c_p\left(T-T_{ref}\right)
$$

【来源：第 33–34 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\dot m$ | 质量流量 | 第 33 页 |
| $Q_y$ | 整个旋转密封沿 $y$ 方向的实际体积流量（m³/s） | 第 33 页 |
| $\rho$ | 润滑剂密度 | 第 34 页 |
| $c_p$ | 润滑剂定压比热容 | 第 34 页 |

**适用条件（原文陈述）**：采用 $\left|Q_y\right|$，因为泄漏和反向泵送分别对应不同的流动方向，而流体携带热量的能力主要取决于实际通过密封区域的质量流量大小。【第 34 页】

### 8.6 稳态能量平衡与温升

$$
2\pi R\int_0^{L_y}\left[\left|\tau_fU_{rel}\right|+\left|\tau_{asp}U_{rel}\right|\right]dy
=2\pi RL_hh_{eff}\left(T-T_{ref}\right)+\rho\left|Q_y\right|c_p\left(T-T_{ref}\right)
$$

$$
T-T_{ref}=\frac{2\pi R\int_0^{L_y}\left[\left|\tau_fU_{rel}\right|+\left|\tau_{asp}U_{rel}\right|\right]dy}{2\pi RL_hh_{eff}+\rho\left|Q_y\right|c_p}
$$

【来源：第 34 页，原文未编号】

**符号定义**：同上。【第 32–34 页】

**适用条件（原文陈述）**：稳态条件下，密封接触区域内部不再持续储存热量，摩擦产生的热量必须通过周围结构和流动介质散失。【第 33 页】

### 8.7 指数型黏温关系

$$
\mu(T)=\mu_{ref}\exp\left[-\beta_T\left(T-T_{ref}\right)\right]
$$

【来源：第 34 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\mu_{ref}$ | 参考温度 $T_{ref}$ 下的润滑剂动力黏度 | 第 34 页 |
| $\beta_T$ | 黏温系数 | 第 34 页 |

**适用条件（原文陈述）**：在本文研究温度范围内采用。【第 34 页】

---

## 9. 磨损动力学（第 34–37 页）

### 9.1 经典 Archard 磨损方程

$$
V=\frac{K}{H}FS
$$

【来源：第 35 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $V$ | 磨损体积 | 第 35 页 |
| $K$ | 无量纲磨损系数 | 第 35 页 |
| $F$ | 接触表面承受的法向载荷 | 第 35 页 |
| $S$ | 相对滑动距离 | 第 35 页 |
| $H$ | 较软材料（密封唇材料）的硬度 | 第 35 页 |

**适用条件（原文陈述）**：在材料和摩擦状态确定的情况下，磨损体积与法向载荷和累计滑动距离成正比，而与材料硬度成反比。【第 35 页】

### 9.2 比磨损率

$$
k_w=\frac{K}{H}
$$

$$
V=k_wFS
$$

【来源：第 35 页，原文未编号】

**符号定义**：$k_w$ 为有量纲比磨损率，单位为 m²/N（工程试验中也常写为 mm³/(N·mm)）。【第 35 页】

### 9.3 局部载荷与滑动距离

$$
\Delta F=p_{sc}(y,t)\,dA
$$

$$
\Delta S=\left|U_{rel}\right|\Delta t
$$

【来源：第 35 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $\Delta F$ | 微小接触区域承受的局部法向载荷 | 第 35 页 |
| $dA$ | 微小接触区域面积 | 第 35 页 |
| $p_{sc}(y,t)$ | 当前磨损状态下位置 $y$ 处的静态接触压力 | 第 35 页 |
| $\Delta S$ | 时间步 $\Delta t$ 内的相对滑动距离 | 第 35 页 |

### 9.4 局部磨损深度方程

$$
\Delta V=\Delta h_w(y,t)\,dA
$$

$$
\Delta h_w(y,t)\,dA=k_wp_{sc}(y,t)\,dA\left|U_{rel}\right|\Delta t
$$

$$
\Delta h_w(y,t)=k_wp_{sc}(y,t)\left|U_{rel}\right|\Delta t
$$

【来源：第 36 页，原文未编号】

**符号定义**：$\Delta h_w(y,t)$ 为时间步内位置 $y$ 处密封唇表面磨去的深度。【第 35–36 页】

**适用条件（原文陈述）**：时间步 $\Delta t$ 内假设该区域的接触压力和相对滑动速度近似保持不变。【第 35 页】

### 9.5 连续形式与无量纲化

$$
\frac{\partial h_w(y,t)}{\partial t}=k_wp_{sc}(y,t)\left|U_{rel}\right|
$$

$$
H_w=\frac{h_w}{\sigma},\qquad
\bar p_{sc}=\frac{p_{sc}}{\Delta p_{ref}},\qquad
\tau_w=\frac{k_w\Delta p_{ref}\left|U_{rel}\right|}{\sigma}t
$$

$$
\frac{\partial H_w}{\partial\tau_w}=\bar p_{sc}(Y,\tau_w)
$$

【来源：第 36 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $H_w$ | 无量纲磨损深度 | 第 36 页 |
| $\bar p_{sc}$ | 无量纲静态接触压力 | 第 36 页 |
| $\tau_w$ | 无量纲磨损时间 | 第 36 页 |

**适用条件（原文陈述）**：当时间步 $\Delta t$ 趋于足够小时，写成连续形式。【第 36 页】

> 转录说明：原文右端写作 $\bar p_{sc}(Y,\tau_w)$，即显含 $\tau_w$；此处按原文转录。

### 9.6 磨损时间离散与累积更新

$$
\Delta h_w^{(m)}(y)=k_wp_{sc}^{(m)}(y)\left|U_{rel}\right|\Delta t
$$

$$
h_w^{(m+1)}(y)=h_w^{(m)}(y)+\Delta h_w^{(m)}(y)
$$

$$
h_w^{(0)}(y)=0
$$

【来源：第 36 页，原文未编号】

**符号定义**：上标 $(m)$ 为第 $m$ 个磨损时间步。【第 36 页】

**适用条件（原文陈述）**：由于磨损会不断改变密封唇几何形貌和接触压力，不能始终采用初始静态接触压力计算整个服役周期内的磨损；本文将总磨损时间划分为若干离散时间步，在第 $m$ 步内认为当前接触压力和相对滑动速度近似保持不变。【第 36 页】

### 9.7 总磨损体积

$$
V_w(t)=2\pi R\,dy
$$

【来源：第 37 页，原文未编号】

**符号定义**：$V_w(t)$ 为当前时刻的总磨损体积；$R$ 为旋转轴半径。【第 37 页】

> 转录说明：原文公式印作 $V_w(t)=2\pi R\,dy$，**缺少积分号与被积函数**；上一句文字为"总磨损体积可由累计磨损深度沿轴向积分得到"。此处按原文逐字转录，未自行补全公式。

**适用条件（原文陈述）**：对于周向接触状态近似均匀的旋转唇形密封。【第 37 页】

---

## 10. 参数表（第 37–38 页）

| 符号 | 名称与定义 | 取值 |
|---|---|---|
| $R$ | 旋转轴半径 | 6 m |
| $L_x$ | 周向计算域长度 | 1.68 mm |
| $L_y$ | 静态接触带轴向宽度 | 1.68 mm |
| $U$ | 轴表面线速度 | 3 m/s |
| $p_L$ | 润滑油侧压力 | 1.0 MPa |
| $p_M$ | 多介质侧压力 | 1.1 MPa |
| $p_a$ | 环境大气压 | 0.1 MPa |
| $p_c$ | 空化压力 | 0.0 MPa |
| $T_{ref}$ | 参考温度 | 25 ℃ |
| $\mu$ | $T_{ref}$ 下动力黏度 | 0.08 Pa·s |
| $\sigma_1$ | 轴面粗糙度标准差（运动面 1） | 0 μm |
| $\sigma_2$ | 唇面粗糙度标准差（静止面 2） | 1 μm |
| $\sigma$ | 综合粗糙度 $\sqrt{\sigma_1^{2}+\sigma_2^{2}}$ | 1.0 μm |
| $E_1$ | （轴）弹性模量 | 210 GPa |
| $\nu_1$ | （轴）泊松比 | 0.29 |
| $E_2$ | （密封唇）弹性模量 | 6.93 MPa |
| $\nu_2$ | （密封唇）泊松比 | 0.499 |
| $E^{*}$ | 等效接触模量 | 可算：$E/(1-\nu^{2})$ |
| $\eta$ | 微凸体峰面密度 | $1.0\times10^{12}\ \mathrm{m^{-2}}$ |
| $R_a$ | 微凸体顶峰曲率半径 | 4 μm |
| $\mu_c$ | 微凸体摩擦系数 | 0.2 |
| $\beta$ | 黏温系数 | $0.024\ \mathrm{K^{-1}}$ |
| $\rho$ | 油密度 | $0.89\ \mathrm{g/cm^{3}}$ |
| $\gamma$ | 形貌方向参数 $=\lambda_x/\lambda_y$ | 1/3 |
| $c_p$ | 定压比热 | 2000 J/(kg·K) |
| $h_{eff}$ | 等效换热系数 | 200 W/(m²·K) |
| $k_w$ | 比磨损率（Archard） | 原文未给出取值 |
| $L_h$ | 有效换热长度 | 原文未给出取值 |
| $N_y$ | 轴向节点数 | 原文未给出取值 |

【来源：第 37–38 页，参数表；原文未编号】

> 说明：$R$ 一栏原文印作 "6m"，此处照录，未改写单位。

> **η 取值说明（2026-12-02）**：本表原摘录写 $1.0\times10^{11}$ m⁻²；按用户核对的原文档为 $1.0\times10^{12}$ m⁻²，代码一直用 $10^{12}$。$10^{11}$ 会让 `initial_gap` 在 137/240 个节点给出 $H_0<0$，$10^{12}$ 为 0 个；且 $p_{asp}$ 由载荷平衡钉住，η 只改变同一 $p_{asp}$ 对应的 H，不改变 $\tau_a=fp_{asp}$ 或 $\kappa_{eq}$。故采用 $10^{12}$。

> **与 He 表 1 的编号统一（2026-12-01）**：本表已按 He et al. (2025) *Lubricants* 13, 413 Table 1 统一为 $\sigma_1/E_1/\nu_1=$ 轴（运动面 1）、$\sigma_2/E_2/\nu_2=$ 唇（静止面 2）；$\mu$ 由 0.06 更正为 He 表 1 的 0.08 Pa·s。相应地，§6.1 的唇面等效模量写成 $E^{*}=E_2/(1-\nu_2^{2})$（原 $E_1/(1-\nu_1^{2})$ 是旧编号下的同一式）。代码 `params.py` 原本就采用 He 编号。

---

## 11. 后处理量（第 38 页）

### 11.1 泄漏率

$$
Q_y=-\frac{\Delta p_{ref}L_x\sigma^{3}}{12\mu_{ref}\mu^{*}L_y}\int_0^1K_{yy}\frac{\partial\Psi}{\partial Y}\,dX
$$

【来源：第 38 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $Q_y$ | 泄漏率（体积流量） | 第 38 页 |
| $\mu^{*}$ | 原文未给出文字定义 | 第 38 页 |
| 其余 | 同前 | 第 11、38 页 |

**适用条件（原文陈述）**：符号按 $Y$ 正向约定；反向泵送即指向多介质侧。【第 38 页】

### 11.2 整周总泵送率

$$
N_p=\frac{2\pi R}{L_x}
$$

$$
Q_{tot}=N_pQ_y=\frac{2\pi R}{L_x}Q_y
$$

【来源：第 38 页，原文未编号】

**符号定义**

| 符号 | 定义 | 出处 |
|---|---|---|
| $N_p$ | 周向周期数（$N_p$ 个周期并联） | 第 38 页 |
| $Q_{tot}$ | 整周总泵送率 | 第 38 页 |

**适用条件（原文陈述）**：本报告的全部宏观量均须乘 $N_p$ 还原到整周，才能与文献/试验给出的 mm³/s、N·m 量级直接比较。【第 38 页】

---

## 附：原文未找到定义的符号清单

以下符号在原文中出现，但未找到文字定义，或仅有符号而无说明。本摘录不做补充：

| 符号 | 出现位置 | 情况 |
|---|---|---|
| $p_{sc,\max}^{(0)}$ | 第 3 页 | 仅以符号出现，无文字定义 |
| $\lambda_{0.5x},\lambda_{0.5y}$ | 第 3 页 | 仅以 $\gamma$ 的定义式出现，无单独文字定义 |
| $\Delta\tau_w$ | 第 5 页 | 仅以磨损更新式出现，无文字定义 |
| $\Psi_{gw}$ | 第 6 页 | 仅以 $P_{asp}(Y)=\Psi_{gw}F_{3/2}(H)$ 出现，无文字定义 |
| $F_{3/2}(H)$ | 第 6 页 | 仅以符号出现；第 13 页给出的是有量纲 GW 积分，未明确二者关系 |
| $\mu^{*}$ | 第 8、38 页 | 停机条件与泄漏率公式中出现，无文字定义 |
| $\Lambda$ | 第 8 页 | 停机条件中出现，无文字定义 |
| $\varphi_c$ | 第 10 页 | 仅作为 $\varphi_{cc}$ 旋转公式的基量出现，无文字定义 |
| $\rho_c$ | 第 11 页 | 由 $\theta=\rho/\rho_c$ 出现，未单独说明 |
| $\gamma_1,\gamma_2$ | 第 10 页 | 仅作为 $\varphi_{sc}$ 的第二变量出现，无文字定义 |
| $p_b$ | 第 19 页 | 初始压力式 $p_f^{(0)}=p_a+(p_b-p_a)y/L_y$ 中出现，未说明对应哪一侧 |
| $\upsilon_i$（若与 $\nu_i$ 混用） | 第 6 页 | 原文用 $\upsilon_1,\upsilon_2$ 与 $\nu_1,\nu_2$ 混写，未说明关系 |
| $N_y$ | 第 5、38 页 | 第 5 页给出轴向 240 个节点（$Y_i=i/239$），参数表 $N_y$ 未给取值 |
