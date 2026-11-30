# 冻结角 + 全膜结果（he_base2）的代码与复现说明

## 1. 运行链

```
动态角严格支 (outputs/step1_fields.npz, outputs/pinn_final.pt)
        │
        ├─ rGPU_he_base.sh   --freeze-angle --front-flooded
        │     -> outputs/he_base/   (在 res=1.5e-2 卡住，film/thermal 没跑)
        │
        └─ rGPU_he_base2.sh  --freeze-angle  (从 outputs/he_base/ 续跑)
              -> outputs/he_base2/  ← 组会用的冻结角+全膜结果
```

两段脚本都在本目录：
- `rGPU_he_base.sh`
- `rGPU_he_base2.sh`

## 2. he_base2 的启动命令（见 rGPU_he_base2.sh）

```
python -u run_step1.py --device cuda \
    --fluid-mode pinn-front --freeze-angle \
    --init-weights outputs/he_base/pinn_final.pt \
    --init-state outputs/he_base/step1_fields.npz \
    --outer-max 10 --inner-steps 1000 --warm-steps 1000 --inner-passes 2 \
    --lbfgs-steps 0 --log-every 250 --nx 64 \
    --omega-h 6.0e-5 --beta-min 3.0e-5 --beta-max 6.0e-5 \
    --front-stop-res 2.0e-2 --front-pass-res 2.0e-3 \
    --applied-tol 2.0e-4 --dh-tol 5.0e-3 --dh-window 5 \
    --press-tol 1.0e-3 --mu-tol 2.0e-4 --kappa-tol 2.0e-3 \
    --mu-relax 0.5 --mu-min 5.0e-3 --thermal-max 8 \
    --out-dir outputs/he_base2
```

关键点：
- `--freeze-angle`：`kappa=0`、`angle=90°`、跳过 `traction→u_t→κ` 反馈；
- `--init-state outputs/he_base/step1_fields.npz`：从全膜初值续跑；
- `--omega-h/--beta-min/--beta-max = 6e-5/3e-5/6e-5`：把 `applied` 压到 `≤2e-4`，让 thermal 块能进；
- `--front-stop-res 2e-2`：front ansatz 的残差地板门。

## 3. 实际使用的代码文件

运行入口：`run_step1.py`（项目根目录），依赖：
- `pinn.py`：`LipPINN(front=True)` 的硬边界 lift/mask、`train_inner`；
- `physics.py`：`rotate_flow`（PC/Lo）、`normal_matrix`/`tangential_matrix`、`pumping_rate`；
- `params.py`：He Table 1 参数、外环/β/κ/μ 配置。

**注意：这些文件在 he_base2 运行之后又被修改过**，项目没有 git，所以没有保存 he_base2 时刻的精确快照。he_base2 运行于 **2025-11-25 02:34**；之后的改动是：

| 文件 | 之后加入的改动 | 对 he_base2 的影响 |
|---|---|---|
| `params.py` | He 判据 `hdef_tol_m`、`temperature_tol_C`；`kappa_uniform`、`normal_scale`、`tangential_scale` | 只是新增字段/默认值，不改 PDE |
| `run_step1.py` | He 判据停机（h_def≤0.01 mm、ΔT≤1°C）、`--kappa-uniform`、`--normal-scale/--tangential-scale`、`hdef_ok` film 门 | 可能让外环更早停；不改变物理方程 |
| `pinn.py` | `set_front_fixed`（可控前沿扫描用） | 不影响 he_base2 路径 |
| `physics.py` | `pumping_rate` 的 q_Y 符号对齐 He S2 | **只改 Q 的符号报告**（he_base2 保存的 q_ring 是旧符号 +245.8；He S2 为 −245.8） |

**物理场（Ψ、θ、h、angle、p_f、p_asp、p_sc）由同一套 PDE/flow factor/硬边界决定，不受上述“判据/符号/输出”改动影响；he_base2 的场可以用当前代码 + 同一脚本近似复现，但停机点和 Q 符号会按新代码走。**

## 4. 精确复现如果需要

当前代码没有“legacy he_base2”开关。要逐位复现 2025-11-25 02:34 的代码状态，需要：
1. 以当前 `run_step1.py` 为基线，关闭 He 判据停机（改回 `|Δμ|≥mu_tol` + applied/dh/press），并把 film 门改回只用 `applied`；
2. `physics.pumping_rate` 临时用旧 q_Y 符号（或只把输出 Q 取反）；
3. 从 `outputs/he_base/` 的 init 状态起跑，命令同上。

这些改动我可以做，但会影响其他运行；如果只是组会/论文使用，建议直接用 `outputs/he_base2/` 的保存场和本目录的图/CSV，并注明“Q 符号按 He S2 已取反”。

## 5. 运行记录

- PBS 作业：`5865658.finster`（`PINN_HEBASE2`）
- 日志：`out_he_base2.log`、`PINN_HEBASE2.o5865658`
- 最终状态：`step1_fields.npz`、`step1_history.json`、`pinn_final.pt`（本目录）
