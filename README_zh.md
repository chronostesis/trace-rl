<div align="center">

# TRACE-RL

**削减 42%–50% 的 Agentic RL / RLVR rollout 算力而不掉点（甚至反超完整训练）——集成 FP32 `PrefixEMA`、`TRACE` SNR 外推、BF16 死区审计与 `128×` `S16` MoE 子空间适配器**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![CI](https://img.shields.io/badge/CI-pytest-2EA44F.svg)](.github/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs_Material-526CFE.svg)](docs/index.md)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](README.md) | **中文**

<br>

<p align="center">
  <img src="assets/trace_savings_demo.gif" alt="RLVR 省算力实时竞速动效：TRACE 节省 42.4% rollout 算力、PrefixEMA 节省 50.0% 步数，同时持平或领先完整训练" width="100%">
</p>

<p align="center">
  <img src="assets/fig1_overview.png" alt="TRACE-RL 总览：FP32 轨迹追踪、BF16 死区审计、长度保护外推、前缀 EMA 与 S16 MoE 子空间适配器" width="100%">
</p>

<p><em>由 <a href="https://github.com/chronostesis">Chronostesis</a> 维护，面向 Agentic RL 与代码智能体 RLVR 后训练——节省 <strong>42.4%–50.0%</strong> rollout 算力/步数（<code>MBPP</code> <strong>+2.6–2.9 pp</strong>、<code>HumanEval r0</code> <strong>+2.2 pp</strong>），无需重跑采样即可挽救晚期崩溃（<strong>+28.3 pp</strong>），诊断 BF16 极性零化失真，并将 MoE 专家参数更新在秩-16 Gram 子空间中压缩 <strong>128&times;</strong>。</em></p>

</div>

---

## 为什么需要 TRACE-RL？

可验证奖励强化学习（RLVR）计算开销高、噪声大，而且在低精度下异常脆弱：

1. **BF16 会静默吞噬微小的 RL 更新。** 在 `Qwen3-8B`（252 个张量、69.5 亿参数）审计中，**89.04%** 的权重坐标在 BF16 舍入后变为精确零，形成严格的**极性零化滤波器**（非零增量中低于 `0.25 ULP` 的占比为 `0.0%`，`>= 0.45 ULP` 的占比为 `100.0%`），抹掉了小权重处 **99.88%** 的平方能量（`s2_frac_on_nz_u = 0.1242%`）。
2. **RL 轨迹会发生静默崩溃。** 在中等或偏弱 KL 正则下继续训练超过 30–60 步可能引发灾难性截断崩溃（例如在 3 个 `KL=0.04` 60 步实验中有 2 个 `MBPP` 跌至 **4.28%–4.67%**，截断率 **89.11%–96.11%**；120 步单次运行 `MBPP` 跌至 **17.12%**，截断率 **96.50%**）。
3. **前缀平均有效的背后是清晰的几何机制。** 对已有快照做流式 **Prefix EMA** 可将正交噪声方差削减 `48.15%`（`K=3`）至 `66.17%`（`K=100`），并与径向收缩存在精确的偏差—方差交叉阈值（定理 6D）。
4. **MoE 的 RL 更新高度集中在极低维预训练子空间内。** 在 `Qwen4-35B-A3B` MoE（`256` 专家、`H=2048`）上，仅占 `0.195%` 维度的前 4 个静态 Gram 特征方向（`S4`）就捕获了 FP32 主权重增量的 **15.29%**（第 19 层，随机基线的 **78.28&times;**）与 **28.64%**（第 39 层，随机基线的 **146.65&times;**）。

`trace-rl` 将这四项发现封装为轻量化 Python 库与命令行工具（核心仅依赖 `numpy>=1.24` 和 `torch>=2.1`，可选 `safetensors` 与 `transformers`）。

---

## 经核实的成本节省矩阵

以下所有数字均直接取自本地已验证的实验 JSON，同时报告**纯训练节省**与**计入验证扫描的端到端节省**，并诚实标注适用边界。

| 实验场景 | 基线 | TRACE-RL 方法 | 核实结果 | 适用范围 / 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **3 种子 `KL=0.04`，60 步**（`Qwen2.5-1.5B` 代码） | 完整 60 步 GRPO | **TRACE**（30 步早停 + FP32 SNR 外推） | 节省 **42.41% &plusmn; 2.56%**（不含验证扫描）<br>节省 **26.10% &plusmn; 2.99%**（含 SNR 扫描）<br>`MBPP`：**60.31% &plusmn; 2.06%** vs `full60` **57.72% &plusmn; 1.12%**（*p* = 0.0352）<br>`HE r2`：**38.82% &plusmn; 3.07%**（TATS）vs `37.40%` | 不含验证扫描项省略了目标步搜索耗时；含扫描项计入了完整验证集搜索 |
| **3 种子崩溃挽救**（`KL=0.04`，60 步，去噪 vs 外推） | `full60`：`MBPP` **22.70% &plusmn; 31.56%**（截断 **62.00%**；2/3 崩溃） | **`EMA-30`** / **`EMA-60`**（零额外训练步） | `EMA-30`：`MBPP` **59.66% &plusmn; 2.38%**（截断 **3.76%**；相对 `stop30` **+2.85 pp**，*p* = 0.0062）<br>`EMA-60`：`MBPP` **50.97% &plusmn; 10.46%**（截断 **19.07%**；相对 `full60` **+28.27 pp**，*p* = 1.9e-53） | 3 种子汇总下 `EMA-60` 的 `HE r2` 下降 **&minus;3.46 pp**（*p* = 0.0076）；单种子解剖实验中 `EMA-60` 在 `HE r2` 上领先 `full60` **+7.93 pp** |
| **120 步长视野**（`KL=0.04`，单次运行） | `full120`：`MBPP` **17.12%**（截断 **96.50%**） | **TRACE**（30 步早停，选中 `T*=75`） | 节省 **70.63%**（不含验证）/ **60.12%**（含 SNR 扫描）<br>`MBPP`：**55.64%**（相对 `full120` **+38.52 pp**，*p* = 3.1e-23） | **负面副作用：** 由于 `T*=75` 过冲，`HE r0` 相对 `stop30` 下降 **&minus;9.15 pp**（*p* = 0.0007） |
| **30 步 `Qwen3-8B` 代码**（`KL=0.04`，单次运行） | `full30`：`MBPP` **78.21%**（截断 `0.00%`） | **TRACE**（15 步早停，FP32 SNR 外推） | 节省 **16.09%**（不含验证）/ **&minus;40.10%**（含 NVMe 验证扫描）<br>`MBPP`：**77.82%**（差值 &minus;0.39 pp，*p* = 1.0） | **饱和区间：** 基座已达 `78.21%`（0% 截断）；NVMe 扫描耗时（`742.5s`）高于省下的训练时间（`660.4s`） |
| **MoE 子空间**（`Qwen4-35B-A3B`，`H=2048`） | 完整专家矩阵（`H=2048`，每层 `536.9M` 参数） | **`S16NativeExperts`**（秩-16 Gram 基） | 输入维度 / 适配器参数 **128&times;** 压缩（`2048 &rarr; 16`）<br>`S4` 捕获第 39 层 FP32 增量的 **28.64%**（随机基线的 **146.65&times;**） | 完整 40 层 `S16` 原生训练及正交补空间消融仍处于**待完成（pending）**状态 |
| **流式 `PrefixEMA` 内存** | 保存全部 `K` 份检查点 / 全局增量字典 | `streaming_prefix_ema`（`float64` 累加） | **O(1)** 额外全局增量字典开销 | 仅在目标 2D 权重键上保持常数级额外内存 |

> 完整逐种子数据、McNemar 精确检验、KL 相变曲线与待完成消融见 [实验结果与局限性](docs/benchmarks/results-and-limitations.md)。

---

## 60 秒 CLI 快速上手

```bash
# 安装（核心依赖：numpy + torch；可选扩展：safetensors, hf, all）
pip install -e ".[all]"

# 1. 检查运行环境、CUDA/BF16 能力与可选依赖
trace-rl doctor

# 2. 审计两个检查点间的 BF16 死区 / 极性零化滤波效应
trace-rl audit --base path/to/base --ckpt path/to/step30

# 3. 计算流式 FP32 累积前缀 EMA 检查点（低内存）
trace-rl ema --ckpts step10.pt step20.pt step30.pt --base base.pt --out ema30.pt

# 4. 基于 FP32 快照拟合门控秩-1 SNR 外推器
trace-rl extrap --base base.pt --ckpts s10.pt s20.pt s30.pt --steps 10,20,30 --target 48 --out extrap48.pt

# 5. 基于验证集扫参 JSON 执行长度保护（Length-Guard）检查点选择
trace-rl select --sweep-json sweep.json --stop-trunc 0.08 --max-trunc-increase 0.05

# 6. 从 3D MoE 专家张量提取前 k 阶静态 Gram 子空间基
trace-rl moe-basis --weight path/to/moe_layer.safetensors --rank 16 --out basis_s16.pt
```

完整参数与 JSON 输出格式见 [CLI 参考](docs/getting-started/cli.md)。

---

## 3 行接入 TRL / PyTorch

无需修改训练目标函数，即可在 GRPO/RLVR 训练期间记录 FP32 轨迹快照并跟踪 EMA：

```python
from trace_rl.integrations.hf_trainer import TraceCallback

# 直接挂载到 Hugging Face Trainer / TRL GRPOTrainer（完整示例见 examples/02_trl_grpo_with_trace.py）
callback = TraceCallback(save_dir="runs/traj_fp32", save_steps=[10, 20, 30])
trainer.add_callback(callback)
```

纯 PyTorch 使用流式前缀 EMA（见 `examples/01_quickstart_ema_3lines.py`）：

```python
from trace_rl.core.ema import streaming_prefix_ema

ema_state = streaming_prefix_ema(checkpoint_paths=["ckpt_10.pt", "ckpt_20.pt", "ckpt_30.pt"])
```

自定义训练循环请使用 `trace_rl.integrations.pytorch_loop.TraceHook` 与 `trace_rl.core.fp32_tracker.FP32TrajectoryTracker`；`veRL` 流水线请使用 `trace_rl.integrations.verl_hook.VerlCheckpointHook`。

---

## 3 行启用 MoE `S16` `128&times;` 压缩

用冻结的静态 Gram 子空间基（`rank=16`，输入维度 **128&times;** 压缩）替换高维 MoE 专家参数更新（`H=2048`）：

```python
from trace_rl.core.moe_s16 import compute_moe_gram_basis, S16NativeExperts, wrap_moe_layers_s16

basis = compute_moe_gram_basis(expert_weights, rank=16)       # [H, 16] 正交 Gram 特征向量
wrap_moe_layers_s16(model, bases=basis_map, rank=16)          # 挂载 S16NativeExperts 适配器
```

完整脚本见 [examples/05_moe_s16_128x_compression.py](examples/05_moe_s16_128x_compression.py) 与 [MoE 子空间指南](docs/guides/moe-subspace.md)。

---

## 场景决策树：我该用哪个？

```mermaid
flowchart TD
    A["开始：RLVR / GRPO 训练任务"] --> B{"KL 系数 beta >= 0.04?"}
    B -- "否 (beta <= 0.02)" --> C["停止 / 重新校准 KL<br/>(KL 悬崖会导致截断漂移)"]
    B -- "是" --> D{"任务是否已饱和<br/>(基座截断约 0%，pass@1 很高)?"}
    D -- "是 (如 Qwen3-8B MBPP)" --> E["早停或跳过扫描<br/>(NVMe 扫描耗时 > 省下的训练步)"]
    D -- "否" --> F{"模型是否为 MoE 架构<br/>(各向异性专家)?"}
    F -- "是" --> G["S16NativeExperts<br/>(128x 输入维压缩；40 层全量实验待完成)"]
    F -- "否 (稠密 LLM)" --> H{"是否已有 >= 3 个前缀检查点<br/>且追求零风险去噪?"}
    H -- "是" --> I["PrefixEMA (流式 float64)<br/>(方差削减 48%-66%；可挽救晚期崩溃)"]
    H -- "否 / 需预测更远步数" --> J{"是否有 FP32 快照且<br/>长度保护验证集 m >= 100?"}
    J -- "是" --> K["TRACE (Rank1SNRExtrapolator + LengthGuardSelector)<br/>(节省 26%-42%；注意防过冲)"]
    J -- "否" --> L["先采集 FP32 快照<br/>(FP32TrajectoryTracker；避免仅用 BF16 拟合)"]
```

| 场景 | 推荐方法 | 核心收益 | 注意事项 |
| :--- | :--- | :--- | :--- |
| 稠密 RLVR 已有 `{t1..tK}` 快照、尾部不稳定 | `streaming_prefix_ema` | 正交方差削减 **48.15%–66.17%**；挽救 **2/3** 崩溃的 `full60` | 未崩溃运行上 `HE r2` 可能轻微波动 |
| 稠密 RLVR 想减少训练步数（`KL >= 0.04`） | `Rank1SNRExtrapolator` + `LengthGuardSelector` | 端到端节省 **26.10%–42.41%**（60 步） | 避免 BF16-only 拟合；限制外推步长以防 `HE` 过冲（`T*=75` 时 `HE r0` 降 &minus;9.15 pp） |
| 弱 KL 或无 KL（`beta <= 0.02`） | **停止并校准 KL** | 避免截断悬崖（`beta=0.0` 时 100% 截断） | 无 KL 崩溃无法靠 `TRACE` 或 `EMA` 挽救 |
| 大规模稀疏 MoE（`E >= 64`，各向异性 Gram 谱） | `compute_moe_gram_basis` + `S16NativeExperts` | `H=2048` 输入维度 **128&times;** 压缩 | 完整 40 层 `S16` 原生训练及正交补消融**待完成** |
| 检查小幅 RL 更新是否被低精度吞噬 | `audit_bf16_deadzone` | 量化极性零化率与能量损失 | BF16 中约 `89%` 坐标归零属常见现象，应维护 FP32 主权重 |

深入阅读：[何时使用何种方法指南](docs/guides/when-to-use-what.md)。

---

## 核心图表展示

| | |
| :---: | :---: |
| <img src="assets/fig2_capacity.png" alt="谱容量与方向相关性界" width="100%"><br><sub><b>图 2.</b> 归一化谱不变量与有效维度 `d_eff(Q)`（占总维度 21.67%），解释了为何原始 RL 梯度要达到 `|cos|=0.01` 需要约 334 万样本。</sub> | <img src="assets/fig3_bf16_filter.png" alt="BF16 极性零化滤波器" width="100%"><br><sub><b>图 3.</b> BF16 极性零化滤波定律（支柱 5）：`Qwen3-8B` 上 89.04% 坐标归零、99.88% 小权重能量被过滤（0.25 ULP 以下占比为 0%）。</sub> |
| <img src="assets/fig4_trace_kl_ema.png" alt="TRACE、KL 悬崖与前缀 EMA" width="100%"><br><sub><b>图 4.</b> KL 相变悬崖、门控秩-1 SNR 外推，以及前缀 EMA 的方差削减与线性/凹漂移交叉点（支柱 6）。</sub> | <img src="assets/fig5_moe_subspace.png" alt="MoE 子空间集中效应" width="100%"><br><sub><b>图 5.</b> `Qwen4-35B-A3B` MoE 静态 Gram 集中效应（支柱 7）：L39 层 `S4` 达随机基线的 146.65&times;（FP32）对比 BF16 后的 82.50&times;。</sub> |

---

## 诚实披露：局限性与失败模式

我们把负面结果与失效边界放在显眼位置，帮助你避免无效算力投入：

- **无 KL 崩溃（`beta = 0.00`）。** 在一次 `beta=0.0` 实验中，*全部*分支（`stop30`、`TRACE`、`full60`、`TATS`）均遭遇 **100.0% 截断率**（`MBPP` pass@1 为 `0.00%`）。事后外推无法挽救无 KL 约束的策略崩溃。
- **长视野过冲（`120` 步，`T*=75`）。** 虽然 `TRACE` 节省了 **60.12%** 端到端时间并在 `MBPP` 上大幅超越崩溃的 `full120`（**+38.52 pp**），但激进目标 `T*=75` 导致 `HumanEval r0` 相对 `stop30` 下降 **&minus;9.15 pp**（*p* = 0.00073）、`r2` 下降 **&minus;10.37 pp**（*p* = 0.00049）。
- **饱和模型与扫描开销（`Qwen3-8B`）。** 在 `Qwen3-8B` 上基座 `MBPP` 已高达 **78.21%**（截断 `0.00%`），而通过 NVMe 执行 8B 候选扫描耗时 **742.49 s**，超过了省下的 **660.41 s** 训练时间，使纯训练 **+16.09%** 的收益变为净耗时 **&minus;40.10%**。
- **线性与凹漂移下的 EMA 交叉（定理 6D）。** 在纯线性漂移（`phi(t) = c t`）下，EMA 径向收缩系数 `alpha_ema`（`K=3` 为 `2/3`，`K=6` 为 `7/12`）*严格小于* `sqrt(v_K)`（`0.7201` / `0.6491`），因此纯线性漂移下 EMA 的方差比高于等范数收缩（`1.167&times;` / `1.238&times;`）；只有当漂移曲率超过阈值 `tau*`（`K=3` 为 `0.7282`，`K=6` 为 `0.8207`）时优势才会反转。
- **待完成消融（尚未宣称完成）。** `Qwen4-35B-A3B` 完整 40 层 `S16` 原生 RL 训练与其正交补空间消融仍处于**待完成**状态；`KL=0.03` 边界补充点也尚未完成。
- **3 种子去噪 vs 外推矩阵中的纯外推分支。** 在 3 种子 60 步消融中，`ema30`（**59.66%**）显著优于 `stop30`（**56.81%**，*p* = 0.0062），而未做平均的前向 `trace_extrap` 为 **53.44%**（相对 `stop30` &minus;3.37 pp，*p* = 0.0038）。日常请优先将 `PrefixEMA` 作为零风险默认方案。

---

## 文档导航

| 文档 | 内容简介 |
| :--- | :--- |
| [安装指南](docs/getting-started/installation.md) | 环境要求、可选依赖（`safetensors`, `hf`, `dev`, `all`）与 CPU/GPU 校验 |
| [快速上手](docs/getting-started/quickstart.md) | 覆盖 `ema`、`audit`、`extrap`、`select`、`moe-basis` 的端到端流程 |
| [CLI 参考](docs/getting-started/cli.md) | `trace-rl audit \| ema \| extrap \| select \| moe-basis \| doctor` 命令说明 |
| [何时使用何种方法](docs/guides/when-to-use-what.md) | 决策框架、故障分诊与成本—收益法则 |
| [KL 校准](docs/guides/kl-calibration.md) | KL 悬崖（定理 6A）、相变曲线（`beta = 0.00 .. 0.04`）与安全默认值 |
| [内存与系统工程](docs/guides/memory-and-systems.md) | `float64` 流式累加、FP32 快照与 NVMe 扫描开销陷阱 |
| [MoE 子空间（`S16`）](docs/guides/moe-subspace.md) | 静态 Gram 基、`128&times;` 压缩、支柱 7 理论与 Qwen4 对齐核实 |
| [理论总览（支柱 5–7）](docs/theory/pillars-overview.md) | 定理陈述、常数、蒙特卡洛误差界与 CPU 复现验证 |
| [实验结果与局限性](docs/benchmarks/results-and-limitations.md) | 完整核实表格、McNemar 检验、待完成实验与负面结果 |

**可运行示例：**
[`01_quickstart_ema_3lines.py`](examples/01_quickstart_ema_3lines.py) &middot;
[`02_trl_grpo_with_trace.py`](examples/02_trl_grpo_with_trace.py) &middot;
[`03_bf16_deadzone_audit.py`](examples/03_bf16_deadzone_audit.py) &middot;
[`04_length_guarded_extrap.py`](examples/04_length_guarded_extrap.py) &middot;
[`05_moe_s16_128x_compression.py`](examples/05_moe_s16_128x_compression.py) &middot;
[`colab_quickstart.ipynb`](examples/colab_quickstart.ipynb)

**在 CPU 上复现论文理论验证：**
[`benchmarks/reproduce_icml2027/README.md`](benchmarks/reproduce_icml2027/README.md) &middot;
[`verify_all_theory_cpu.py`](benchmarks/reproduce_icml2027/verify_all_theory_cpu.py)

---

## 参与贡献与安全

- 欢迎提交 PR 与 Issue，请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [行为准则](CODE_OF_CONDUCT.md)。
- 安全漏洞报告流程请见 [SECURITY.md](SECURITY.md)。
- 版本变更记录见 [CHANGELOG.md](CHANGELOG.md)。

## 开源协议

`trace-rl` 基于 [Apache License 2.0](LICENSE) 开源。

## 引用方式

如果在研究中使用了 `trace-rl`，请引用以下开源软件条目（配套技术论文即将发布；另见 [CITATION.cff](CITATION.cff)）：

```bibtex
@software{chronostesis_trace_rl_2026,
  title  = {trace-rl: Cut Agentic RL and RLVR Rollout Compute with Prefix EMA, TRACE Extrapolation, BF16 Audits, and S16 MoE Subspace Adapters},
  author = {Chronostesis},
  year   = {2026},
  url    = {https://github.com/chronostesis/trace-rl},
  note   = {v0.1.0 (Apache-2.0). Accompanying technical paper forthcoming.}
}
```
