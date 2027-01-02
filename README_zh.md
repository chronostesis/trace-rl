<div align="center">

# TRACE-RL

**削减 42%–50% 的 Agentic RL / RLVR rollout 算力而不掉点（甚至反超完整训练）——集成 FP32 `PrefixEMA` / `NormMatchedEMA`、`TRACE` SNR 外推、BF16 死区审计与 `S16` MoE 子空间适配器（实测 `127.0×` 压缩）**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![CI](https://img.shields.io/badge/CI-pytest-2EA44F.svg)](.github/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs_Material-526CFE.svg)](docs/index.md)
[![Technical Report](https://img.shields.io/badge/Technical_Report-PDF_(42p)-B31B1B.svg)](https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

[English](README.md) | **中文** | [技术报告 (PDF)](https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf) | [在线文档](https://chronostesis.github.io/trace-rl/)

<br>

<p align="center">
  <img src="assets/github_cover.png" alt="TRACE-RL: -46%-50% Agentic RL 成本，FP32 EMA、双重几何与 127x MoE S16" width="100%">
</p>

<p align="center">
  <img src="assets/trace_savings_demo.gif" alt="RLVR 省算力实时竞速动效：TRACE 节省 42.4% rollout 算力、PrefixEMA 节省 50.0% 步数，同时持平或领先完整训练" width="100%">
</p>

<p align="center">
  <img src="assets/fig1_overview.png" alt="TRACE-RL 总览：FP32 轨迹追踪、BF16 死区审计、长度保护外推、前缀 EMA 与 S16 MoE 子空间适配器" width="100%">
</p>

<p><em>由 <a href="https://github.com/chronostesis">Chronostesis</a> 维护，面向 Agentic RL 与代码智能体 RLVR 后训练——节省 <strong>42.4%–50.0%</strong> rollout 算力/步数（<code>MBPP</code> <strong>+2.6–2.9 pp</strong>、<code>HumanEval r0</code> <strong>+2.2 pp</strong>），无需重跑采样即可挽救晚期崩溃（<strong>+28.3 pp</strong>），诊断 BF16 极性零化失真，并将 MoE 专家参数更新在秩-16 Gram 子空间中实测压缩 <strong>127.0&times;</strong>（名义 128&times;）。</em></p>

</div>

---

## `v0.5.0` 新特性 — `GramOrth`（Paper 3 已投 arXiv）、56.82B `Qwen4` 实时在线验证与三篇联合体系

<p align="center">
  <img src="assets/paper3/fig1_paper3_hero_art.png" alt="Paper 3 叙事图一：低秩存在不等于功能充分——低秩幻觉、曲率陷阱与 GramOrth 控制" width="100%">
</p>

- **全新免校准 MoE RLVR 原语（`trace_rl.gram_orth`，全套 `42/42` 单元测试通过，含 `OnlineStopMonitor`）：**
  - `compute_weight_gram_basis` — 一次性 FP64 特征分解 `G_W = sum_e W_e^T W_e`（16 层 OLMoE 持久化基仅 **`2.0 MiB`**，`0` 额外 rollout）。
  - `gram_orth_damp_grad` — 6 行 FP32 右乘软阻尼，严格置于全局梯度裁剪与 BF16 回写**之前**（`290 ms/step`，仅占 `54.8 s` 步时的 **`0.53%`**）。
  - `OnlineStopMonitor` — 零额外 rollout 的 FP32 在线最优停机控制器（纯前向 `dev_nll` 回弹 + `KL/截断` 守卫 + `zero_var` 饱和停机 + 定理 6D 算子选择，示例 `examples/07_online_stop_monitor_and_gram_orth.py`）。
  - **3 种子 A6000 端到端实测（`11525–11527`, `Qwen2.5-Math-1.5B`）：** 3/3 种子均在 **`step=18`**（`dev_nll_rebound`、KL 爆炸前）精准自动停机，计入全部监控开销后净省 **`65.36% ± 0.77%`** 真实墙钟算力；**MBPP `58.37% ± 1.03%`**（最高且最稳，优于 `full60 56.68%` / `ema30 57.07%` / `stop30 57.98%`）、**截断率最低 `8.69%`**（vs. `24.64% / 27.50%`）、**KL 最低 `0.0534`**（比 `full60` 低 **`7.3×`**；OOD HE `31.10%` vs. `31.50%`）。
  - **三篇统一技术报告 v2（PDF）：** [`docs/assets/trace_rl_technical_report_v2.pdf`](docs/assets/trace_rl_technical_report_v2.pdf)（完整整合 Paper 1–3 与 Cycles 10–13 实证）。

```python
from trace_rl import compute_weight_gram_basis, gram_orth_damp_grad

B16 = compute_weight_gram_basis(expert_weights, rank=16)   # 一次性离线 FP64 -> FP32 [H, 16]
# 每步反向传播后、clip_grad_norm_ 与 BF16 回写之前：
gram_orth_damp_grad(param.grad, B16, gamma=0.10)           # 保留正交补，将 S16 阻尼至 10%
```

- **Paper 3 — *Low-Dimensional Existence Is Not Functional Sufficiency*（arXiv 预印本 2027）：**
  - `G_W` 与 `Σ_h` 强解耦（`11452`, 16L OLMoE）：重叠度仅 **`4.43% / 4.83%`**（`||K||_2 = 1.0`），但深层 Rayleigh 曲率达 `6.96×–7.99×`、Fisher 放大 `25.3×–36.3×`（`11454` 真实梯度 `Q(U)` 预测实测 KL **Spearman `ρ = 0.7784`**，`actual_S16` 为 `actual_R16` 的 `44–59×`）。
  - **5 方法 × 3 种子编程唯一性对照（`11455–11457`, `lr=1e-2`）：** 免校准 `GramOrth` KL 降 **`-30.2%`**（`3/3↓`）、MBPP 方差最紧（**`±0.78%`**）、OOD HumanEval 最高（**`34.55 ± 1.41%`**）。
  - **裁剪依赖消融（`11465`, coding `s1`）：** 去掉裁剪（`gram_clip_inf`）KL 飙升至 **`0.0675`**（HE `31.10%`），证实 GramOrth 与梯度裁剪互补；`s16_only_train` MBPP 最低（`43.19%`）。
  - **56.82B `Qwen4-35B-A3B` 3 种子完整矩阵（`11521–11523`, 修复 `CALIB_SEQS=24`）：** 真实 `r=1.0` 单位范数 Fisher 探针在 `3/3` 种子上均确认 `S16` 达 Haar `R16` 的 **`5.80 ± 3.79×`**（`2.49×–9.93×`，`18.3%` 能量；`S16/orth = 1.29×`）。3 种子在线（`lr=0.08`, 3L）：**`gram_proj_g000`** 取得最低 KL（**`0.0079 ± 0.0019`**, **`−10.6%`**, `2/3↓`）与最高 M500（**`61.25%`**）；`g010` 为 `.0099`（`+11.4%`）/ `60.83%`；`s16_only_train` M500 最低（`58.75%`；所有配对 `p ≥ 0.22`）。*已彻底解决 `11041`/`11437` 的 `CALIB_SEQS=0` 切片 bug。*
- **Paper 2 补充：** `Qwen3-8B` 难题数学 `s3`（`full60 78.0%`, `fp32_ema60 77.0%`, `p=0.383`, 等范数 OOD HE `70.1%`, 净省 `48.05%`）与 1.5B VAE 终点预测诊断（`relL2 0.765` vs 线性外推 `1.088`，功能上仍与 `stop30` 持平）。

## `v0.4.0` 新特性 — `CrossStepGroupAllocator`、3 种子 `43.6%–62.8%` 墙钟前沿与 2 种子 `Qwen3-8B` 难题数学扩展

- **全新单 batch 零额外 launch 成本控制原语（`31/31` 单元测试通过，附可运行示例 `examples/06_online_ema_and_cross_step_alloc.py`）：**
  - `CrossStepGroupAllocator` — 在单次 batched Turn-0 decode 内动态分配 `g_active` / `g_zero_var` 并执行选择性 Turn-1 修复门控（`select_turn1_indices`），彻底消除串行第二阶段 launch 惩罚。
- **3 种子零额外 launch 真实墙钟前沿（`Qwen2.5-Math-1.5B`，`n = 771` MBPP / `n = 492` HE）：**
  - Turn-0 rollout 减少 **`12.7% ± 1.7%`**（`25.4% ± 3.3%` prompt 降采样），Turn-1 修复减少 **`67.6% ± 1.5%`**，真实墙钟净省达 **`54.8% ± 4.0%`**（`fast_ema30`）、**`61.1% ± 1.8%`**（`online_ema20`）与 **`62.8% ± 2.9%`**（`fast_ema24`）。
  - `full60` 在 seed 3 完全崩盘（`MBPP 0.0%`，`100.0%` 截断，`KL = 0.6228`），所有更短视野 / 在线 EMA 臂将其救回（汇总 **`+15.4` 至 `+17.9 pp`**，`p <= 1.9e-15`）。
  - **诚实工程边界：** `online_ema30`（净省 **`43.6% ± 2.6%`**，`MBPP 56.5% ± 1.2%`，截断 `2.2%`，`KL = 0.0880`）仍是方差最低的稳健甜点；`fast_ema30/24` 的激进 Turn-1 封顶在 seed 2 出现**信号饥饿边界**（`KL = 0.0547 / 0.0492`，截断 `30.7% / 33.5%`，`MBPP 52.1% / 50.6%`）；`T = 24` 上 `stop24`（省 `54.4%`，截断 `1.0%`）在 HE r0 上优于 `online_ema24`（`-2.2 pp`，`p = 0.0192`）。
- **2 种子 `Qwen3-8B` 难题数学扩展与 BF16 机制翻转（`n = 1,000` MATH-500 / `n = 524` L4–5 / `n = 328` OOD HE）：**
  - 在 8B 在线 GRPO 中，BF16 在两个种子 `T = 30` 均抹零 **`99.9%`**（`0.9995`）坐标（`cos = 0.728 / 0.695`），将 `alpha_ema` 压至 `0.535 / 0.532`，并在 **seed 2 直接翻转定理 6D 机制判定**（FP32 `0.742 > 0.720` concave vs BF16 `0.532 < 0.720` linear）。
  - `fp32_ema60` 在 MATH-500 取得 **`77.4% ± 0.0%`**（相对 `full60` `75.2% ± 1.4%` **`+2.2 pp`**，`46/24`，`p = 0.0115`），在 Level 4–5 取得 **`67.7% ± 0.3%`**（相对 `full60` **`+3.8 pp`**，`36/16`，`p = 0.0078`；相对 `stop30` **`+3.2 pp`**，`29/12`，`p = 0.0115`），截断更低（`3.8%` vs `4.1%`）、KL 更低（`0.0021` vs `0.0028`）、NLL 更低（`0.6026` vs `0.6032`）、OOD HumanEval 更高（`68.9%` vs `68.0%`）。
  - **KL 漂移边界：** seed 2 低 KL 区间（`~0.002`）下，未缩放的 `fp32_ema60` 显著优于 `fp32_ema60_norm_matched`（MATH-500 **`+2.6 pp`**，`20/7`，`p = 0.0192`；Level 4–5 **`+5.0 pp`**，`16/3`，`p = 0.0044`）。

## 往期 `v0.3.0` — 零 I/O 在线 EMA、自适应探测、FP32 双重几何与 MoE 因果对照

- **全新零开销成本控制原语（`30/30` 单元测试全部通过）：**
  - `OnlineHorizonEMA` — 零磁盘 I/O 内存流式 FP32 前缀 EMA 累加器，基于定理 6D `sqrt(v_K)` 自动选择 `prefix_ema` 或 `norm_matched_ema`。
  - `AdaptiveGroupProbe` — 两阶段 GRPO rollout 控制器（`g_probe -> g_full`），遇到零方差 prompt 立即跳过并实时统计节省比例。

```python
from trace_rl import AdaptiveGroupProbe, OnlineHorizonEMA

ema = OnlineHorizonEMA([10, 20, 30])          # 训练中零磁盘 I/O
probe = AdaptiveGroupProbe(g_probe=2, g_full=4)  # 零方差 prompt 早退
expand_idx = probe.select_expand_indices(stage1_rewards)
selected, info = ema.finalize_horizon_aware(base_state, stop30_state, mode="auto")
```

- **真实大模型精确 FP32 双重几何等范数证明（`Qwen2.5-Math-1.5B`）：** 单位半径 `r = 1.0` 下，方向 Fisher 曲率跨度达 **`64,333×`**（`d_ema = 0.303` vs `d_iso = 4.71e-6`）。`d_bf16_rne_err` 呈反向系统性偏差（`cos = -0.651`，`5,104×` 各向同性），在 `r = 2.0` 下导致 MBPP 崩塌 **`-57.6 pp`**（`1.2%` vs `58.8%`，`p = 2.12e-43`）；而随机舍入误差 `d_bf16_sr_err` 为正交无偏噪声（`cos = 0.000`，`0.6×` 各向同性，`r = 2.0` 下 `+0.0 pp`，`p = 1`）。
- **3 种子等预算精度归因与完整成本账本（`T = 30`，`n = 771` MBPP / `n = 492` HE）：** `fp32_ema30` 取得最低验证 KL（`0.103` vs `full60` `0.316`）与 NLL（`0.755` vs `1.049`），快照版端到端节省 **`46.0%`**（零 I/O 在线版 **`49.3%`**）；强制外推 `fp32_trace_extrap` 在全部 3 个种子上均落后 `stop30`（`HE r2 -2.4 pp`，`p = 0.0428`）；`BF16-SR` 将增量范数膨胀 `2.00×` 并把 `EV` 拉低至 `0.491`，导致仅看 `R²` 的排序反转（`ev · R²` 恢复 `0.928 > 0.818 > 0.490`）。
- **56.8B `Qwen4-35B-A3B` 等范数 MoE 因果对照（`alpha = 50`，完成 13/14 分支）：** 等 `||P_S16 Δ||_F` 范数下，`S16`（`HE 79.7%`）输给全部 3 个独立 Haar 随机 `R16` 基（`100.0% / 98.4% / 98.4%`；合计 **`0/37`**，`p <= 4.88e-4`）；等全量范数 `||Δ||_F` 下，`orth_norm_to_full`（`78.1%`）同时优于 `full_a50`（`62.5%`，`+15.6 pp`，`p = 0.00635`）与 `s16_norm_to_full`（`60.9%`，`+17.2 pp`，`p = 0.00342`）。
- **真实墙钟验证 — 零 I/O 在线 FP32 EMA 与 rollout→墙钟鸿沟（单种子 `Qwen2.5-Math-1.5B`）：** `OnlineHorizonEMA` 实测节省 **`49.4%`** 端到端墙钟时间（EMA 开销仅 `0.8%`，`MBPP 62.6%` 相对 `full60` `+4.3 pp`，**KL 降低 `3.18×`** `0.0936` vs `0.2976`）。串行两阶段 `AdaptiveGroupProbe`（`g=2→4`）跳过 **`70.8%`** 的 prompt（turn-0 rollout `−35.4%` / turn-1 `−36.8%`）并把 `HE r2` 提至 `34.8%`（45 步 `35.4%`），**但**在延迟受限的同步小 batch PyTorch 循环中触发 **`+10.9 s (+61.5%)`** 启动惩罚（`skip=8/8` `17.7 s` → `skip=7/8` `28.6 s`），净节省降至 `38.0%` — 必须配合连续批处理（vLLM/SGLang）或计算受限大模型（如 `56.8B` MoE）使用。
- **已完成 40/40 层 `S16` 原生留出评测**（`n = 43` MBPP val / `n = 64` HE-64，天花板受限，配对 `p = 0.5–1.0`，不作优胜宣称）：`base 86.0% / 96.9%`、`stop3 83.7% / 96.9%`、`s16_trace_3to6 88.4% (2.3% 截断) / 100.0%`、`full6 86.0% (7.0% 截断) / 100.0%`。

---

## 为什么需要 TRACE-RL？

可验证奖励强化学习（RLVR）计算开销高、噪声大，而且在低精度下异常脆弱：

1. **BF16 会静默吞噬微小的 RL 更新。** 在 `Qwen3-8B`（252 个张量、69.5 亿参数）审计中，**89.04%** 的权重坐标在 BF16 舍入后变为精确零，形成严格的**极性零化滤波器**（非零增量中低于 `0.25 ULP` 的占比为 `0.0%`，`>= 0.45 ULP` 的占比为 `100.0%`），抹掉了小权重处 **99.88%** 的平方能量（`s2_frac_on_nz_u = 0.1242%`）。
2. **RL 轨迹会发生静默崩溃。** 在中等或偏弱 KL 正则下继续训练超过 30–60 步可能引发灾难性截断崩溃（例如在 3 个 `KL=0.04` 60 步实验中有 2 个 `MBPP` 跌至 **4.28%–4.67%**，截断率 **89.11%–96.11%**；120 步单次运行 `MBPP` 跌至 **17.12%**，截断率 **96.50%**）。
3. **前缀平均有效的背后是清晰的几何机制。** 对已有快照做流式 **Prefix EMA** 可将正交噪声方差削减 `48.15%`（`K=3`）至 `66.17%`（`K=100`），并与径向收缩存在精确的偏差—方差交叉阈值（定理 6D）。3 种子 `T=30/60/120` 统一视野律证实了随曲率增长从 `PrefixEMA` 到 `NormMatchedEMA` 的机制切换。
4. **MoE 的 RL 更新高度集中在极低维预训练子空间内。** 在 `Qwen4-35B-A3B` MoE（`256` 专家、`H=2048`）上，仅占 `0.195%` 维度的前 4 个静态 Gram 特征方向（`S4`）就捕获了 FP32 主权重增量的 **15.29%**（第 19 层，随机基线的 **78.28&times;**）与 **28.64%**（第 39 层，随机基线的 **146.65&times;**）。

`trace-rl` 将这四项发现封装为轻量化 Python 库与命令行工具（核心仅依赖 `numpy>=1.24` 和 `torch>=2.1`，可选 `safetensors` 与 `transformers`）。

---

## 经核实的成本节省矩阵

以下所有数字均直接取自本地已验证的实验 JSON，同时报告**纯训练节省**与**计入验证扫描的端到端节省**，并诚实标注适用边界。

| 实验场景 | 基线 | TRACE-RL 方法 | 核实结果 | 适用范围 / 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **3 种子 `KL=0.04`，60 步**（`Qwen2.5-1.5B` 代码） | 完整 60 步 GRPO | **TRACE**（30 步早停 + FP32 SNR 外推） | 节省 **42.41% &plusmn; 2.56%**（不含验证扫描）<br>节省 **26.10% &plusmn; 2.99%**（含 SNR 扫描）<br>`MBPP`：**60.31% &plusmn; 2.06%** vs `full60` **57.72% &plusmn; 1.12%**（*p* = 0.0352）<br>`HE r2`：**38.82% &plusmn; 3.07%**（TATS）vs `37.40%` | 不含验证扫描项省略了目标步搜索耗时；含扫描项计入了完整验证集搜索 |
| **3 种子崩溃挽救**（`KL=0.04`，60 步，去噪 vs 外推） | `full60`：`MBPP` **22.70% &plusmn; 31.56%**（截断 **62.00%**；2/3 崩溃） | **`EMA-30`** / **`EMA-60`**（零额外训练步） | `EMA-30`：`MBPP` **59.66% &plusmn; 2.38%**（截断 **3.76%**；相对 `stop30` **+2.85 pp**，*p* = 0.0062）<br>`EMA-60`：`MBPP` **50.97% &plusmn; 10.46%**（截断 **19.07%**；相对 `full60` **+28.27 pp**，*p* = 1.9e-53） | 3 种子汇总下 `EMA-60` 的 `HE r2` 下降 **&minus;3.46 pp**（*p* = 0.0076）；另一组 3 种子 `T=60` 解剖实验显示 `ema60 - full60` 的 HE r2 为 **+3.86 pp**（*p* = 0.00055） |
| **120 步长视野**（`KL=0.04`，单次运行） | `full120`：`MBPP` **17.12%**（截断 **96.50%**） | **TRACE**（30 步早停，选中 `T*=75`） | 节省 **70.63%**（不含验证）/ **60.12%**（含 SNR 扫描）<br>`MBPP`：**55.64%**（相对 `full120` **+38.52 pp**，*p* = 3.1e-23） | **负面副作用：** 由于 `T*=75` 过冲，`HE r0` 相对 `stop30` 下降 **&minus;9.15 pp**（*p* = 0.0007） |
| **30 步 `Qwen3-8B` 代码**（`KL=0.04`，单次运行） | `full30`：`MBPP` **78.21%**（截断 `0.00%`） | **TRACE**（15 步早停，FP32 SNR 外推） | 节省 **16.09%**（不含验证）/ **&minus;40.10%**（含 NVMe 验证扫描）<br>`MBPP`：**77.82%**（差值 &minus;0.39 pp，*p* = 1.0） | **饱和区间：** 基座已达 `78.21%`（0% 截断）；NVMe 扫描耗时（`742.5s`）高于省下的训练时间（`660.4s`） |
| **MoE 子空间**（`Qwen4-35B-A3B`，`56.8B`，`H=2048`） | 完整专家矩阵（`H=2048`，每层 `536.9M` 参数） | **`S16NativeExperts`**（秩-16 Gram 基） | **实测 `127.0&times;` 3 层 FP32 压缩**（`6,442,450,944 B &rarr; 50,724,864 B`；名义 `2048 &rarr; 16`）<br>完整 `&alpha;=50` 因果双分离：`S16` HE **43.8%** vs `orth` **79.7%**（`p = 1.55e-6`），vs `full` **3.1%**（`+40.6 pp`，`p = 2.98e-8`）<br>`S4` 捕获第 39 层 FP32 增量的 **28.64%**（随机基线的 **146.65&times;**） | 40/40 层 `S16` 原生留出评测已完成（天花板受限，`p = 0.5–1.0`）：`s16_trace_3to6` `88.4% / 100.0%` vs `full6` `86.0% / 100.0%` |
| **流式 `PrefixEMA` 内存** | 保存全部 `K` 份检查点 / 全局增量字典 | `streaming_prefix_ema`（`float64` 累加） | **O(1)** 额外全局增量字典开销 | 仅在目标 2D 权重键上保持常数级额外内存 |

> 完整逐种子数据、McNemar 精确检验、KL 相变曲线与诚实失效边界见 [实验结果与局限性](docs/benchmarks/results-and-limitations.md)。

---

## 统一视野律（`horizon_aware_prefix_ema`）

定理 6D 预测了给定观察视野下占优的前缀 EMA 算子：轨迹线性时用 `PrefixEMA`，当曲率越过交叉阈值进入凹区后改用 `NormMatchedEMA`（把 `ema - base` 重标定到 `stop - base` 的全局 Frobenius 范数）。`horizon_aware_prefix_ema(...)` 会自动计算流式 EMA、测量几何量并选择算子：

```python
from trace_rl import horizon_aware_prefix_ema

selected_state, geometry = horizon_aware_prefix_ema(
    base_dict=base_state,
    stop_dict=stop30_state,
    ckpt_paths=["ckpt_10.pt", "ckpt_20.pt", "ckpt_30.pt"],
)
print(geometry["regime"], geometry["selected_operator"], geometry["alpha_ema"])
# -> "linear"   "prefix_ema"       0.668
# -> "concave"  "norm_matched_ema" 0.750
```

| 视野（`3` 种子，`n = 771` MBPP / `n = 492` HE） | 几何量 | 选中算子 | 关键 3 种子配对证据 |
| :--- | :--- | :--- | :--- |
| `T = 30`（线性） | `alpha = 0.668 ± 0.005` | **`PrefixEMA`** | HE r2 相对 `stop30` `+2.85 pp`（`p = 0.029`）；相对 `norm_matched` `+3.46 pp`（`p = 0.0015`） |
| `T = 60`（凹） | `alpha = 0.765 ± 0.013 > 0.728` | 两者持平（`p = 1`） | `ema60 - full60` HE r2 `+3.86 pp`（`p = 0.00055`）；方差削减 `+3.25 pp`（`p = 0.0025`）与回拉 `+3.25 pp`（`p = 0.0015`）持平 |
| `T = 120`（长视野凹） | `alpha = 0.750 ± 0.014 > 0.728` | **`NormMatchedEMA`** | 超过原始 `ema120` HE r0 `+3.25 pp`（`17/1`，`p = 0.000145`）；挽救 `full120` MBPP `+5.32 pp`（`69/28`，`p = 3.80e-5`）；零 OOD 税（`HE r0 +0.00 pp`，`p = 1`；`HE r2 +0.20 pp`，`p = 1`） |

在 `T = 120` 处，`full120` 的 MBPP 为 `56.03% ± 8.80%`（截断 `8.95%`），而 `NormMatchedEMA` 达到 `61.35% ± 2.92%`（截断 `0.52%`）：它消除了径向回拉税（`ema120 - full120` HE r0 为 `-3.25 pp`，`p = 0.0025`），且没有 OOD 代价。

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

## 3 行启用 MoE `S16` `127.0×` 压缩

用冻结的静态 Gram 子空间基（`rank=16`，名义 **128&times;** 输入维度压缩；实测 **127.0&times;** 3 层 FP32 压缩）替换高维 MoE 专家参数更新（`H=2048`）。在 `alpha = 50` 下，完整因果消融展示了双分离：`S16`（`0.78%` 维度）HE **43.8%** vs `orth`（`99.2%` 维度）**79.7%**（`p = 1.55e-6`），vs `full` **3.1%**（`+40.6 pp`，`p = 2.98e-8`）。40/40 层 `S16` 原生训练（`167.8M` 参数，`127.0×` 压缩）已完成 6/6 轮 RLVR 与留出评测（天花板受限，`p = 0.5–1.0`）：`s16_trace_3to6` `88.4% / 100.0%` vs `full6` `86.0% / 100.0%`。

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
    F -- "是" --> G["S16NativeExperts<br/>(实测 127.0x FP32 压缩；40 层 S16 原生已完成 6/6 轮)"]
    F -- "否 (稠密 LLM)" --> H{"是否已有 >= 3 个前缀检查点<br/>且追求零风险去噪?"}
    H -- "是" --> I["horizon_aware_prefix_ema<br/>(线性区 PrefixEMA；凹区 NormMatchedEMA)"]
    H -- "否 / 需预测更远步数" --> J{"是否有 FP32 快照且<br/>长度保护验证集 m >= 100?"}
    J -- "是" --> K["TRACE (Rank1SNRExtrapolator + LengthGuardSelector)<br/>(节省 26%-42%；注意防过冲)"]
    J -- "否" --> L["先采集 FP32 快照<br/>(FP32TrajectoryTracker；避免仅用 BF16 拟合)"]
```

| 场景 | 推荐方法 | 核心收益 | 注意事项 |
| :--- | :--- | :--- | :--- |
| 稠密 RLVR 已有 `{t1..tK}` 快照、尾部不稳定 | `horizon_aware_prefix_ema` / `streaming_prefix_ema` | 正交方差削减 **48.15%–66.17%**；挽救 **2/3** 崩溃的 `full60`；`T=120` 时 `NormMatchedEMA` 带来 HE r0 **+3.25 pp**（`17/1`，`p = 0.000145`）并把 `full120` MBPP 拉回 **+5.32 pp**（`p = 3.80e-5`），零 OOD 税 | `T=30` 线性区应选 `PrefixEMA` 而非等范数（HE r2 `+3.46 pp`，`p = 0.0015`） |
| 稠密 RLVR 想减少训练步数（`KL >= 0.04`） | `Rank1SNRExtrapolator` + `LengthGuardSelector` | 端到端节省 **26.10%–42.41%**（60 步） | 避免 BF16-only 拟合；限制外推步长以防 `HE` 过冲（`T*=75` 时 `HE r0` 降 &minus;9.15 pp） |
| 弱 KL 或无 KL（`beta <= 0.02`） | **停止并校准 KL** | 避免截断悬崖（`beta=0.0` 时 100% 截断） | `beta = 0.03` 边界：截断 `14.79%`，`TRACE` MBPP `60.70%`（HE r2 相对 `full60` `+6.71 pp`，`p = 0.0034`）；默认仍推荐 `beta >= 0.04` |
| 大规模稀疏 MoE（`E >= 64`，各向异性 Gram 谱） | `compute_moe_gram_basis` + `S16NativeExperts` | `H=2048` 实测 **127.0&times;** FP32 压缩；完整 `&alpha;=50` 因果双分离（`S16` HE **43.8%** vs `orth` **79.7%**，`p = 1.55e-6`） | 等范数 3&times;Haar 随机 `R16` 对照优于 `S16`（`0/37`，`p <= 4.88e-4`）；40 层留出评测天花板受限（`p = 0.5–1.0`） |
| 检查小幅 RL 更新是否被低精度吞噬 | `audit_bf16_deadzone` | 量化极性零化率与能量损失 | BF16 中约 `89%` 坐标归零属常见现象，应维护 FP32 主权重 |

深入阅读：[何时使用何种方法指南](docs/guides/when-to-use-what.md)。

---

## 核心图表展示

| | |
| :---: | :---: |
| <img src="assets/fig2_capacity.png" alt="谱容量与方向相关性界" width="100%"><br><sub><b>图 2.</b> 归一化谱不变量与有效维度 `d_eff(Q)`（占总维度 21.67%），解释了为何原始 RL 梯度要达到 <code>&#124;cos&#124;=0.01</code> 需要约 334 万样本。</sub> | <img src="assets/fig3_bf16_filter.png" alt="BF16 极性零化滤波器" width="100%"><br><sub><b>图 3.</b> BF16 极性零化滤波定律（支柱 5）：`Qwen3-8B` 上 89.04% 坐标归零、99.88% 小权重能量被过滤（0.25 ULP 以下占比为 0%）。</sub> |
| <img src="assets/fig4_trace_kl_ema.png" alt="TRACE、KL 悬崖与前缀 EMA" width="100%"><br><sub><b>图 4.</b> KL 相变悬崖、门控秩-1 SNR 外推，以及前缀 EMA 的方差削减与线性/凹漂移交叉点（支柱 6）。</sub> | <img src="assets/fig5_moe_subspace.png" alt="MoE 子空间集中效应与 127 倍因果双分离" width="100%"><br><sub><b>图 5.</b> 刷新后的纯 Arial `Qwen4-35B-A3B` MoE 图：复现的 `S4` 集中度、路由器对齐度，以及完整 `127.0&times;` 因果双分离（`S16` vs `orth` vs `full`）。</sub> |
| <img src="assets/fig2_dual_geom_isonorm.png" alt="真实大模型精确 FP32 双重几何等范数证明" width="100%"><br><sub><b>图 2b.</b> 真实大模型精确 FP32 等范数双重几何：`64,333&times;` Fisher 各向异性与 `r = 2.0` 下 `&minus;57.6 pp` MBPP 崩塌分叉（`d_rne` vs `d_sr`）。</sub> | <img src="assets/fig6_moe_causal_controls.png" alt="等范数与 Haar 随机 MoE 因果对照" width="100%"><br><sub><b>图 6.</b> `Qwen4-35B-A3B` 等范数因果对照（`alpha = 50`）：`S16` 落后 3&times;Haar 随机 `R16`（`0/37`，`p &le; 4.88e-4`）；等范数下 `orth` 优于 `S16` 与 `full`。</sub> |
| <img src="assets/fig7_adaptive_cost_wallclock.png" alt="在线 FP32 EMA 墙钟节省与两阶段探测启动惩罚" width="100%"><br><sub><b>图 7.</b> 真实墙钟验证：零 I/O `OnlineHorizonEMA` 实测省 **`49.4%`**（`KL 3.18&times;&darr;`），串行两阶段 `g=2&rarr;4` 探测存在 `+10.9s (+61.5%)` 启动惩罚。</sub> | <img src="assets/github_cover.png" alt="TRACE-RL 浅色旗舰封面" width="100%"><br><sub><b>封面.</b> TRACE-RL Swiss Ivory `1280&times;640` 旗舰封面（`&minus;46%&ndash;50%` Agentic RL 成本，`64,333&times;` 各向异性，`127&times;` MoE 状态）。</sub> |

---

## 诚实披露：局限性与失败模式

我们把负面结果与失效边界放在显眼位置，帮助你避免无效算力投入：

- **无 KL 崩溃（`beta = 0.00`）。** 在一次 `beta=0.0` 实验中，*全部*分支（`stop30`、`TRACE`、`full60`、`TATS`）均遭遇 **100.0% 截断率**（`MBPP` pass@1 为 `0.00%`）。事后外推无法挽救无 KL 约束的策略崩溃。
- **长视野过冲（`120` 步，`T*=75`）。** 虽然 `TRACE` 节省了 **60.12%** 端到端时间并在 `MBPP` 上大幅超越崩溃的 `full120`（**+38.52 pp**），但激进目标 `T*=75` 导致 `HumanEval r0` 相对 `stop30` 下降 **&minus;9.15 pp**（*p* = 0.00073）、`r2` 下降 **&minus;10.37 pp**（*p* = 0.00049）。
- **饱和模型与扫描开销（`Qwen3-8B`）。** 在 `Qwen3-8B` 上基座 `MBPP` 已高达 **78.21%**（截断 `0.00%`），而通过 NVMe 执行 8B 候选扫描耗时 **742.49 s**，超过了省下的 **660.41 s** 训练时间，使纯训练 **+16.09%** 的收益变为净耗时 **&minus;40.10%**。
- **线性与凹漂移下的 EMA 交叉（定理 6D）。** 在纯线性漂移（`phi(t) = c t`）下，EMA 径向收缩系数 `alpha_ema`（`K=3` 为 `2/3`，`K=6` 为 `7/12`）*严格小于* `sqrt(v_K)`（`0.7201` / `0.6491`），因此纯线性漂移下 EMA 的方差比高于等范数收缩（`1.167&times;` / `1.238&times;`）；只有当漂移曲率超过阈值 `tau*`（`K=3` 为 `0.7282`，`K=6` 为 `0.8207`）时优势才会反转。3 种子统一视野律在实验上同时证实了两种机制（`T=30` `alpha = 0.668 ± 0.005` → `PrefixEMA`；`T=60` `alpha = 0.765 ± 0.013` 与 `T=120` `alpha = 0.750 ± 0.014` → 凹区，`NormMatchedEMA` 消除回拉税）。
- **40 层 MoE 评测范围（`Qwen4-35B-A3B`）。** 40/40 层 `S16` 原生训练（`167.8M` 参数，`127.0×` 压缩）已完成 6/6 轮 RLVR 与留出评测（`base 86.0%/96.9%`、`stop3 83.7%/96.9%`、`s16_trace_3to6 88.4%/100.0%`、`full6 86.0%/100.0%`，`n = 43` MBPP val / `n = 64` HE-64）。结果天花板受限（`p = 0.5–1.0`），不作优胜宣称。在 3 层 `alpha = 50` 等范数因果对照中，`bottom16_norm_to_s16` 因集群窗口关闭未完成（已完成 13/14 分支）。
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
| [MoE 子空间（`S16`）](docs/guides/moe-subspace.md) | 静态 Gram 基、实测 `127.0×` 压缩、支柱 7 理论与 Qwen4 对齐核实 |
| [理论总览（支柱 5–7）](docs/theory/pillars-overview.md) | 定理陈述、常数、蒙特卡洛误差界与 CPU 复现验证 |
| [实验结果与局限性](docs/benchmarks/results-and-limitations.md) | 完整核实表格、McNemar 检验、适用边界与负面结果 |

**可运行示例：**
[`01_quickstart_ema_3lines.py`](examples/01_quickstart_ema_3lines.py) &middot;
[`02_trl_grpo_with_trace.py`](examples/02_trl_grpo_with_trace.py) &middot;
[`03_bf16_deadzone_audit.py`](examples/03_bf16_deadzone_audit.py) &middot;
[`04_length_guarded_extrap.py`](examples/04_length_guarded_extrap.py) &middot;
[`05_moe_s16_128x_compression.py`](examples/05_moe_s16_128x_compression.py) &middot;
[`colab_quickstart.ipynb`](examples/colab_quickstart.ipynb)

**在 CPU 上复现论文理论验证：**
[`benchmarks/reproduce/README.md`](benchmarks/reproduce/README.md) &middot;
[`verify_all_theory_cpu.py`](benchmarks/reproduce/verify_all_theory_cpu.py)

---

## 参与贡献与安全

- 欢迎提交 PR 与 Issue，请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [行为准则](CODE_OF_CONDUCT.md)。
- 安全漏洞报告流程请见 [SECURITY.md](SECURITY.md)。
- 版本变更记录见 [CHANGELOG.md](CHANGELOG.md)。

## 致谢

<p align="center">
  <img src="docs/assets/nini_cat_acknowledgment.svg" alt="致谢 Nini" width="640" />
</p>

特别致谢 **Nini** 🐱 在无数个深夜实验与写作中的温暖陪伴与鼓励。

## 开源协议

`trace-rl` 基于 [Apache License 2.0](LICENSE) 开源。

## 引用方式

如果在研究中使用了 `trace-rl`，请引用配套[技术报告（PDF，42 页）](https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf)及以下开源软件条目（另见 [CITATION.cff](CITATION.cff)）：

```bibtex
@techreport{wang2026tracerl,
  title       = {Dual Geometry, BF16 Quantization, and Horizon-Aware Denoising in RLVR: From Capacity Limits to 56.8B MoE Subspaces},
  author      = {Pengbo Wang},
  year        = {2026},
  month       = dec,
  institution = {TRACE-RL Open-Source Technical Report v0.4.0},
  url         = {https://chronostesis.github.io/trace-rl/assets/trace_rl_technical_report_v1.pdf}
}

@software{chronostesis_trace_rl_2026,
  title  = {trace-rl: Cut Agentic RL and RLVR Rollout Compute with Prefix EMA, TRACE Extrapolation, BF16 Audits, and S16 MoE Subspace Adapters},
  author = {Chronostesis},
  year   = {2026},
  url    = {https://github.com/chronostesis/trace-rl},
  note   = {v0.4.0 (Apache-2.0).}
}
```
