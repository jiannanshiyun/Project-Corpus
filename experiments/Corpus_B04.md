# Corpus-B04 实验数据与结论档案

**Qwen4-35B-A3B · 量化选型 · 40 层全息解剖 · 动态 Top-K · 缓存热替身 · 解耦归一化 · 静态 REAP 剪枝对比**

> **English TL;DR (for global readers & benchmark indexing)**  
> **Corpus-B04** is an exhaustive pure-CPU, low-RAM (4–16 GiB strict RSS) lossy optimization study on **Qwen4-35B-A3B** (40 MoE layers × 256 routed experts, Top-8 + shared expert, 20.27 GiB `Q8_0` PLE offloaded to SSD). Across 37 verified CSV/audit datasets covering 6 quantization variants, 40-layer single-layer KLD scans, 20,480-token 4D router/norm/REAP/cosine telemetry, real-machine 4G–16G throughput, 40-chunk WikiText-2 PPL/KLD, GSM8K-50, and HumanEval-40:
> 1. **Tiered Winner Lineup**: **16 GiB+** → `UD-Q2_K_XL` + `ik_llama.cpp -rtr` (`18.57 t/s d1`, GSM8K `96%`, HumanEval `95%`); **8–12 GiB** → `GSQ-RCO Q3_K` + lossless `token_embd` offload (`11.1–16.3 t/s`, GSM8K `94%`, HumanEval `95%`); **4–6 GiB** → `T-Qwen4 9.8GB` + Corpus v3 + **`HotSub_4G_w24`** (`6.3 t/s` @ 4G / `10.5–10.9 t/s` @ 6G, **0.0 pp loss**: GSM8K `88%` & HumanEval `90%`), **`Combo_124_40L`** (`5.9 / 10.5 t/s`, GSM8K `90%` & HumanEval `90%`), or **`Static_K4 + REF_K2=8`** (`8.7 t/s` @ 4G = **2.02×**, `12.1 t/s` @ 6G, HumanEval `85%`).
> 2. **PPL Blindspot Traps**: Blind backbone requant (`Q3_K-Q4BB`) improves WT2 PPL (`6.79 → 6.73`) yet drops GSM8K **-10 pp** (`94% → 84%`); quantizing SSD-offloaded PLE (`Q8_0 → IQ4_NL`) saves **0 RAM** yet drops GSM8K **-8 pp** (`96% → 88%`).
> 3. **40-Layer Anatomy**: QSA full-attention layers (`mean KLD = 0.01845`) and Gated DeltaNet layers (`0.01857`) have **identical** pruning sensitivity; sensitivity is governed by depth (`L00–L24` high, peaking at `L20 = 0.02785`; `L26–L38` cliff-drops to `0.00921` even as expert output norm `norm0` explodes 8× to `30.85`).
> 4. **Runtime Adaptation Crushes Static Pruning**: On ternary `T-Qwen4`, irreversible static `REAP -25%` delivers almost zero 4G speedup (`4.3 → 4.4 t/s`) while triggering catastrophic docstring-to-code comment-loop collapse (`HumanEval 90% → 0%` WT2-calibrated / `7.5%` multi-domain calibrated), whereas runtime `HotSub` & `Combo_124_40L` keep all 256 experts intact on SSD and deliver `+37%` to `+102%` 4G speedup with `0` syntax errors.

归档日期：`2026-12-30` · 关联前序：[Corpus-B01](Corpus-B01.md)（架构与 PLE 卸载） · [Corpus-B02](Corpus-B02.md)（内存/磁盘/算力全矩阵） · [Corpus-B03](Corpus_B03.md)（S3-FIFO 与非均匀层配额理论上限）

[0. 分档选型总表](#tier) · [1. 实验设计](#method) · [2. 量化与引擎翻盘](#quant) · [3. 能力与 PPL 盲区陷阱](#quality) · [4. 40 层全息解剖](#anatomy) · [5. 4G 有损路线终极对决](#dynk) · [6. 工程踩坑实录](#engineering) · [7. 数据索引与后续](#index) · [附录 A–D 全部 37 份原始资料](#appendix)

---

<a id="tier"></a>

## 0. 一页看懂：纯 CPU 运行 Qwen4-35B-A3B 的最终分档推荐

在严格控制 `Q8_0 PLE`（`20.27 GiB`，卸载至 SSD 按需查表）且不引入 GPU 的前提下，B04 实测收敛出三条清晰的帕累托最优路线：

| 目标可用内存 | 推荐模型 + 运行时 | 实测速度（8c Native / 4c AVX2） | GSM8K-50 | HumanEval-40 | 核心适用场景 |
| --- | --- | --- | ---: | ---: | --- |
| **16 GiB+**（全驻留） | **`UD-Q2_K_XL` + `ik_llama.cpp -rtr`** | **18.57 t/s (d1)** / 11.74 (4c d1) | **96.0%** (48/50) | **95.0%** (38/40) | 内存宽裕时追求逼近 `Q4_K_M` 的满血推理精度 |
| **8–12 GiB**（高端主力） | **`GSQ-RCO Q3_K`（原版主干）+ Corpus v3 + `embd` 卸载** | **11.1 / 14.9 / 16.3 t/s**（8/10/12G） | **94.0%** (47/50) | **95.0%** (38/40) | 8–12G 主流轻薄本主力：比 `UD-Q2` 快 17%–28%，能力几乎无损 |
| **4–6 GiB**（极限保质） | **`T-Qwen4 9.8GB` + Corpus v3 + `HotSub_4G_w24`** | **6.3 t/s (4G 4c)** / **10.5–10.9 (6G 4c)** | **88.0%** (44/50) | **90.0%** (36/40) | **4G 内存零掉分首选**：缓存热池替身路由，双项持平满血 `K=8` |
| **4–6 GiB**（极限保数学） | **`T-Qwen4 9.8GB` + Corpus v3 + `Combo_124_40L`** | **5.9 t/s (4G 4c)** / **10.5 (6G 4c)** | **90.0%** (45/50) | **90.0%** (36/40) | 40 层精细保护敏感层，GSM8K 反超 `K=8` 基线 +2 pp |
| **4–6 GiB**（极速冲刺） | **`T-Qwen4 9.8GB` + `Static_K4 + REF_K2=8`** | **8.7 t/s (4G 4c, +102%)** / **12.1 (6G 4c)** | **76.0%** (38/50) | **85.0%** (34/40) | 激活专家直接砍半 + 解耦归一化，3.77 GiB 内存跑出近 9 t/s 且能正常写代码 |

> **两条绝对红线（B04 实测踩坑总结）**：
> 1. **永远不要压缩卸载在 SSD 上的 PLE（Engram）**：`Q8_0 → IQ4_NL` 省了 0 字节 RAM，却白丢 **8.0 pp** GSM8K；
> 2. **永远不要对已压到三值底线的 `T-Qwen4` 叠加静态结构化剪枝（`REAP` / `HOPE`）**：4G 下几乎零加速（`+2.3%`），却会让零样本写代码退化为注释复读死循环（HumanEval `90% → 0%–7.5%`）。

---

<a id="method"></a>

## 1. 实验设计、硬件平台与严格控制变量

- **测试平台**：ModelScope DSW-CPU（Intel Xeon Platinum 8369B，8 vCPU = 4 物理核 8 线程，32 GB RAM，无 swap，NVMe 盘）；同时用纯 AVX2 编译（严格校验 `AVX2_ZMM_COUNT = 0`，禁用所有 AVX-512 指令）模拟消费级 4 核轻薄本。
- **严格纯 CPU 与编译校验**：全部二进制均以 `-DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF` 编译；`ternarynet-llama.cpp` 均验证 `repack.cpp` 存在 `REPACK_CALLERS=2` 处 `corpus_tn_skip_repack_alloc` 跳过重排分配，避免 RSS 虚高。
- **统一 PLE 底座**：除受控 `Q4 PLE` 消融组外，所有模型统一通过符号链接挂载同一份 **`20.266 GiB Q8_0 PLE`**（`unsloth/Qwen4-35B-A3B-GGUF` `UD-Q8_K_XL` shard 2），彻底剥离 PLE 精度差异对路由专家和主干评测的干扰。
- **统一质量基准**：
  - **WikiText-2 PPL & KLD**：标准 `1,289,123` 字节 `wiki.test.raw`，`-c 512 --chunks 40`（20,480 token）；单层 40 层扫描用 `--chunks 10`（5,120 token）；
  - **GSM8K-50**：50 题完整评测集（`AI-ModelScope/gsm8k` 校验 50/50 标准答案），贪心采样 `temp=0`；
  - **HumanEval-40**：40 题 Python 算法补全（`opencompass/humaneval`），贪心采样 `temp=0`，统一干净 stop-token 集合与顶层缩进提取（所有非 REAP 模型均实现 **0 `SyntaxError`**）。

---

<a id="quant"></a>

## 2. 量化路线大横评：张量审计、引擎翻盘与 `token_embd` 卸载


### 2.1 五套模型体积与底层张量审计

| 模型版本 | 主分片大小 | 固定主干 | 路由专家（41 层） | 核心路由张量格式 | 单专家平均大小 |
| --- | ---: | ---: | ---: | --- | ---: |
| `UD-Q4_K_M`（对照） | `22.04 GiB` | `~2.76 GiB` | `~19.28 GiB` | `Q4_K / Q5_K` 混合 | `~1.88 MiB` |
| **`GSQ-RCO Q3_K`** | `15.47 GiB` | `~2.69 GiB` | `~12.78 GiB` | `Q3_K` 路由 + 高精主干 | `~1.40 MiB` |
| **`UD-Q2_K_XL`**（Unsloth） | `15.05 GiB` | `2.26 GiB` | `12.78 GiB` | **0 个 2-bit 张量！**实为 `IQ3_XXS(7.66G)+IQ3_S(2.58G)+IQ4_XS(2.13G)+Q4_K(0.42G)` | `~1.25 MiB` |
| `GSQ-RCO IQ3_XXS` | `~13.8 GiB` | `~2.1 GiB` | `11.70 GiB` | `IQ3_XXS` | `~1.14 MiB` |
| **`T-Qwen4 9.8GB`**（TernaryNet） | `10.29 GiB` | `1.75 GiB` | **`8.534 GiB`** | 81% `lo_tier`（`gate/up` **`1.69 bpw`** 三值 + `down` `2.50 bpw`）；19% `hi_tier`（全 `2.50 bpw`） | **`0.75–0.96 MiB`** |

> **关键审计发现**：社区热度最高的 Unsloth `UD-Q2_K_XL` 虽然名字叫 `Q2`，但逐张量审计（[audit_q2_control.txt](#raw_audit_q2_control_txt)）显示它**没有任何 2-bit 张量**，本质上是经过高强度 `imatrix` 标定的 `IQ3_XXS / IQ3_S / IQ4_XS` 混合量化；这也是它在能力上能直接叫板 `UD-Q4_K_M`、体积却仍高达 `15.05 GiB` 的根本原因。*(注：Unsloth 于 2026-12-28 发布了 `UD3.5` 更新，进一步把 `UD-Q2_K_XL` KLD 从 `0.0289` 压至 `0.0271` 约 -6%，底层张量格式和大小不变，本报告结论继续成立且更有利。)*

### 2.2 引擎决定生死：`UD-Q2_K_XL` 换 `ik_llama.cpp -rtr` 直接提速 2.95×

原版 `llama.cpp` 对 `IQ3_XXS / IQ3_S` 的 CPU 解包内核效率偏低，导致 `UD-Q2_K_XL` 即使在 28G 全驻留下也只有 `6.1 / 6.3 t/s (d1)`。切换到 **`ik_llama.cpp -rtr`（runtime repack）** 并接入 Corpus 引擎后（10/10 跑次输出与基线 `EXACT` 逐比特一致）：

| 运行环境 / 内存预算 | `UD-Q2_K_XL`（原版 `llama.cpp`） | `UD-Q2_K_XL`（`ik_llama.cpp -rtr`） | `GSQ-RCO Q3_K`（+ `embd` 卸载） | `T-Qwen4 9.8GB`（+ `embd` 卸载） |
| --- | ---: | ---: | ---: | ---: |
| **28 GiB 全驻留**（8c / `d1`） | `6.1` / `6.3 t/s` | **`12.70` / `18.57 t/s`** (**2.95×**) | `10.2` / `17.0 t/s` | `17.1` / `18.7 t/s` |
| **12 GiB**（8c `d1`） | — | `13.98 t/s` | **`16.3 t/s`** | —（10G 已达 `20.7`） |
| **10 GiB**（8c `d1` / `none`） | `6.8 t/s` | `11.66 t/s` | **`14.9 t/s`** | **`20.7 t/s`** (`none`) |
| **8 GiB**（8c `none` / `d1`） | `5.6 t/s` | `8.75` / `9.49 t/s` | **`11.1 t/s`** (`none`) | **`17.1 t/s`** (`none`) |
| **6 GiB**（8c `none`） | `4.1 t/s` | `5.82 t/s` | **`6.3 t/s`** | **`12.9 t/s`** |
| **8 GiB 4c AVX2**（`none` / `d1`） | `5.8 t/s` | `6.60` / `8.37 t/s` | `7.6 t/s` | **`12.2 t/s`** |

- **28 GiB 全驻留**：`UD-Q2_K_XL + ik -rtr` 以 **`18.57 t/s (d1)`** 反超 `GSQ-RCO Q3_K`，加之 `96% GSM8K / 95% HE`，确立 **16G+ 大内存之王**地位；
- **8–12 GiB 甜点区**：`GSQ-RCO Q3_K` 凭借更规整的 `Q3_K` SIMD 内核与无损 `token_embd` 卸载，依然比 `UD-Q2_K_XL + ik -rtr` **快 17%–28%**（8G `11.1 vs 8.75`、10G `14.9 vs 11.66`、12G `16.3 vs 13.98`）；
- **无损 `token_embd` 懒读卸载的巨大红利**：把只占解码阶段极低查表带宽、却霸占常驻内存的词表嵌入层卸载到盘上后，`GSQ-RCO Q3_K` 8G 从 `8.5 → 11.1 t/s`（**+30.6%**），`T-Qwen4` 6G 从 `9.7 → 12.9 t/s`（**+33.0%**）、8G 从 `12.2 → 17.1 t/s`（**+40.2%**）、10G 冲上 **`20.7 t/s`**，且 **0 精度损失**（`EXACT` 逐比特一致）！

---

<a id="quality"></a>

## 3. 六模型受控能力基准与两大“PPL 盲区”负结果


所有 6 组模型均在完全一致的 40-chunk WT2、GSM8K-50、HumanEval-40 套件下完成测量（[b04_quality_ppl_kld.csv](#raw_b04_quality_ppl_kld_csv)、[b04_quality_gsm8k_50.csv](#raw_b04_quality_gsm8k_50_csv)、[b04_quality_humaneval_40.csv](#raw_b04_quality_humaneval_40_csv)）：

| 模型配置 | 主模型 + PLE | WT2 PPL (40c) | Mean KLD | Top-1 吻合 | GSM8K-50 | HumanEval-40 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`UD-Q4_K_M` + `Q8_0 PLE`**（满血参照） | `22.04 + 20.27 GiB` | `6.4952 ± 0.1688` | `0.0000` | `100.00%` | **`48/50 (96.0%)`** | **`38/40 (95.0%)`** |
| `UD-Q4_K_M` + `IQ4_NL PLE`（⚠️ 陷阱 2） | `22.04 + 10.73 GiB` | `6.5408 ± 0.1705` | `0.0337` | `92.91%` | **`44/50 (88.0%)`** (**-8.0 pp!**) | `39/40 (97.5%)` |
| **`UD-Q2_K_XL`** + `Q8_0 PLE` | `15.05 + 20.27 GiB` | **`6.1650 ± 0.1529`** | — | — | **`48/50 (96.0%)`** | **`38/40 (95.0%)`** |
| **`GSQ-RCO Q3_K`** + `Q8_0 PLE` | `15.47 + 20.27 GiB` | `6.7923 ± 0.1803` | `0.0000`* | `100.00%`* | **`47/50 (94.0%)`** | **`38/40 (95.0%)`** |
| `Q3_K-Q4BB`（重压主干，⚠️ 陷阱 1） | `13.62 + 20.27 GiB` | `6.7259 ± 0.1753` | `0.1035`* | `87.09%`* | **`42/50 (84.0%)`** (**-10.0 pp!**) | `37/40 (92.5%)` |
| **`T-Qwen4 9.8GB`** + `Q8_0 PLE` | `10.29 + 20.27 GiB` | `6.8261 ± 0.1742` | `0.3366`* | `78.34%`* | **`44/50 (88.0%)`** | **`36/40 (90.0%)`** |

*(\*注：`Q3_K-Q4BB` 与 `T-Qwen4` 的 KLD 以原版 `GSQ-RCO Q3_K` 为参考基线；`UD-Q4_K_M-Q4PLE` 以 `UD-Q4_K_M-Q8PLE` 为参考基线。)*

### 两大实锤负结果（PPL 盲区法则）
1. **负结果 1 — 盲目重压固定主干（`Q3_K-Q4BB` & `IQ3_XXS-Q4BB`）**：把 `GSQ-RCO Q3_K` 的未标定固定主干（注意力 + 共享专家）强压到 Q4 省出了 `1.85 GiB` 内存，8G 速度从 `11.1` 涨到 `13.8 t/s`，甚至 **WT2 PPL 还“看起来更好了”（`6.792 → 6.726`）**——但一上多步数学推理 **GSM8K 暴跌 `-10.0 pp`（`94% → 84%`）**！在 `IQ3_XXS-Q4BB` 上甚至还因为非对称内核重排导致速度倒退。**结论：绝对不要无标定重压主干，省内存交给无损 `token_embd` 卸载。**
2. **负结果 2 — 量化 SSD 上的 PLE（`Q8_0 → IQ4_NL`）**：同样模型主体下，仅把 PLE 从 `Q8_0 (20.27 GiB)` 换成 `IQ4_NL (10.73 GiB)`，WT2 PPL 几乎纹丝不动（`+0.045`, `KLD=0.034`），却让 **GSM8K 直接暴跌 `-8.0 pp`（`96% → 88%`）**！因为 Corpus 已将 PLE 卸载在 SSD 上，量化它**节省的 RAM 严格等于 0**，纯属白亏推理能力。

---

<a id="anatomy"></a>

## 4. Qwen4-35B-A3B 40 层全息解剖：为什么纯概率剪枝会翻车？

为了避免拍脑袋设计动态 Top-K，我们在 `T-Qwen4 9.8GB` 上对 **40 层 × 20,480 WT2 token（819,200 次路由观测 + 204,800 个专家输出向量）** 做了 4D 高精度探针采集（[b04_dynk_probe_wt2_layers.csv](#raw_b04_dynk_probe_wt2_layers_csv)），并逐层单独将第 `L` 层从 `K=8` 降至 `K=4` 扫描全部 40 层 KLD 敏感度（[b04_dynk_40layer_sens.csv](#raw_b04_dynk_40layer_sens_csv)）。


### 四个颠覆直觉的核心结构发现
1. **Top-8 路由分布高度平坦 + 专家输出近乎正交**：
   - 40 层平均归一化熵 `h_norm = 0.9649`，Top-8 权重均值仅从 `w0 = 22.5%` 缓降到 `w7 = 8.4%`（`[22.5, 16.0, 13.1, 11.4, 10.3, 9.5, 8.9, 8.4]%`），**根本没有陡峭的“肘部拐点”**；
   - 同层被同时激活的 8 位专家输出向量平均余弦相似度仅为 **`cos_mean = 0.0265`**（深层 `L25–L35` 低至 `0.008–0.012`），说明这 8 个微专家在干完全正交的不同子任务；
   - 不过加上输出模长后，REAP 贡献度 `w_r · ||out_r||_2` 呈现显著 **4.5× 衰减**（`reap0 = 2.04 → reap7 = 0.45`），证明裁剪**尾专家（Rank 5–8）**依然具备充分物理依据。
2. **QSA 全注意力层与 DeltaNet 层的剪枝敏感度几乎完全一致**：
   - 10 层 QSA（`L03, L07, …, L39`）平均单层 KLD = **`0.018448`**；
   - 30 层 Gated DeltaNet 平均单层 KLD = **`0.018569`**；
   - 两者在统计上**毫无差别**——决定 MoE 专家裁剪敏感度的不是注意力机制，而是**层深度位置**。
3. **深层“模长暴涨 × 敏感度断崖下跌”的大解耦**：
   - **高敏区（`L00–L24`）**：单层 KLD 普遍处于 `0.018–0.028`，三大最高峰出现在 **`L20 (0.02785)`**、**`L24 (0.02508)`**、**`L14 (0.02508)`**，入口 `L00–L03` 也在 `0.0234–0.0250`；
   - **超耐剪区（`L26–L38`）**：跨过 `L25` 后，单层 KLD 断崖式暴跌至 **`0.0092–0.0156`**（最低 **`L29 = 0.00921`**, Top-1 吻合 `95.8%`），仅出口 `L39 (0.01742)` 略微翘尾；
   - **最反直觉的现象**：恰恰是从 `L22` 开始，专家输出模长 `norm0` 从浅层的 `2.5–5.9` **暴涨 4–8 倍**（`L22 = 15.8`、`L26 = 29.2`、`L39 = 30.9`）——这说明深层残差流本身已经极大，单个尾专家的绝对模长虽大，但相对残差流的增量微乎其微，因此 **不能仅凭输出模长大小来给层分配 `K`**，必须以真实 KLD 敏感度为准！
4. **单层与打包剪枝的次可加性 + `is_hi_tier` 的弱相关性**：
   - 单独剪 `L00` 的 KLD 为 `0.0236`，而把 `L00–L04` 五层打包一起剪仅为 `0.0435`（远小于 `5 × 0.023`），说明按 5 层粗打包会低估浅层单层保护价值；
   - `T-Qwen4` 自带的 5-level `hi_tier` 专家（1,982/10,240）虽平均命中频次高 `+70%`，但逐专家与单专家 REAP 贡献的皮尔逊相关性只有 **`r = +0.084`**（远低于平均路由权重与 REAP 的 `r = +0.365`），不足以直接替代在线路由信号。

---

<a id="dynk"></a>

## 5. 4–6 GiB 极低内存有损路线终极对决：动态适应全面碾压静态剪枝

在 `T-Qwen4 9.8GB` 上，我们把社区和 2025–2026 前沿论文的 **四大类有损加速机制** 全部落进同一个 C++ 引擎（`corpus_tn_hybrid.cpp` v3，纯 CPU 校验 `AVX2_ZMM_COUNT=0`），在 **4G（严格 `3.77–3.81 GiB` RSS）** 和 **6G（`6.04–6.13 GiB` RSS）** 真 4 物理核 AVX2 下正面硬刚：


### 5.1 全套实测总表（速度来自 [b04_dynk_finale_speed_clean.csv](#raw_b04_dynk_finale_speed_clean_csv) & [b04_dynk_speed.csv](#raw_b04_dynk_speed_csv)；能力来自 [b04_dynk_finale_ppl.csv](#raw_b04_dynk_finale_ppl_csv)、[b04_dynk_finale_tasks.csv](#raw_b04_dynk_finale_tasks_csv)、[b04_dynk_reap_mix_closure.csv](#raw_b04_dynk_reap_mix_closure_csv)）

| 路线类别 | 方案名称 | 4G 速度（4c AVX2） | 4G 冷读量 | 6G `std` / `4dom` | WT2 PPL (40c) | WT2 KLD | GSM8K-50 | HumanEval-40 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **无损基线** | `Base_K8` | `4.3 t/s` (`1.00×`) | `7.065 GiB` | `9.2` / `9.5` | `6.640` | `0.0000` | `44/50 (88.0%)` | `36/40 (90.0%)` |
| **朴素基线** | `Static_K6`（全层固定 K=6） | `6.5 t/s` (`+51%`) | `4.763 GiB` | `10.4` / `10.5` | `7.101` | `0.0889` | `39/50 (78.0%)` | `35/40 (87.5%)` |
| **纯路由阈值** | `Dir2_TopP`（`τ=0.79`） | `6.7 t/s` (`+56%`) | `4.592 GiB` | `10.4` / `10.4` | `7.146` | `0.0954` | `40/50 (80.0%)` | `35/40 (87.5%)` |
| **纯路由阈值** | `Dir2_Elbow`（Harvard 肘部法） | — | — | `11.0` / — | `8.344` | `0.3030` | —（崩塌） | — |
| **1+2+4 动态** | `Combo_124`（8 段激进动态） | **`7.0 t/s`** (`+63%`) | `4.398 GiB` | `10.1` / `10.3` | `6.944` | `0.0604` | `43/50 (86.0%)` | `35/40 (87.5%)` |
| **1+2+4 动态** | **`Combo_124_40L`**（40 层精细动态） | **`5.9 t/s`** (`+37%`) | `5.208 GiB` | **`10.5`** / `10.4` | `6.885` | **`0.0434`** | **`45/50 (90.0%)`** | **`36/40 (90.0%)`** |
| **1+2+4 + 校准** | `Combo_124_40L_4G + REF_K2=8` | `5.9 t/s` (`+37%`) | `5.182 GiB` | — | `6.600`* | `0.0804`* | `42/50 (84.0%)` | **`37/40 (92.5%)`** |
| **热池替身** | **`HotSub_4G_w24`**（PSR / MoE-CORE） | **`6.3 t/s`** (`+47%`) | `4.958 GiB` | **`10.5`** / **`10.9`** | **`6.746`** | `0.0506` | **`44/50 (88.0%)`** | **`36/40 (90.0%)`** |
| **热池替身+** | **`HotSub_Drop_4G_w24`**（替身+兜底丢） | **`6.5 t/s`** (`+51%`) | `4.655 GiB` | — | `6.770` | `0.0555` | — | — |
| **解耦归一化** | `Static_K4`（无校准，对照） | — | — | — | `8.676` | `0.3388` | —（崩塌） | — |
| **解耦归一化** | **`Static_K4 + REF_K2=8`**（`arXiv:2609.04575`） | **`8.7 t/s`** (**`+102%`**) | **`3.101 GiB`** | **`12.1`** / — | `7.179` | `0.1504` | `38/50 (76.0%)` | **`34/40 (85.0%)`** |
| **静态剪枝** | `REAP_25pct`（WT2 标定，-25%） | `4.4 t/s` (`+2%`) | `6.967 GiB` | `10.1` / — | **`6.626`** | **`0.0150`** | `34/50 (68.0%)` | **`0/40 (0.0%)`** ⚠️ |
| **静态剪枝** | `HOPE_approx_25pct`（WT2 协同，-25%） | — | — | — | `6.632` | `0.0157` | `32/50 (64.0%)` | **`0/40 (0.0%)`** ⚠️ |
| **静态剪枝** | `REAP_25pct_mix`（WT2+4dom 多域，-25%） | `~4.4 t/s` | — | — / `10.5` | `6.661` | `0.0293` | **`43/50 (86.0%)`** | **`3/40 (7.5%)`** ⚠️ |
| **静态剪枝** | `REAP_50pct`（WT2 标定，-50%） | `5.2 t/s` (`+21%`) | `5.800 GiB` | `12.2` / — | `6.729` | `0.0605` | `22/50 (44.0%)` | **`0/40 (0.0%)`** ⚠️ |

*(\*注：`Combo_124_40L_4G` 的 PPL 列记录的是 `k2=12` 的 `6.600 / KLD 0.0804`，任务表自动选用了 KLD 最优的 `k2=8`。)*

### 5.2 五条最硬核的机理解析

1. **缓存热池替身（`HotSub_4G_w24`）—— 4G 档“零掉分”综合冠军**：
   - 受 *Cache-Conditional Experts (2025)* 与 *Prefetch-Steered Routing (PSR, 2026.10)* 启发，当 Rank 5–8 尾专家发生 SSD 冷读 miss 时，**不直接扔掉，而是从 Top-9~24 候选中拉一位已在 RAM 热池里的专家 0 毫秒顶班**（绑定确定性逻辑缓存，保证输出 100% 可复现）。
   - 实测在 40-chunk WT2 上完成 **`994,403`** 次热替代后，4G 速度冲上 **`6.3 t/s`（`+46.5%`）**（配合兜底丢弃 `HotSub_Drop` 达 **`6.5 t/s`, `+51.2%`**），6G `4dom` 跑出全场非砍半最高 **`10.9 t/s`**，且 **GSM8K `88.0%` + HumanEval `90.0%` 与满血 `Base_K8` 严格 0.0 pp 持平**！
2. **40 层精细动态 Top-K（`Combo_124_40L`）—— 反超基线的数学保真王者**：
   - 把粗糙的 8 段配额升级为逐层 40 维敏感度表（严格保护 `L00–L24` 尤其是 `L00, L14, L20, L24`，放开 `L26–L38`），6G 档 KLD 从 `0.0604` 再压到 **`0.0434`**，**GSM8K 直接涨到 `45/50 (90.0%)` 反超满血 `K=8`**；4G 档叠 `REF_K2=8` 更是打出 **`37/40 (92.5%)` HumanEval**。若更偏重 4G 绝对速度而非极致数学保真，8 段激进版 `Combo_124` / `Dir4_Cache` 可把 4G 推至 **`7.0–7.1 t/s`（`+59%–61%`）**（GSM8K `86%`、HE `87.5%`）。
3. **2026.09 新论文解耦参考归一化（`arXiv:2609.04575`）—— 6 行 C++ 救活“激活专家砍半”**：
   - 朴素地把 `K=8` 砍半到 `Static_K4` 时，`llama.cpp` 默认的 `weights / sum_kept` 会把残余 4 位专家的输出增益过度放大，导致 PPL 崩到 `8.676`、KLD 飙到 `0.3388`；
   - 在 `GGML_OP_DIV` 后追加 6 行代码，把归一化分母解耦为更大参考集 `sum_{k2}`：仅用 **`k2=8`**（保持原 Top-8 质量分母不放大），**KLD 直接暴跌 55.6%（`0.3388 → 0.1504`）**、PPL 救回 `-1.50`（`7.179`），4G 速度直接 **翻倍至 `8.7 t/s`（`+102.3%`, 冷读从 `7.07G` 压到 `3.10G`）**、6G 冲上 **`12.1 t/s`**，且保住 **`85.0%` HumanEval (`34/40`, 0 语法错)**！
   - 同时独立验证了该论文的重要发现：**PPL 最优的 `k2=12`（`PPL=7.133`）与 KLD 最优的 `k2=8`（`KLD=0.1504`）并不一致**，再次印证不能只看 PPL 调 MoE 压缩参数。
4. **静态结构化剪枝（`REAP` / `HOPE`）的双重滑铁卢 + 原始样本铁案**：
   - **第一重败因（物理速度无效）**：4G 下 `REAP_25pct` 几乎没有提速（`4.3 → 4.4 t/s`, `+2.3%`），因为即使永久删掉 25% 专家，每 token 仍激活满额 `avg_k = 8.0`，4G 冷读量仍高达 `6.967 GiB`（仅少 `0.10 GiB`）。
   - **第二重败因（标定域灭绝 + 代码注释死循环退化）**：
     - 纯 WT2 散文标定的 `REAP_25pct` 看似极其完美（`WT2 PPL = 6.626 < Base 6.640`, `KLD = 0.0150`），但跨探针验尸发现：WT2 中 `sel_count == 0` 的 714 个专家里有 **439 个（61.5%）在 4 域任务中高度活跃**，WT2-REAP 永久截肢了 **22.66% 的多域激活流量（含 103 个重度专家）**，导致 GSM8K 暴跌到 `68%`、HumanEval 归零 `0/40`；
     - 改用 WT2 + 4dom 联合标定的 **`REAP_25pct_mix`** 后，误删多域流量骤降 12.2× 至 **`1.85%`**（重度专家误删 `103 → 0`），**GSM8K 立刻暴涨 `+18.0 pp` 救回 `43/50 (86.0%)`**，因果铁证无懈可击——然而 **HumanEval 仍仅 `3/40 (7.5%)`**！
     - 调出原始生成日志（[b04_reap_he_samples.txt](#raw_b04_reap_he_samples_txt)）真相大白：在已经量化至 `1.69 bpw` 三值底线的 `T-Qwen4` 上再永久切除 25% 专家，破坏了 docstring 到可执行 Python 代码的跃迁与破环专家，导致模型一进函数体就卡死在 `# ...` 注释复读死循环中（例如 `REAP_25pct_mix` 在 `HumanEval/1` 连续吐出 `# 5. Space complexity: O(n) \n # 6. Space complexity: O(n) ... # 38. Space complexity: O` 直到打满 512 token）！而**保留全部 256 位专家、仅在运行时动态剪枝/热替身**的方案无一触发此退化（0 语法错、`85%–92.5%` 通过率）。
5. **HOBBIT 混合精度冷副本的物理适用边界**：
   - `T-Qwen4` 81% 专家的 `gate/up` 已是 **`1.69 bpw`**，逼近三值信息论极限（$\log_2 3 \approx 1.585\text{ bpw}$），即使把 `down`（`2.50 bpw`）也降到三值，单专家仅省 **`13.8%`** 冷读字节且仍付 100% 随机 IOPS 与 CPU 算力，严格劣于直接砍掉 100% 尾专家冷读的 `HotSub` / `Combo_124`；
   - HOBBIT（热池维持高精度，冷读尾专家改读低精副本）真正成立的物理区间是 **8–12 GiB `GSQ-RCO Q3_K`**（单专家 `1.40 MiB → ~0.75 MiB` 可砍 **46%** 冷读体积），留作高端线后续可选工程扩展。

---

<a id="engineering"></a>

## 6. 透明工程踩坑与校验记录

为了保证结论 100% 可复现、不藏任何数据瑕疵，以下关键工程异常与修复全部留档：

1. **`repack.cpp` CRLF 补丁失效导致 RSS 飙至 18.6 GiB**：`ternarynet_qwen4.tar.gz` 源码含 Windows CRLF 行尾，未剥 `\r` 直接 `patch` 导致 `corpus_tn_skip_repack_alloc` 调用点为 0；统一 LF 转换后校验 `REPACK_CALLERS=2`，4G/6G 严格控在 `3.77–3.81 GiB` / `6.04–6.13 GiB`。
2. **`CORPUS_TN_EXPORT_GGUF` 缺失导致 0 层空冷包**：导出三值分组 `T-Qwen4` 冷包必须同时传 `CORPUS_TN_EXPORT_PACK` 与 `CORPUS_TN_EXPORT_GGUF`，校验生成 `layers=41`、`8.534 GiB` 完整冷包。
3. **`taskset -c 0-3` 超线程错绑事故（已复测修正）**：初版终局速度脚本误将 `-t 4` + 异步 I/O 线程绑在 `cpu0–3`（经 `/sys/.../thread_siblings_list` 查明仅对应 **2 个物理核** `0-1, 2-3`），导致 `b04_dynk_finale_speed.csv` 吞吐腰斩且异步隐藏率 `hidden_pct` 饿死到 `0.0%`；移除错误绑核后重跑全部 17 点（[b04_dynk_finale_speed_clean.csv](#raw_b04_dynk_finale_speed_clean_csv)），`Base_K8` 4G 锚点严丝合缝回到 `4.3 t/s`（与前测 `4.4 t/s` 一致）、`hidden_pct` 恢复至 `5.7%–16.2%`。
4. **HumanEval 原始补全截断修复**：初测无 stop-token 导致 `UD-Q4_K_M` 出现多个尾部 `SyntaxError`（31/40）；统一规范 Python stop-token 与顶层缩进提取后，所有非 REAP 模型均降至 **0 `SyntaxError`**（`UD-Q4_K_M` 恢复至 `38/40 = 95.0%`）。

---

<a id="index"></a>

## 7. 本地原始数据档案索引 & B05/B06 路线预告

全部 37 份原始 CSV、张量审计与生成样本均归档于本地 `b04_results/` 目录：
- **张量审计**：`audit_tqwen4.txt`, `audit_q2_control.txt`, `audit_gsqrco_q3k_q4bb.txt`, `audit_gsqrco_iq3xxs.txt`, `audit_gsqrco_iq3xxs_q4bb.txt`
- **量化与卸载速度矩阵**：`b04_v3_tqwen4.csv`, `b04_v3_q3k.csv`, `b04_m1_tqwen4_embd_offload.csv`, `b04_m2_q3k_embd_offload.csv`, `b04_m2_q3k_q4bb.csv`, `b04_m3_iq3xxs_corpus.csv`, `b04_m3_iq3xxs_q4bb.csv`, `b04_m4_q2_speed.csv`, `b04_m4_q2_ik_rtr.csv`
- **六模型能力基准**：`b04_quality_ppl_kld.csv`, `b04_quality_gsm8k_50.csv`, `b04_quality_humaneval_40.csv`
- **4D 探针、40 层扫描与有损对决**：`b04_dynk_probe_wt2_layers.csv`, `b04_dynk_layer_sens.csv`, `b04_dynk_40layer_sens.csv`, `b04_dynk_40layer_config.json`, `b04_dynk_quality_ppl.csv`, `b04_dynk_gsm8k_humaneval.csv`, `b04_dynk_speed.csv`, `b04_dynk_finale_ppl.csv`, `b04_dynk_finale_speed_clean.csv`, `b04_dynk_finale_tasks.csv`, `b04_dynk_reap_mix_closure.csv`, `b04_reap_he_samples.txt`
- **图表渲染源码与 2× 高清输出**：`qwen4_analysis/render_b04_charts.py` → `docs/charts_b04/b04_fig{1..4}_*.{svg,png}`

### 后续路线
- **Corpus-B05（长上下文与 KV Cache 优化）**：面向 32K–256K+ 长上下文场景，评估 10 层 QSA KV Cache 量化（`Q8_0 / Q4_0`）与 SSD 分级卸载（DeltaNet 线性状态恒定显存天然友好）。
- **Corpus-B06（投机解码深化）**：探索 **DFlash-2 / 块级并行草稿投机解码** 与 Corpus 热池的协同，突破纯 CPU 批量验证的冷读放大瓶颈。

---

<a id="appendix"></a>

## 附录 A　5 份模型张量审计原件

<a id="raw_audit_tqwen4_txt"></a>

### `audit_tqwen4.txt`（17 行 · 1,680 B）

```text
FILE: /tmp/b04/models/tqwen4/T-Qwen4-35B-A3B-9.8GB-00001-of-00002.gguf
SIZE_BYTES: 11052561504 (10.294 GiB)
GGUF_VER: 3 TENSORS: 1073 DATA_START: 11066976
FIXED_BACKBONE_BYTES: 1878414848 (1.749 GiB)
ROUTED_EXPERTS_BYTES: 9163079680 (8.534 GiB)
FIXED_TYPES: F32=0.009GiB, F16=0.039GiB, Q8_0=0.052GiB, I32=0.001GiB, BF16=0.000GiB, 66=1.582GiB, 68=0.066GiB
ROUTED_TYPES: Q8_0=0.797GiB, 64=4.335GiB, 67=3.402GiB

SAMPLE_LAYERS:
  L00: down:64 dims=(512, 2048, 256) exp=320KiB | gate:67 dims=(2048, 512, 200) exp=216KiB | gate_hi:64 dims=(2048, 512, 56) exp=320KiB | up:67 dims=(2048, 512, 200) exp=216KiB | up_hi:64 dims=(2048, 512, 56) exp=320KiB
  L01: down:64 dims=(512, 2048, 256) exp=320KiB | gate:67 dims=(2048, 512, 200) exp=216KiB | gate_hi:64 dims=(2048, 512, 56) exp=320KiB | up:67 dims=(2048, 512, 200) exp=216KiB | up_hi:64 dims=(2048, 512, 56) exp=320KiB
  L20: down:64 dims=(512, 2048, 256) exp=320KiB | gate:67 dims=(2048, 512, 213) exp=216KiB | gate_hi:64 dims=(2048, 512, 43) exp=320KiB | up:67 dims=(2048, 512, 213) exp=216KiB | up_hi:64 dims=(2048, 512, 43) exp=320KiB
  L39: down:64 dims=(512, 2048, 256) exp=320KiB | gate:67 dims=(2048, 512, 200) exp=216KiB | gate_hi:64 dims=(2048, 512, 56) exp=320KiB | up:67 dims=(2048, 512, 200) exp=216KiB | up_hi:64 dims=(2048, 512, 56) exp=320KiB
  L40: down:Q8_0 dims=(512, 2048, 256) exp=1088KiB | gate:Q8_0 dims=(2048, 512, 256) exp=1088KiB | up:Q8_0 dims=(2048, 512, 256) exp=1088KiB

TOKEN_EMBD: name=token_embd.weight type=GGML_TYPE_U27_1 (66, 5.0 bpw) dims=(2048, 248320) size_bytes=317849600 (303.12 MiB, 0.296 GiB)
LAZY_READ_VERIFY: 0.00.778.568 I add: tensor token_embd.weight (size = 303 MiB) lazy read enabled
```

<a id="raw_audit_q2_control_txt"></a>

### `audit_q2_control.txt`（14 行 · 1,203 B）

```text
FILE: /tmp/b04/models/q2/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
SIZE_BYTES: 16161538144 (15.052 GiB)
GGUF_VER: 3 TENSORS: 911 DATA_START: 11006560
FIXED_BACKBONE_BYTES: 2426768896 (2.260 GiB)
ROUTED_EXPERTS_BYTES: 13723762688 (12.781 GiB)
FIXED_TYPES: F32=0.087GiB, F16=0.000GiB, Q8_0=0.861GiB, Q4_K=0.027GiB, Q5_K=0.564GiB, Q6_K=0.389GiB, IQ4_NL=0.266GiB, BF16=0.066GiB
ROUTED_TYPES: Q4_K=0.422GiB, IQ3_XXS=7.656GiB, IQ3_S=2.578GiB, IQ4_XS=2.125GiB

SAMPLE_LAYERS:
  L00: down:IQ3_S dims=(512, 2048, 256) exp=440KiB | gate:IQ3_XXS dims=(2048, 512, 256) exp=392KiB | up:IQ3_XXS dims=(2048, 512, 256) exp=392KiB
  L01: down:IQ3_S dims=(512, 2048, 256) exp=440KiB | gate:IQ3_XXS dims=(2048, 512, 256) exp=392KiB | up:IQ3_XXS dims=(2048, 512, 256) exp=392KiB
  L20: down:IQ4_XS dims=(512, 2048, 256) exp=544KiB | gate:IQ3_XXS dims=(2048, 512, 256) exp=392KiB | up:IQ3_XXS dims=(2048, 512, 256) exp=392KiB
  L39: down:IQ4_XS dims=(512, 2048, 256) exp=544KiB | gate:IQ3_XXS dims=(2048, 512, 256) exp=392KiB | up:IQ3_XXS dims=(2048, 512, 256) exp=392KiB
  L40: down:Q4_K dims=(512, 2048, 256) exp=576KiB | gate:Q4_K dims=(2048, 512, 256) exp=576KiB | up:Q4_K dims=(2048, 512, 256) exp=576KiB
```

<a id="raw_audit_gsqrco_q3k_q4bb_txt"></a>

### `audit_gsqrco_q3k_q4bb.txt`（14 行 · 1,153 B）

```text
FILE: /tmp/b04/models/q3k_q4bb/Qwen4-35B-A3B-GSQ-RCO-Q3_K-Q4BB-00001-of-00002.gguf
SIZE_BYTES: 15768162592 (14.685 GiB)
GGUF_VER: 3 TENSORS: 911 DATA_START: 11006752
FIXED_BACKBONE_BYTES: 2668830208 (2.486 GiB)
ROUTED_EXPERTS_BYTES: 13088325632 (12.189 GiB)
FIXED_TYPES: F32=0.087GiB, Q4_K=0.868GiB, Q5_K=0.075GiB, Q6_K=0.389GiB, BF16=1.067GiB
ROUTED_TYPES: Q2_K=3.445GiB, Q3_K=7.627GiB, Q4_K=0.422GiB, Q5_K=0.344GiB, TYPE_42=0.352GiB

SAMPLE_LAYERS:
  L00: down:Q3_K dims=(512, 2048, 256) exp=440KiB | gate:TYPE_42 dims=(2048, 512, 256) exp=288KiB | up:TYPE_42 dims=(2048, 512, 256) exp=288KiB
  L01: down:Q2_K dims=(512, 2048, 256) exp=336KiB | gate:TYPE_42 dims=(2048, 512, 256) exp=288KiB | up:TYPE_42 dims=(2048, 512, 256) exp=288KiB
  L20: down:Q3_K dims=(512, 2048, 256) exp=440KiB | gate:Q3_K dims=(2048, 512, 256) exp=440KiB | up:Q3_K dims=(2048, 512, 256) exp=440KiB
  L39: down:Q3_K dims=(512, 2048, 256) exp=440KiB | gate:Q3_K dims=(2048, 512, 256) exp=440KiB | up:Q3_K dims=(2048, 512, 256) exp=440KiB
  L40: down:Q4_K dims=(512, 2048, 256) exp=576KiB | gate:Q4_K dims=(2048, 512, 256) exp=576KiB | up:Q4_K dims=(2048, 512, 256) exp=576KiB
```

<a id="raw_audit_gsqrco_iq3xxs_txt"></a>

### `audit_gsqrco_iq3xxs.txt`（5 行 · 484 B）

```text
FILE: Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
SIZE: 15,537,914,144 B (14.471 GiB), 911 tensors
FIXED_BACKBONE: 2.761 GiB (BF16 token_embd 1.067 GiB + Q8_0 0.459 GiB + Q6_K 0.446 GiB + Q5_K 0.365 GiB + IQ4_XS 0.191 GiB + Q4_K 0.146 GiB + F32 0.087 GiB)
ROUTED_EXPERTS: 11.699 GiB (IQ3_S 7.090 GiB + IQ2_S 1.762 GiB + IQ3_XXS 0.957 GiB + IQ2_XXS 0.709 GiB + IQ2_XS 0.650 GiB + blk.40 Q4_K 0.422 GiB + IQ1_M 0.109 GiB)
R4_COLDPACK: 11.699 GiB (all 41 layers, .idx = 293,960 B)
```

<a id="raw_audit_gsqrco_iq3xxs_q4bb_txt"></a>

### `audit_gsqrco_iq3xxs_q4bb.txt`（14 行 · 1,220 B）

```text
FILE: /tmp/b04/models/iq3xxs_q4bb/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Q4BB-00001-of-00002.gguf
SIZE_BYTES: 15307903264 (14.257 GiB)
GGUF_VER: 3 TENSORS: 911 DATA_START: 11006752
FIXED_BACKBONE_BYTES: 2734956032 (2.547 GiB)
ROUTED_EXPERTS_BYTES: 12561940480 (11.699 GiB)
FIXED_TYPES: F32=0.087GiB, Q4_K=0.380GiB, Q5_K=0.375GiB, Q6_K=0.446GiB, IQ4_XS=0.191GiB, BF16=1.067GiB
ROUTED_TYPES: Q4_K=0.422GiB, IQ2_XXS=0.709GiB, IQ2_XS=0.650GiB, IQ3_XXS=0.957GiB, IQ3_S=7.090GiB, IQ2_S=1.762GiB, IQ1_M=0.109GiB

SAMPLE_LAYERS:
  L00: down:IQ3_S dims=(512, 2048, 256) exp=440KiB | gate:IQ2_XXS dims=(2048, 512, 256) exp=264KiB | up:IQ2_XXS dims=(2048, 512, 256) exp=264KiB
  L01: down:IQ2_XXS dims=(512, 2048, 256) exp=264KiB | gate:IQ1_M dims=(2048, 512, 256) exp=224KiB | up:IQ1_M dims=(2048, 512, 256) exp=224KiB
  L20: down:IQ3_S dims=(512, 2048, 256) exp=440KiB | gate:IQ3_S dims=(2048, 512, 256) exp=440KiB | up:IQ3_S dims=(2048, 512, 256) exp=440KiB
  L39: down:IQ3_S dims=(512, 2048, 256) exp=440KiB | gate:IQ3_S dims=(2048, 512, 256) exp=440KiB | up:IQ3_S dims=(2048, 512, 256) exp=440KiB
  L40: down:Q4_K dims=(512, 2048, 256) exp=576KiB | gate:Q4_K dims=(2048, 512, 256) exp=576KiB | up:Q4_K dims=(2048, 512, 256) exp=576KiB
```

## 附录 B　3 份六模型受控能力基准原始 CSV

<a id="raw_b04_quality_ppl_kld_csv"></a>

### `b04_quality_ppl_kld.csv`（7 行 · 448 B）

```csv
model,chunks,n_ctx,ppl,ppl_stderr,mean_kld,kld_stderr,same_top1_pct,wall_s
Q3_K,40,512,6.7923,0.18027,0.00000,0.00000,100.00,475.1
Q3_K-Q4BB,40,512,6.725912,0.175309,0.103519,0.002315,87.088,400.0
T-Qwen4,40,512,6.826064,0.174243,0.336632,0.006633,78.343,216.0
UD-Q2_K_XL,40,512,6.1650,0.15290,-,-,-,391.9
UD-Q4_K_M-Q8PLE,40,512,6.4952,0.16880,0.000000,0.000000,100.000,334.1
UD-Q4_K_M-Q4PLE,40,512,6.540822,0.170518,0.033656,0.000897,92.912,278.5
```

<a id="raw_b04_quality_gsm8k_50_csv"></a>

### `b04_quality_gsm8k_50.csv`（7 行 · 252 B）

```csv
model,correct,total,acc_pct,avg_tps,wall_s
Q3_K,47,50,94.00,10.16,886.6
Q3_K-Q4BB,42,50,84.00,11.80,704.6
T-Qwen4,44,50,88.00,16.32,466.2
UD-Q2_K_XL,48,50,96.00,8.72,908.5
UD-Q4_K_M-Q8PLE,48,50,96.00,12.94,760.4
UD-Q4_K_M-Q4PLE,44,50,88.00,12.26,819.7
```

<a id="raw_b04_quality_humaneval_40_csv"></a>

### `b04_quality_humaneval_40.csv`（7 行 · 252 B）

```csv
model,passed,total,pass_pct,avg_tps,wall_s
Q3_K,38,40,95.00,10.18,294.0
Q3_K-Q4BB,37,40,92.50,11.71,323.1
T-Qwen4,36,40,90.00,16.90,181.9
UD-Q2_K_XL,38,40,95.00,8.87,379.5
UD-Q4_K_M-Q8PLE,38,40,95.00,15.54,224.0
UD-Q4_K_M-Q4PLE,39,40,97.50,15.57,226.1
```

## 附录 C　16 份量化、引擎与卸载速度矩阵原始 CSV

<a id="raw_b04_v3_tqwen4_csv"></a>

### `b04_v3_tqwen4.csv`（16 行 · 2,674 B）

```csv
run_id,model,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,overlap,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,raw_io_ms,io_wait_ms,hidden_pct,promo_ms,pref_ready
TQV3_ref_nat_none,T-Qwen4,stock,native,28,8,none,-,0,0,0,std,128,0,50.17,73.6,17.1,19082.2,40065,d2af7952e2a96400,ref,-,-,-,-,-,-,-,-
TQV3_ref_nat_d1,T-Qwen4,stock,native,28,8,d1,-,0,0,0,std,128,0,51.97,20.2,18.7,19870.8,58515,c99f7e4ff9f44ac2,ref,-,-,-,-,-,-,-,-
TQV3_ref_avx2_t4_none,T-Qwen4,stock,avx2,28,4,none,-,0,0,0,std,128,0,52.24,54.4,13.8,19082.0,40082,0a68a290ab1d7d24,ref,-,-,-,-,-,-,-,-
TQV3_nat_4G_none,T-Qwen4,corpus,native,4,8,none,s3fifo,1,1850,1,std,128,0,56.98,3.9,4.5,3814.0,8583,d2af7952e2a96400,EXACT,78.70,6.899,125,15812.8,15523.5,1.8,1815.8,6535
TQV3_nat_4G_4dom,T-Qwen4,corpus,native,4,8,none,s3fifo,1,1850,1,4dom,256,0,93.05,6.5,4.3,3887.7,8574,cbdf9de9657eccfe,-,79.67,13.018,130,31913.1,31444.1,1.5,3225.9,12091
TQV3_nat_6G_none,T-Qwen4,corpus,native,6,8,none,s3fifo,1,4150,1,std,128,0,46.32,7.5,8.3,6073.7,8050,d2af7952e2a96400,EXACT,91.84,2.604,154,3496.1,3431.9,1.8,2707.3,2692
TQV3_nat_6G_noovl,T-Qwen4,corpus,native,6,8,none,s3fifo,1,4150,0,std,128,0,46.13,7.5,8.4,6069.3,8138,d2af7952e2a96400,EXACT,91.85,2.601,167,3892.7,4115.0,0.0,2355.6,2699
TQV3_nat_6G_d1,T-Qwen4,corpus,native,6,8,d1,s3fifo,1,4150,1,std,128,0,57.73,5.1,5.2,6574.1,8951,c99f7e4ff9f44ac2,EXACT,88.28,5.626,99,16421.8,16281.9,0.9,540.2,2599
TQV3_nat_6G_4dom,T-Qwen4,corpus,native,6,8,none,s3fifo,1,4150,1,4dom,256,0,63.71,11.3,8.8,6145.3,8752,cbdf9de9657eccfe,-,92.15,4.936,176,5450.9,5205.5,4.5,4095.7,5118
TQV3_nat_8G_none,T-Qwen4,corpus,native,8,8,none,s3fifo,1,6150,1,std,128,0,46.17,16.5,11.3,8052.7,8154,d2af7952e2a96400,EXACT,96.57,1.086,202,1380.7,1274.4,7.7,1729.9,1183
TQV3_nat_8G_d1,T-Qwen4,corpus,native,8,8,d1,s3fifo,1,6150,1,std,128,0,52.33,8.6,8.6,8559.7,8975,c99f7e4ff9f44ac2,EXACT,94.18,3.389,129,6904.9,6687.3,3.2,751.7,1137
TQV3_nat_10G_d1,T-Qwen4,corpus,native,10,8,d1,s3fifo,1,8150,1,std,128,0,52.57,13.7,13.5,10525.0,8908,c99f7e4ff9f44ac2,EXACT,97.39,1.848,183,2015.3,1903.1,5.6,623.1,415
TQV3_avx2_4G_t4,T-Qwen4,corpus,avx2,4,4,none,s3fifo,1,1850,1,std,128,0,57.84,3.8,4.3,3810.0,7849,5fb7379eb2ebbeaa,EXACT_AVX2_CORPUS,77.98,7.128,111,21576.3,20244.2,6.2,0.0,6744
TQV3_avx2_6G_t4,T-Qwen4,corpus,avx2,6,4,none,s3fifo,1,4150,1,std,128,0,44.23,7.3,9.7,6073.8,7668,5fb7379eb2ebbeaa,EXACT_AVX2_CORPUS,91.49,2.703,153,4369.5,3689.8,15.6,0.0,2871
TQV3_avx2_8G_t4,T-Qwen4,corpus,avx2,8,4,none,s3fifo,1,6150,1,std,128,0,45.43,15.6,12.2,8049.2,7549,5fb7379eb2ebbeaa,EXACT_AVX2_CORPUS,96.49,1.107,195,1358.5,1074.3,20.9,0.0,1233
```

<a id="raw_b04_v3_q3k_csv"></a>

### `b04_v3_q3k.csv`（13 行 · 2,129 B）

```csv
run_id,model,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,overlap,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,raw_io_ms,io_wait_ms,hidden_pct,promo_ms,pref_ready
Q3V3_ref_nat_none,Q3_K,stock,native,28,8,none,-,0,0,0,std,128,0,40.23,2.9,10.2,9947.0,300716,843faf137467d8d6,ref,-,-,-,-,-,-,-,-
Q3V3_ref_nat_d1,Q3_K,stock,native,28,8,d1,-,0,0,0,std,128,0,40.63,1.9,11.1,10384.7,320954,badb30791abd6d02,ref,-,-,-,-,-,-,-,-
Q3V3_ref_avx2_t4_none,Q3_K,stock,avx2,28,4,none,-,0,0,0,std,128,0,45.83,2.8,7.4,10060.9,175033,40eaadcd8e536343,ref,-,-,-,-,-,-,-,-
Q3V3_nat_6G_none,Q3_K,corpus,native,6,8,none,s3fifo,1,3000,1,std,128,0,52.30,4.6,6.1,5904.2,26518,badb30791abd6d02,EXACT_D1REF,83.60,8.012,170,15254.3,13428.4,12.0,0.0,325
Q3V3_nat_8G_none,Q3_K,corpus,native,8,8,none,s3fifo,1,5050,1,std,128,0,46.60,7.0,9.7,7917.8,27795,badb30791abd6d02,EXACT_D1REF,91.45,4.277,193,6868.3,5609.8,18.3,0.0,223
Q3V3_nat_8G_noovl,Q3_K,corpus,native,8,8,none,s3fifo,1,5050,0,std,128,0,46.20,7.1,9.8,7928.1,26965,badb30791abd6d02,EXACT_D1REF,91.46,4.272,197,6529.0,6357.1,2.6,0.0,0
Q3V3_nat_8G_d1,Q3_K,corpus,native,8,8,d1,s3fifo,1,5050,1,std,128,0,48.00,3.7,9.0,8069.8,27818,40eaadcd8e536343,EXACT_AVXREF,89.39,5.026,165,8485.7,8033.9,5.3,0.0,3
Q3V3_nat_10G_d1,Q3_K,corpus,native,10,8,d1,s3fifo,1,7100,1,std,128,0,46.80,4.8,13.3,10102.1,28365,40eaadcd8e536343,EXACT_AVXREF,94.24,2.817,207,3357.8,3049.3,9.2,0.0,2
Q3V3_nat_12G_d1,Q3_K,corpus,native,12,8,d1,s3fifo,1,9150,1,std,128,0,49.46,6.1,16.0,12116.5,27495,40eaadcd8e536343,EXACT_AVXREF,97.27,1.377,253,1445.5,1275.7,11.7,0.0,1
Q3V3_nat_8G_4dom,Q3_K,corpus,native,8,8,none,s3fifo,1,5050,1,4dom,256,0,62.81,11.0,9.9,8034.2,28547,c7a0f17264ee83a9,-,91.12,8.768,239,11166.2,9560.0,14.4,0.0,210
Q3V3_avx2_6G_t4,Q3_K,corpus,avx2,6,4,none,s3fifo,1,3000,1,std,128,0,53.00,4.5,5.8,5897.8,21944,843faf137467d8d6,EXACT_NATREF,84.43,7.618,192,12003.6,10034.6,16.4,0.0,252
Q3V3_avx2_8G_t4,Q3_K,corpus,avx2,8,4,none,s3fifo,1,5050,1,std,128,0,50.20,7.0,7.6,7915.6,21484,843faf137467d8d6,EXACT_NATREF,91.67,4.156,213,5807.8,4318.9,25.6,0.0,212
```

<a id="raw_b04_m4_q2_speed_csv"></a>

### `b04_m4_q2_speed.csv`（9 行 · 1,459 B）

```csv
run_id,model,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,overlap,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,raw_io_ms,io_wait_ms,hidden_pct,promo_ms,pref_ready
Q2_ref_nat_none,UD-Q2_K_XL,stock,native,28,8,none,-,0,0,0,std,128,0,63.30,1.8,6.1,10078.6,319268,2613239becfff3e3,ref,-,-,-,-,-,-,-,-
Q2_ref_nat_d1,UD-Q2_K_XL,stock,native,28,8,d1,-,0,0,0,std,128,0,64.51,1.2,6.3,10444.2,320967,971fd0723b6a90e7,ref,-,-,-,-,-,-,-,-
Q2_ref_avx2_t4,UD-Q2_K_XL,stock,avx2,28,4,none,-,0,0,0,std,128,0,64.25,1.8,6.2,10011.0,171932,673e4183eea0ea6b,ref,-,-,-,-,-,-,-,-
Q2_nat_6G_none,UD-Q2_K_XL,corpus,native,6,8,none,s3fifo,1,3129,1,std,128,0,85.39,1.9,4.1,5583.8,60096,3cf7a6468610ba0b,DIFF,85.21,7.516,115,19305.6,16312.9,15.5,662.1,330
Q2_nat_8G_none,UD-Q2_K_XL,corpus,native,8,8,none,s3fifo,1,5177,1,std,128,0,71.01,4.1,5.6,7671.8,36989,3cf7a6468610ba0b,DIFF,91.82,4.166,137,9408.7,7227.3,23.2,676.0,247
Q2_nat_10G_d1,UD-Q2_K_XL,corpus,native,10,8,d1,s3fifo,1,7225,1,std,128,0,72.97,3.1,6.8,9794.4,32699,971fd0723b6a90e7,EXACT,93.61,3.051,173,4835.6,3852.9,20.3,346.4,3
Q2_avx2_6G_t4,UD-Q2_K_XL,corpus,avx2,6,4,none,s3fifo,1,3129,1,std,128,0,78.52,2.8,3.8,5649.9,23781,0ffe8cb6436fd8d7,DIFF,83.81,8.216,120,22068.2,18610.4,15.7,0.0,292
Q2_avx2_8G_t4,UD-Q2_K_XL,corpus,avx2,8,4,none,s3fifo,1,5177,1,std,128,0,69.66,4.2,5.8,7670.4,23542,0ffe8cb6436fd8d7,DIFF,90.95,4.603,141,9334.5,6923.6,25.8,0.0,240
```

<a id="raw_b04_m4_q2_ik_rtr_csv"></a>

### `b04_m4_q2_ik_rtr.csv`（15 行 · 2,376 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,offload_embd,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms,embd_deferred
Q2IK_ref_nat_none,stock,native,28,8,none,0,-,-,0,std,128,0,67.03,53.02,12.70,27898.0,262,7960f178116e62ef,ref,-,-,-,-,-,-,-,-,0
Q2IK_ref_nat_d1,stock,native,28,8,d1,0,-,-,0,std,128,0,64.03,44.54,18.57,27897.8,322,8b558c7bf4b7d745,ref,-,-,-,-,-,-,-,-,0
Q2IK_ref_avx2_t4_none,stock,avx2,28,4,none,0,-,-,0,std,128,0,70.84,30.75,8.89,27897.7,222,3742a8a89392cbb0,ref,-,-,-,-,-,-,-,-,0
Q2IK_ref_avx2_t4_d1,stock,avx2,28,4,d1,0,-,-,0,std,128,0,69.25,25.29,11.74,27897.4,174,b3a8b11963951b0b,ref,-,-,-,-,-,-,-,-,0
Q2IK_nat_6G_lru,corpus,native,6,8,none,1,lru,0,3078,std,128,0,46.79,3.10,5.82,5469.8,6241,7960f178116e62ef,EXACT,84.70,7.509,853,10263.6,0.0,558.7,3.005,7770.6,1
Q2IK_nat_8G_lru,corpus,native,8,8,none,1,lru,0,5126,std,128,0,44.19,3.77,8.75,7529.9,6186,7960f178116e62ef,EXACT,92.15,3.851,890,3661.0,17.3,282.9,5.006,13625.5,1
Q2IK_nat_8G_s3nu,corpus,native,8,8,none,1,s3fifo,1,5126,std,128,0,45.99,3.92,7.61,7426.8,6113,7960f178116e62ef,EXACT,90.77,4.536,836,5914.3,0.0,330.1,5.005,13626.7,1
Q2IK_nat_8G_d1,corpus,native,8,8,d1,1,lru,0,5126,std,128,0,44.59,4.49,9.49,7656.1,6388,8b558c7bf4b7d745,EXACT,89.24,4.948,841,6192.3,0.0,375.9,5.006,13629.6,1
Q2IK_nat_10G_d1,corpus,native,10,8,d1,1,lru,0,7174,std,128,0,46.24,6.64,11.66,9688.9,6352,8b558c7bf4b7d745,EXACT,92.98,3.221,923,3488.2,2.4,247.9,7.005,19486.4,1
Q2IK_nat_12G_d1,corpus,native,12,8,d1,1,lru,0,9222,std,128,0,49.14,11.21,13.98,11718.3,6335,8b558c7bf4b7d745,EXACT,96.00,1.847,1173,1563.6,3.0,136.5,9.006,25337.5,1
Q2IK_4dom_8G_lru,corpus,native,8,8,none,1,lru,0,5126,4dom,256,0,64.45,8.85,8.08,7529.9,6797,273ab1168fac00ba,EXACT,89.95,9.916,1167,9107.6,0.0,724.7,5.006,13632.0,1
Q2IK_avx2_6G_t4,corpus,avx2,6,4,none,1,lru,0,3078,std,128,0,47.99,3.03,5.46,5455.2,4865,3742a8a89392cbb0,EXACT,84.27,7.713,1000,6598.1,16.5,558.5,3.005,7773.2,1
Q2IK_avx2_8G_t4,corpus,avx2,8,4,none,1,lru,0,5126,std,128,0,49.19,3.82,6.60,7509.3,4656,3742a8a89392cbb0,EXACT,91.99,3.922,982,2865.2,29.9,282.8,5.006,13636.7,1
Q2IK_avx2_8G_t4_d1,corpus,avx2,8,4,d1,1,lru,0,5126,std,128,0,46.24,4.47,8.37,7635.8,4866,b3a8b11963951b0b,EXACT,88.97,4.947,940,4056.7,24.8,378.0,5.006,13631.9,1
```

<a id="raw_b04_m1_tqwen4_stock_csv"></a>

### `b04_m1_tqwen4_stock.csv`（18 行 · 1,751 B）

```csv
tag,stage,build,repack,ram_cap,threads,spec,prompt,tokens,wall_s,prompt_tps,gen_tps,draft_acc,maxrss_mib,majflt,rc,out_sha256,trace_lines
avx2_repack_t4_none,S1,avx2,1,28,4,none,std,128,19.14,55.1,13.6,-,20290.2,549,0,b41ea006a13ba67d,-
avx2_repack_t4_d1,S1,avx2,1,28,4,d1,std,128,18.53,47.2,15.4,-,20381.7,325,0,2cef041494ae1c99,-
avx2_repack_t4_d2,S1,avx2,1,28,4,d2,std,128,19.46,45.6,13.9,-,20401.2,103,0,2cef041494ae1c99,-
avx2_norepack_t4_d1,S1,avx2,0,28,4,d1,std,128,34.05,8.0,4.9,-,11030.8,164,0,9b7b59a49449575b,-
avx2_repack_t8_none,S1,avx2,1,28,8,none,std,128,17.96,52.9,15.7,-,20284.3,7,0,b41ea006a13ba67d,-
avx2_repack_t8_d1,S1,avx2,1,28,8,d1,std,128,33.04,33.3,5.8,-,20379.9,4,0,2cef041494ae1c99,-
avx2_repack_t8_d2,S1,avx2,1,28,8,d2,std,128,31.95,29.9,6.2,-,20399.9,8,0,2cef041494ae1c99,-
native_repack_t8_none,S1,native,1,28,8,none,std,128,17.02,74.6,17.6,-,20286.1,202,0,8bf87096c16c7f5c,-
native_repack_t8_d1,S1,native,1,28,8,d1,std,128,32.65,34.2,5.9,-,20387.0,120,0,3fa8796eb48f5be0,7777
native_repack_t8_d2,S1,native,1,28,8,d2,std,128,30.46,36.4,6.6,-,20401.7,65,0,3fa8796eb48f5be0,-
native_norepack_t8_d1,S1,native,0,28,8,d1,std,128,41.33,9.3,3.8,-,11024.2,104,0,1f69dc32f5c38f49,-
native_repack_t8_d1_4dom,S1,native,1,28,8,d1,4dom,256,60.03,54.8,5.3,-,20494.7,1281,0,ed2ee9efec940716,17205
stock_6G,S2,native,0,6,8,d1,std,128,135.67,1.6,2.3,-,5730.8,429223,0,1f69dc32f5c38f49,-
stock_8G,S2,native,0,8,8,d1,std,128,111.19,2.8,2.9,-,7909.8,216893,0,1f69dc32f5c38f49,-
stock_10G,S2,native,0,10,8,d1,std,128,96.39,5.3,3.3,-,10011.8,70756,0,1f69dc32f5c38f49,-
stock_12G,S2,native,0,12,8,d1,std,128,88.52,9.2,3.7,-,10989.8,960,0,1f69dc32f5c38f49,-
stock_16G,S2,native,0,16,8,d1,std,128,88.02,9.4,3.7,-,10989.7,893,0,1f69dc32f5c38f49,-
```

<a id="raw_b04_m1_tqwen4_corpus_coldstart_csv"></a>

### `b04_m1_tqwen4_corpus_coldstart.csv`（6 行 · 855 B）

```csv
run_id,isa,ram_gb,threads,spec,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms
A_nat_6G_t8_none,native,6,8,none,s3fifo,1,3200,std,128,0,90.37,3.2,7.8,5826.1,7712,8bf87096c16c7f5c,87.23,4.153,523,10136.9,0.0,486.6
A_nat_8G_t8_none,native,8,8,none,s3fifo,1,5200,std,128,0,89.69,3.2,8.4,7818.3,8367,8bf87096c16c7f5c,88.56,3.710,493,9777.4,0.0,438.6
A_nat_10G_t8_none,native,10,8,none,s3fifo,1,7200,std,128,0,90.07,3.3,8.1,9898.1,8267,8bf87096c16c7f5c,88.93,3.578,499,9340.7,0.0,421.0
A_nat_12G_t8_none,native,12,8,none,s3fifo,1,9000,std,128,0,88.73,3.5,8.7,11982.7,7827,8bf87096c16c7f5c,89.17,3.497,499,8640.7,0.0,413.8
A_nat_16G_t8_none,native,16,8,none,s3fifo,1,9000,std,128,0,85.26,3.5,8.6,16110.8,2852,8bf87096c16c7f5c,89.17,3.497,543,7548.7,0.0,411.5
```

<a id="raw_b04_m1_tqwen4_corpus_final_csv"></a>

### `b04_m1_tqwen4_corpus_final.csv`（28 行 · 4,378 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
REF_nat_28G_t8_none,stock_ref,native,28,8,none,-,-,0,std,128,0,64.65,103.8,24.8,10951.0,1109,2247a5ea4626e817,ref,-,-,-,-,-,-,-,-
REF_nat_28G_t8_d1,stock_ref,native,28,8,d1,-,-,0,std,128,0,43.84,91.9,30.4,11041.7,806,2247a5ea4626e817,ref,-,-,-,-,-,-,-,-
REF_nat_28G_t8_none_4dom,stock_ref,native,28,8,none,-,-,0,4dom,256,0,50.24,147.5,24.1,10987.9,2082,42bc477b57b189ee,ref,-,-,-,-,-,-,-,-
REF_avx2_28G_t4_none,stock_ref,avx2,28,4,none,-,-,0,std,128,0,48.84,54.1,14.3,10950.6,963,c1f8f73dc25eca1d,ref,-,-,-,-,-,-,-,-
REF_avx2_28G_t4_d1,stock_ref,avx2,28,4,d1,-,-,0,std,128,0,47.84,48.0,16.4,11043.7,574,c1f8f73dc25eca1d,ref,-,-,-,-,-,-,-,-
W_nat_6G_t8_none,corpus,native,6,8,none,s3fifo,1,3200,std,128,0,61.06,10.3,13.0,6153.4,7808,2247a5ea4626e817,EXACT,89.76,3.286,954,4973.1,0.0,378.8,2.664,6767.7
W_nat_8G_t8_none,corpus,native,8,8,none,s3fifo,1,5200,std,128,0,60.21,24.4,18.1,8194.3,7850,2247a5ea4626e817,EXACT,95.59,1.401,1336,2038.8,0.0,157.7,4.290,11538.5
W_nat_10G_t8_none,corpus,native,10,8,none,s3fifo,1,7200,std,128,0,62.91,63.4,22.1,10244.2,7919,2247a5ea4626e817,EXACT,98.37,0.518,2153,739.7,0.0,59.9,5.880,16187.7
W_nat_12G_t8_none,corpus,native,12,8,none,s3fifo,1,9200,std,128,0,67.56,88.5,24.0,12291.0,7745,2247a5ea4626e817,EXACT,99.70,0.096,2113,140.0,0.0,11.1,7.469,20930.5
W_nat_16G_t8_none,corpus,native,16,8,none,s3fifo,1,10600,std,128,0,70.26,99.6,24.4,16391.3,2828,2247a5ea4626e817,EXACT,100.00,0.000,0,0.0,0.0,0.0,8.534,23973.4
W_nat_6G_t8_d1,corpus,native,6,8,d1,s3fifo,1,3200,std,128,0,68.85,7.2,7.0,6147.2,9716,2247a5ea4626e817,EXACT,86.09,6.519,608,13742.7,0.0,654.7,2.664,6775.5
W_nat_8G_t8_d1,corpus,native,8,8,d1,s3fifo,1,5200,std,128,0,64.24,12.4,11.7,8198.8,9974,2247a5ea4626e817,EXACT,93.25,3.866,778,6521.0,0.0,355.6,4.290,11535.7
W_nat_10G_t8_d1,corpus,native,10,8,d1,s3fifo,1,7200,std,128,0,65.31,23.8,18.5,10246.7,9932,2247a5ea4626e817,EXACT,96.72,2.369,1312,2486.5,0.0,202.3,5.880,16187.5
W_nat_12G_t8_d1,corpus,native,12,8,d1,s3fifo,1,9200,std,128,0,68.17,34.8,24.4,12293.4,9863,2247a5ea4626e817,EXACT,98.78,1.135,1695,912.0,0.0,97.8,7.469,20842.0
W_nat_16G_t8_d1,corpus,native,16,8,d1,s3fifo,1,10600,std,128,0,69.26,73.9,30.1,16389.4,2852,2247a5ea4626e817,EXACT,100.00,0.000,0,0.0,0.0,0.0,8.534,23976.0
W_avx2_6G_t4_none,corpus,avx2,6,4,none,s3fifo,1,3200,std,128,0,65.21,10.4,8.9,6149.9,7434,c1f8f73dc25eca1d,EXACT,89.61,3.354,1085,4566.0,0.0,378.1,2.664,6778.5
W_avx2_6G_t8_none,corpus,avx2,6,8,none,s3fifo,1,3200,std,128,0,61.61,10.1,11.8,6150.0,7969,c1f8f73dc25eca1d,EXACT,89.61,3.354,992,4995.9,0.0,380.9,2.664,6776.8
W_avx2_8G_t4_none,corpus,avx2,8,4,none,s3fifo,1,5200,std,128,0,64.31,24.8,11.5,8193.4,7274,c1f8f73dc25eca1d,EXACT,95.54,1.427,1699,1950.1,0.0,160.8,4.290,11531.1
W_avx2_8G_t8_none,corpus,avx2,8,8,none,s3fifo,1,5200,std,128,0,61.06,24.4,16.1,8194.7,7893,c1f8f73dc25eca1d,EXACT,95.54,1.427,1463,1922.4,0.0,165.2,4.290,11539.7
W_avx2_12G_t4_none,corpus,avx2,12,4,none,s3fifo,1,9200,std,128,0,71.92,49.1,13.5,12291.5,7174,c1f8f73dc25eca1d,EXACT,99.72,0.087,1962,129.1,0.0,9.6,7.469,20842.0
W_avx2_12G_t4_d1,corpus,avx2,12,4,d1,s3fifo,1,9200,std,128,0,71.86,26.3,14.6,12290.5,8077,c1f8f73dc25eca1d,EXACT,98.85,1.062,1783,762.1,0.0,83.6,7.469,20845.8
W_avx2_16G_t8_d1,corpus,avx2,16,8,d1,s3fifo,1,10600,std,128,0,69.81,61.8,26.3,16388.4,2624,c1f8f73dc25eca1d,EXACT,100.00,0.000,0,0.0,0.0,0.0,8.534,23970.6
W_nat_6G_t8_s3uni,corpus,native,6,8,none,s3fifo,0,3200,std,128,0,61.46,9.9,12.0,6145.3,8172,2247a5ea4626e817,EXACT,88.43,3.723,1031,5638.2,0.0,443.3,2.662,6772.5
W_nat_6G_t8_lru,corpus,native,6,8,none,lru,0,3200,std,128,0,61.26,10.0,12.3,6149.6,7900,2247a5ea4626e817,EXACT,89.14,3.528,1041,5098.2,0.0,414.8,2.662,6769.3
W_nat_8G_t8_lru,corpus,native,8,8,none,lru,0,5200,std,128,0,60.76,24.5,16.7,8197.7,7891,2247a5ea4626e817,EXACT,94.49,1.774,1431,2392.7,0.0,207.7,4.294,11548.1
W_4dom_6G_s3nu,corpus,native,6,8,none,s3fifo,1,3200,4dom,256,0,74.91,14.5,12.2,6147.6,8956,42bc477b57b189ee,EXACT,89.81,6.413,1461,9832.2,0.0,737.4,2.684,6840.3
W_4dom_6G_lru,corpus,native,6,8,none,lru,0,3200,4dom,256,0,77.62,13.9,11.0,6149.7,8935,42bc477b57b189ee,EXACT,88.27,7.434,1354,12287.8,0.0,852.5,2.685,6839.4
```

<a id="raw_b04_m1_tqwen4_embd_offload_csv"></a>

### `b04_m1_tqwen4_embd_offload.csv`（8 行 · 1,431 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,offload_embd,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
TE_nat_6G_t8_none,corpus,native,6,8,none,1,s3fifo,1,3471,std,128,0,29.63,10.6,12.9,5382.2,8344,21fe96508d971dec,EXACT_SAMEBIN,90.89,2.934,986,4274.6,0.0,369.5,2.885,7429.0
TE_nat_6G_t8_lru,corpus,native,6,8,none,1,lru,0,3471,std,128,0,29.83,10.8,12.8,5499.1,8398,21fe96508d971dec,EXACT_SAMEBIN,90.32,3.154,1037,4490.8,0.0,391.2,2.884,7450.3
TE_nat_8G_t8_none,corpus,native,8,8,none,1,s3fifo,1,5471,std,128,0,31.50,29.7,17.1,7366.3,8298,21fe96508d971dec,EXACT_SAMEBIN,96.10,1.245,1572,1804.9,0.0,155.0,4.506,12303.6
TE_nat_8G_t8_d1,corpus,native,8,8,d1,1,s3fifo,1,5471,std,128,0,34.63,14.3,12.4,7761.2,8715,bac669e656091af8,EXACT_SAMEBIN,93.61,3.657,905,5311.2,0.0,362.0,4.506,12167.8
TE_nat_10G_t8_none,corpus,native,10,8,none,1,s3fifo,1,7471,std,128,0,34.50,58.9,20.7,9349.5,8300,21fe96508d971dec,EXACT_SAMEBIN,98.68,0.420,2159,612.1,0.0,50.7,6.096,16823.7
TE_nat_10G_t8_d1,corpus,native,10,8,d1,1,s3fifo,1,7471,std,128,0,34.83,28.4,19.1,9752.7,8712,bac669e656091af8,EXACT_SAMEBIN,97.10,2.047,1778,1717.6,0.0,193.4,6.096,16822.6
TE_4dom_6G_s3nu,corpus,native,6,8,none,1,s3fifo,1,3471,4dom,256,0,43.64,14.7,12.4,5543.1,9299,f7f5c4ed60ce4350,EXACT_SAMEBIN,89.30,6.779,1797,8386.2,0.0,828.0,2.905,7478.4
```

<a id="raw_b04_m2_q3k_stock_csv"></a>

### `b04_m2_q3k_stock.csv`（14 行 · 1,812 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
S_nat_28G_t8_none,stock,native,28,8,none,-,-,0,std,128,0,55.85,41.4,15.5,15960.3,1442,a7451f770b9b489c,ref,-,-,-,-,-,-,-,-
S_nat_28G_t8_d1,stock,native,28,8,d1,-,-,0,std,128,0,55.45,38.1,17.1,16303.2,907,a7451f770b9b489c,ref,-,-,-,-,-,-,-,-
S_nat_28G_t8_d1_4dom,stock,native,28,8,d1,-,-,0,4dom,256,0,65.45,47.4,15.7,16368.0,1832,1368f4d7ee742fe9,ref,-,-,-,-,-,-,-,-
S_nat_28G_t8_none_4dom,stock,native,28,8,none,-,-,0,4dom,256,0,65.45,49.8,15.3,15962.1,2480,840097080734aa8e,ref,-,-,-,-,-,-,-,-
S_nat_28G_t8_repack_madv,stock,native,28,8,none,-,-,0,std,128,0,58.65,40.5,15.5,16046.8,1168,87a7da00182c3179,ref,-,-,-,-,-,-,-,-
S_avx2_28G_t4_none,stock,avx2,28,4,none,-,-,0,std,128,0,61.45,23.5,9.9,15960.0,1013,955d478e298a58f3,ref,-,-,-,-,-,-,-,-
S_avx2_28G_t4_d1,stock,avx2,28,4,d1,-,-,0,std,128,0,61.05,22.0,10.5,16300.2,642,955d478e298a58f3,ref,-,-,-,-,-,-,-,-
S_avx2_28G_t8_none,stock,avx2,28,8,none,-,-,0,std,128,0,55.45,41.8,16.0,15961.8,1153,955d478e298a58f3,ref,-,-,-,-,-,-,-,-
S_nat_6G_t8_none,stock,native,6,8,none,-,-,0,std,128,0,124.84,1.6,3.3,6154.1,740211,a7451f770b9b489c,ref,-,-,-,-,-,-,-,-
S_nat_8G_t8_none,stock,native,8,8,none,-,-,0,std,128,0,98.73,2.2,5.7,8200.8,479463,a7451f770b9b489c,ref,-,-,-,-,-,-,-,-
S_nat_10G_t8_none,stock,native,10,8,none,-,-,0,std,128,0,82.38,3.5,8.2,10246.4,308828,a7451f770b9b489c,ref,-,-,-,-,-,-,-,-
S_nat_12G_t8_none,stock,native,12,8,none,-,-,0,std,128,0,73.22,5.0,10.2,12295.2,212936,a7451f770b9b489c,ref,-,-,-,-,-,-,-,-
S_nat_16G_t8_none,stock,native,16,8,none,-,-,0,std,128,0,56.86,41.3,15.3,15961.0,1263,a7451f770b9b489c,ref,-,-,-,-,-,-,-,-
```

<a id="raw_b04_m2_q3k_corpus_csv"></a>

### `b04_m2_q3k_corpus.csv`（22 行 · 3,591 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
C_nat_6G_t8_none,corpus,native,6,8,none,s3fifo,1,1800,std,128,0,112.74,2.7,3.7,6152.3,104420,9ceffca3386cdd51,DIFF,73.75,12.756,672,27343.0,0.0,986.0,1.757,4122.7
C_nat_8G_t8_none,corpus,native,8,8,none,s3fifo,1,3800,std,128,0,94.97,3.7,8.5,8197.6,101044,9ceffca3386cdd51,DIFF,88.76,5.545,771,8115.1,0.0,413.5,3.710,9839.0
C_nat_10G_t8_none,corpus,native,10,8,none,s3fifo,1,5800,std,128,0,94.02,5.1,11.4,10245.7,101135,9ceffca3386cdd51,DIFF,94.33,2.861,830,3758.4,0.0,200.3,5.663,15567.7
C_nat_12G_t8_none,corpus,native,12,8,none,s3fifo,1,7800,std,128,0,95.62,7.5,13.5,12292.1,93887,9ceffca3386cdd51,DIFF,97.27,1.402,962,1725.5,0.0,97.2,7.617,21272.8
C_nat_16G_t8_none,corpus,native,16,8,none,s3fifo,1,11800,std,128,0,105.53,12.0,15.5,16390.2,86599,9ceffca3386cdd51,DIFF,99.81,0.100,2306,113.4,0.0,6.8,11.523,32710.5
C_nat_20G_t8_none,corpus,native,20,8,none,s3fifo,1,13600,std,128,0,102.83,35.9,14.4,20484.9,46447,9ceffca3386cdd51,DIFF,100.00,0.000,0,0.0,0.0,0.0,12.189,34658.5
C_nat_6G_t8_d1,corpus,native,6,8,d1,s3fifo,1,1800,std,128,0,119.74,2.1,3.1,6148.4,100407,9ceffca3386cdd51,DIFF,68.43,14.573,557,33246.6,0.0,1160.9,1.757,4128.1
C_nat_8G_t8_d1,corpus,native,8,8,d1,s3fifo,1,3800,std,128,0,99.33,2.5,7.1,8201.2,99359,9ceffca3386cdd51,DIFF,86.24,6.553,652,10830.5,0.0,502.7,3.710,9840.2
C_nat_10G_t8_d1,corpus,native,10,8,d1,s3fifo,1,5800,std,128,0,94.98,3.1,11.6,10247.0,99244,9ceffca3386cdd51,DIFF,93.04,3.417,767,3868.3,15.2,253.1,5.663,15559.6
C_nat_12G_t8_d1,corpus,native,12,8,d1,s3fifo,1,7800,std,128,0,96.43,3.9,14.0,12294.3,96347,9ceffca3386cdd51,DIFF,96.48,1.783,842,1718.1,20.8,127.2,7.617,21283.7
C_nat_16G_t8_d1,corpus,native,16,8,d1,s3fifo,1,11800,std,128,0,105.88,5.3,16.6,16387.9,95468,9ceffca3386cdd51,DIFF,99.58,0.236,1327,258.4,0.0,17.7,11.523,32703.4
C_nat_20G_t8_d1,corpus,native,20,8,d1,s3fifo,1,13600,std,128,0,102.34,10.7,17.0,20487.4,47460,9ceffca3386cdd51,DIFF,100.00,0.000,0,0.0,0.0,0.0,12.189,34677.1
C_avx2_6G_t4_none,corpus,avx2,6,4,none,s3fifo,1,1800,std,128,0,112.43,2.7,3.7,6149.7,59267,4e69beaf7d17cf3e,DIFF,73.75,12.783,763,23267.6,0.0,908.2,1.757,4135.3
C_avx2_8G_t4_none,corpus,avx2,8,4,none,s3fifo,1,3800,std,128,0,98.55,3.6,6.9,8195.7,58207,4e69beaf7d17cf3e,DIFF,88.52,5.678,874,7142.3,0.0,405.5,3.710,9848.0
C_avx2_8G_t8_none,corpus,avx2,8,8,none,s3fifo,1,3800,std,128,0,94.72,3.8,8.4,8194.7,98166,4e69beaf7d17cf3e,DIFF,88.52,5.678,758,8768.5,0.0,402.6,3.710,9839.0
C_avx2_12G_t4_none,corpus,avx2,12,4,none,s3fifo,1,7800,std,128,0,100.25,7.4,8.9,12293.7,52347,4e69beaf7d17cf3e,DIFF,97.09,1.498,1341,1708.5,0.0,102.3,7.617,21287.1
C_avx2_16G_t4_d1,corpus,avx2,16,4,d1,s3fifo,1,11800,std,128,0,110.73,5.1,10.6,16387.8,53853,4e69beaf7d17cf3e,DIFF,99.60,0.224,1582,221.6,0.0,15.0,11.523,32710.7
C_nat_8G_t8_s3uni,corpus,native,8,8,none,s3fifo,0,3800,std,128,0,95.73,3.8,7.9,8196.2,97463,9ceffca3386cdd51,DIFF,87.58,6.035,758,9244.3,0.0,476.7,3.711,9845.8
C_nat_8G_t8_lru,corpus,native,8,8,none,lru,0,3800,std,128,0,95.18,3.7,8.5,8198.8,102287,9ceffca3386cdd51,DIFF,88.52,5.597,767,8133.2,0.0,441.2,3.711,9852.7
C_4dom_8G_s3nu,corpus,native,8,8,none,s3fifo,1,3800,4dom,256,0,117.49,6.3,7.8,8195.7,103617,ef1d4961f886b163,DIFF,89.20,10.487,881,16906.5,0.0,766.3,3.710,9847.8
C_4dom_8G_lru,corpus,native,8,8,none,lru,0,3800,4dom,256,0,120.29,6.3,7.2,8197.2,100587,ef1d4961f886b163,DIFF,87.62,11.849,861,20403.7,0.0,924.8,3.711,9848.7
```

<a id="raw_b04_m2_q3k_embd_offload_csv"></a>

### `b04_m2_q3k_embd_offload.csv`（9 行 · 1,560 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,prompt_tag,n_pred,embd_lazy,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
QE_nat_6G_t8_none,corpus,native,6,8,none,s3fifo,1,2911,std,128,1,0,51.05,4.6,6.3,5753.8,27409,a7451f770b9b489c,EXACT,84.05,7.808,730,13671.7,0.0,586.6,2.842,7299.2
QE_nat_6G_t8_lru,corpus,native,6,8,none,lru,0,2911,std,128,1,0,51.40,4.7,6.1,5750.6,27514,a7451f770b9b489c,EXACT,83.41,8.023,724,14354.1,0.0,639.6,2.843,7303.6
QE_nat_8G_t8_none,corpus,native,8,8,none,s3fifo,1,4959,std,128,1,0,44.24,7.3,11.1,7795.5,27038,a7451f770b9b489c,EXACT,92.49,3.754,832,4330.6,6.2,274.3,4.843,13146.9
QE_nat_8G_t8_lru,corpus,native,8,8,none,lru,0,4959,std,128,1,0,44.84,7.0,10.8,7798.0,26809,a7451f770b9b489c,EXACT,91.78,4.019,848,4362.5,10.2,314.7,4.843,13147.7
QE_nat_8G_t8_d1,corpus,native,8,8,d1,s3fifo,1,4959,std,128,1,0,47.25,3.4,10.2,7833.3,36458,4e69beaf7d17cf3e,EXACT_CORPUS,90.66,4.445,748,5784.7,5.0,321.1,4.843,13148.6
QE_nat_10G_t8_d1,corpus,native,10,8,d1,s3fifo,1,7007,std,128,1,0,45.24,4.9,14.9,9946.1,27891,4e69beaf7d17cf3e,EXACT_CORPUS,95.17,2.376,904,1849.9,31.3,162.6,6.843,18996.3
QE_nat_12G_t8_d1,corpus,native,12,8,d1,s3fifo,1,9055,std,128,1,0,48.90,6.2,16.3,11970.2,27757,4e69beaf7d17cf3e,EXACT_CORPUS,97.79,1.123,1066,760.1,29.5,76.1,8.842,24856.2
QE_4dom_8G_s3nu,corpus,native,8,8,none,s3fifo,1,4959,4dom,256,1,0,63.45,10.6,9.6,7860.2,28545,6b6ae964363f2a23,EXACT_CORPUS,90.53,9.324,1127,10467.0,0.0,672.2,4.843,13146.5
```

<a id="raw_b04_m2_q3k_q4bb_csv"></a>

### `b04_m2_q3k_q4bb.csv`（11 行 · 1,820 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,policy,nu,hot_mib,prompt_tag,n_pred,embd_lazy,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
Q4B_ref_28G_t8_none,stock,native,28,8,none,-,-,0,std,128,1,0,36.23,3.0,11.8,9151.7,325487,38b5e5b18e3de47f,ref,-,-,-,-,-,-,-,-
Q4B_ref_28G_t8_d1,stock,native,28,8,d1,-,-,0,std,128,1,0,37.23,2.1,11.8,9547.4,330520,3757e04fbb82eaa8,ref,-,-,-,-,-,-,-,-
Q4B_nat_6G_t8_none,corpus,native,6,8,none,s3fifo,1,3718,std,128,1,0,51.20,3.1,8.6,5750.3,87583,95377aabc061ee85,EXACT_Q4B,88.45,5.685,679,9650.1,0.0,420.2,3.631,9598.5
Q4B_nat_6G_t8_lru,corpus,native,6,8,none,lru,0,3718,std,128,1,0,44.26,5.6,8.4,5770.7,44572,95377aabc061ee85,EXACT_Q4B,88.15,5.759,724,9792.8,0.0,447.3,3.631,9599.6
Q4B_nat_8G_t8_none,corpus,native,8,8,none,s3fifo,1,5766,std,128,1,0,40.84,8.9,13.8,7781.8,45518,95377aabc061ee85,EXACT_Q4B,94.10,2.971,840,3458.1,4.5,206.0,5.631,15458.9
Q4B_nat_8G_t8_lru,corpus,native,8,8,none,lru,0,5766,std,128,1,0,41.45,9.2,12.8,7793.5,46921,95377aabc061ee85,EXACT_Q4B,93.24,3.314,880,3823.4,0.9,247.0,5.631,15448.2
Q4B_nat_8G_t8_d1,corpus,native,8,8,d1,s3fifo,1,5766,std,128,1,0,42.64,5.1,12.4,7893.2,32713,359ed89be0be57b1,EXACT_Q4B,93.06,3.486,803,3689.5,17.0,240.8,5.631,15461.1
Q4B_nat_10G_t8_d1,corpus,native,10,8,d1,s3fifo,1,7814,std,128,1,0,44.04,7.2,15.6,9938.5,28965,359ed89be0be57b1,EXACT_Q4B,96.39,1.873,988,1356.5,30.1,127.8,7.630,21307.0
Q4B_nat_12G_t8_d1,corpus,native,12,8,d1,s3fifo,1,9862,std,128,1,0,48.09,9.7,17.0,12010.5,30762,359ed89be0be57b1,EXACT_Q4B,98.48,0.810,1275,510.3,21.6,57.0,9.631,27159.1
Q4B_4dom_8G_s3nu,corpus,native,8,8,none,s3fifo,1,5766,4dom,256,1,0,55.25,13.0,12.7,7861.8,44137,04e4a1eb3dd9d760,EXACT_Q4B,94.10,5.825,1011,6986.7,0.0,422.9,5.631,15454.5
```

<a id="raw_b04_m3_iq3xxs_stock_csv"></a>

### `b04_m3_iq3xxs_stock.csv`（14 行 · 1,899 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,rtr,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
S_nat_28G_t8_rtr_none,stock,native,28,8,none,1,-,-,0,std,128,0,61.25,64.39,13.84,27479.4,37,a21902ea2f7fa3eb,ref,-,-,-,-,-,-,-,-
S_nat_28G_t8_rtr_d1,stock,native,28,8,d1,1,-,-,0,std,128,0,59.25,48.27,20.09,27924.6,294,cfeeec9e2a81690a,ref,-,-,-,-,-,-,-,-
S_nat_28G_t8_rtr_none_4dom,stock,native,28,8,none,1,-,-,0,4dom,256,0,70.05,110.93,14.44,27479.3,44,1a963539b88d6c44,ref,-,-,-,-,-,-,-,-
S_nat_28G_t8_raw_none,stock,native,28,8,none,0,-,-,0,std,128,0,36.03,1.37,9.57,8161.9,150743,a9b5838b9767be3e,ref,-,-,-,-,-,-,-,-
S_avx2_28G_t4_rtr_none,stock,avx2,28,4,none,1,-,-,0,std,128,0,65.45,34.12,9.76,27362.3,181,c9a5be8b7017f00d,ref,-,-,-,-,-,-,-,-
S_avx2_28G_t4_rtr_d1,stock,avx2,28,4,d1,1,-,-,0,std,128,0,63.85,26.19,12.72,27820.6,147,3e3c4d2075d8c457,ref,-,-,-,-,-,-,-,-
S_avx2_28G_t8_rtr_none,stock,avx2,28,8,none,1,-,-,0,std,128,0,60.84,64.92,14.34,27363.3,50,c872368e8bb67fcf,ref,-,-,-,-,-,-,-,-
S_nat_6G_t8_raw_none,stock,native,6,8,none,0,-,-,0,std,128,0,46.50,1.37,5.77,5680.0,236923,a9b5838b9767be3e,ref,-,-,-,-,-,-,-,-
S_nat_8G_t8_raw_none,stock,native,8,8,none,0,-,-,0,std,128,0,39.00,1.37,8.70,7570.2,167364,a9b5838b9767be3e,ref,-,-,-,-,-,-,-,-
S_nat_10G_t8_raw_none,stock,native,10,8,none,0,-,-,0,std,128,0,37.60,1.37,9.51,8155.1,149902,a9b5838b9767be3e,ref,-,-,-,-,-,-,-,-
S_nat_12G_t8_raw_none,stock,native,12,8,none,0,-,-,0,std,128,0,37.46,1.38,9.40,8156.2,152160,a9b5838b9767be3e,ref,-,-,-,-,-,-,-,-
S_nat_16G_t8_raw_none,stock,native,16,8,none,0,-,-,0,std,128,0,37.00,1.37,9.59,8156.6,151182,a9b5838b9767be3e,ref,-,-,-,-,-,-,-,-
S_nat_16G_t8_rtr_none,stock,native,16,8,none,1,-,-,0,std,128,0,65.41,24.50,13.50,16392.2,9087,a21902ea2f7fa3eb,ref,-,-,-,-,-,-,-,-
```

<a id="raw_b04_m3_iq3xxs_corpus_csv"></a>

### `b04_m3_iq3xxs_corpus.csv`（22 行 · 3,679 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,rtr,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms
C_nat_6G_t8_none,corpus,native,6,8,none,1,s3fifo,1,2343,std,128,0,88.42,3.20,5.16,6149.0,10949,a21902ea2f7fa3eb,EXACT,82.44,7.957,819,12383.7,0.0,659.6,2.288,5694.8
C_nat_8G_t8_none,corpus,native,8,8,none,1,s3fifo,1,4391,std,128,0,84.02,4.10,8.14,8196.6,10448,a21902ea2f7fa3eb,EXACT,91.37,3.964,835,4361.2,10.3,322.5,4.288,11540.3
C_nat_10G_t8_none,corpus,native,10,8,none,1,s3fifo,1,6439,std,128,0,85.87,5.62,10.11,10243.9,10163,a21902ea2f7fa3eb,EXACT,95.17,2.304,866,1902.3,30.1,173.8,6.288,17391.8
C_nat_12G_t8_none,corpus,native,12,8,none,1,s3fifo,1,8487,std,128,0,89.52,7.84,11.14,12290.6,10606,a21902ea2f7fa3eb,EXACT,97.80,1.079,928,665.1,44.1,79.2,8.287,23249.5
C_nat_16G_t8_none,corpus,native,16,8,none,1,s3fifo,1,12583,std,128,0,97.02,16.25,13.26,16387.7,7050,a21902ea2f7fa3eb,EXACT,100.00,0.000,0,0.0,0.0,0.0,11.699,33233.6
C_nat_20G_t8_none,corpus,native,20,8,none,1,s3fifo,1,13180,std,128,0,95.32,23.20,13.59,20482.8,4661,a21902ea2f7fa3eb,EXACT,100.00,0.000,0,0.0,0.0,0.0,11.699,33240.2
C_nat_6G_t8_d1,corpus,native,6,8,d1,1,s3fifo,1,2343,std,128,0,95.57,2.79,4.64,6149.2,11774,cfeeec9e2a81690a,EXACT,76.71,10.145,601,21983.5,0.0,843.0,2.288,5680.1
C_nat_8G_t8_d1,corpus,native,8,8,d1,1,s3fifo,1,4391,std,128,0,85.82,3.67,9.09,8198.1,10938,cfeeec9e2a81690a,EXACT,88.36,5.222,696,8401.3,0.0,416.4,4.288,11544.1
C_nat_10G_t8_d1,corpus,native,10,8,d1,1,s3fifo,1,6439,std,128,0,85.47,5.02,13.24,10244.8,11077,cfeeec9e2a81690a,EXACT,93.35,3.099,801,3547.3,10.5,239.3,6.288,17391.8
C_nat_12G_t8_d1,corpus,native,12,8,d1,1,s3fifo,1,8487,std,128,0,87.72,7.97,16.87,12293.2,10945,cfeeec9e2a81690a,EXACT,96.69,1.605,956,1230.9,28.4,123.1,8.287,23242.3
C_nat_16G_t8_d1,corpus,native,16,8,d1,1,s3fifo,1,12583,std,128,0,95.32,41.21,18.73,16387.8,7166,cfeeec9e2a81690a,EXACT,100.00,0.000,0,0.0,0.0,0.0,11.699,33244.0
C_nat_20G_t8_d1,corpus,native,20,8,d1,1,s3fifo,1,13180,std,128,0,93.32,46.25,18.63,20486.3,4447,cfeeec9e2a81690a,EXACT,100.00,0.000,0,0.0,0.0,0.0,11.699,33245.9
C_avx2_6G_t4_none,corpus,avx2,6,4,none,1,s3fifo,1,2343,std,128,0,88.17,3.07,5.23,6147.4,7732,c9a5be8b7017f00d,EXACT_T4,82.88,7.703,899,8901.5,0.0,624.8,2.288,5678.1
C_avx2_8G_t4_none,corpus,avx2,8,4,none,1,s3fifo,1,4391,std,128,0,86.87,3.90,6.91,8196.5,7815,c9a5be8b7017f00d,EXACT_T4,91.39,3.939,867,3136.9,32.6,305.0,4.288,11540.8
C_avx2_8G_t8_none,corpus,avx2,8,8,none,1,s3fifo,1,4391,std,128,0,83.82,3.91,8.30,8196.2,11006,c872368e8bb67fcf,EXACT,91.39,3.943,810,4637.3,7.0,309.2,4.288,11543.8
C_avx2_12G_t4_none,corpus,avx2,12,4,none,1,s3fifo,1,8487,std,128,0,93.77,7.19,8.28,12294.7,8253,c9a5be8b7017f00d,EXACT_T4,97.78,1.085,946,533.6,54.6,74.6,8.287,23240.5
C_avx2_16G_t4_d1,corpus,avx2,16,4,d1,1,s3fifo,1,12583,std,128,0,100.18,13.72,12.77,16387.3,8293,3e3c4d2075d8c457,EXACT,100.00,0.000,0,0.0,0.0,0.0,11.699,33242.0
C_nat_8G_t8_s3uni,corpus,native,8,8,none,1,s3fifo,0,4391,std,128,0,84.87,4.01,7.83,8194.9,10811,a21902ea2f7fa3eb,EXACT,90.49,4.257,843,5069.7,2.0,356.9,4.288,11537.1
C_nat_8G_t8_lru,corpus,native,8,8,none,1,lru,0,4391,std,128,0,82.37,4.03,9.29,8194.9,10640,a21902ea2f7fa3eb,EXACT,92.48,3.341,882,2584.3,33.4,287.4,4.288,11541.0
C_4dom_8G_s3nu,corpus,native,8,8,none,1,s3fifo,1,4391,4dom,256,0,105.33,9.17,7.65,8196.8,11029,1a963539b88d6c44,EXACT,88.65,10.496,1056,11962.0,0.0,847.7,4.288,11545.8
C_4dom_8G_lru,corpus,native,8,8,none,1,lru,0,4391,4dom,256,0,102.73,9.01,8.31,8197.5,11290,1a963539b88d6c44,EXACT,89.34,9.648,1078,9449.6,0.0,803.0,4.288,11543.3
```

<a id="raw_b04_m3_iq3xxs_q4bb_csv"></a>

### `b04_m3_iq3xxs_q4bb.csv`（12 行 · 2,000 B）

```csv
run_id,mode,isa,ram_gb,threads,spec,offload_embd,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms,embd_deferred
IQ4B_ref_28G_t8_none,stock,native,28,8,none,0,-,-,0,std,128,0,64.25,51.19,13.31,27116.7,288,993ac21370d2c3e1,ref,-,-,-,-,-,-,-,-,0
IQ4B_ref_28G_t8_d1,stock,native,28,8,d1,0,-,-,0,std,128,0,62.66,35.34,16.11,27577.4,249,4ff4ab1ff770fcdd,ref,-,-,-,-,-,-,-,-,0
IQ4B_nat_6G_t8_none,corpus,native,6,8,none,1,s3fifo,1,3655,std,128,0,41.85,3.83,7.42,5647.3,5198,993ac21370d2c3e1,EXACT,89.48,4.752,826,6629.0,0.0,451.0,3.569,9492.4,1
IQ4B_nat_6G_t8_lru,corpus,native,6,8,none,1,lru,0,3655,std,128,0,39.65,3.80,8.37,5666.3,5340,993ac21370d2c3e1,EXACT,90.88,4.040,913,4271.5,5.8,402.4,3.569,9447.6,1
IQ4B_nat_8G_t8_none,corpus,native,8,8,none,1,s3fifo,1,5703,std,128,0,42.66,5.21,9.39,7614.3,5224,993ac21370d2c3e1,EXACT,93.96,2.836,861,3363.3,0.3,273.9,5.569,15300.3,1
IQ4B_nat_8G_t8_lru,corpus,native,8,8,none,1,lru,0,5703,std,128,0,42.45,4.99,9.69,7717.3,5188,993ac21370d2c3e1,EXACT,94.67,2.393,867,2509.1,11.2,224.1,5.569,15324.3,1
IQ4B_nat_8G_t8_d1,corpus,native,8,8,d1,1,s3fifo,1,5703,std,128,0,43.91,5.79,9.81,7895.4,5063,4ff4ab1ff770fcdd,EXACT,91.72,3.699,834,4795.2,0.0,331.4,5.569,15462.0,1
IQ4B_nat_8G_t8_d1_lru,corpus,native,8,8,d1,1,lru,0,5703,std,128,0,42.30,5.68,10.92,7845.9,5110,4ff4ab1ff770fcdd,EXACT,92.66,3.123,890,3469.9,3.5,293.6,5.569,15313.9,1
IQ4B_nat_10G_t8_d1,corpus,native,10,8,d1,1,s3fifo,1,7751,std,128,0,46.20,9.79,11.92,9919.3,5054,4ff4ab1ff770fcdd,EXACT,95.57,2.056,1033,2191.2,0.0,187.5,7.569,21298.5,1
IQ4B_nat_12G_t8_d1,corpus,native,12,8,d1,1,s3fifo,1,9799,std,128,0,49.36,21.63,13.66,11913.7,5073,4ff4ab1ff770fcdd,EXACT,98.32,0.812,1521,760.3,0.0,65.6,9.569,27157.3,1
IQ4B_4dom_8G_lru,corpus,native,8,8,none,1,lru,0,5703,4dom,256,0,60.27,11.43,9.19,7727.7,5600,6f4a79a8619de968,-,92.94,6.463,1201,6320.3,0.0,598.7,5.569,15616.4,1
```

<a id="raw_b04_m3_embd_s3fix_csv"></a>

### `b04_m3_embd_s3fix.csv`（16 行 · 2,625 B）

```csv
run_id,isa,ram_gb,threads,spec,offload_embd,policy,nu,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,sha16,parity,hits_pct,cold_gib,io_eff_mibs,io_wait_ms,hidden_pct,promo_ms,preload_gib,preload_ms,embd_deferred
F_nat_8G_t8_s3nu_std,native,8,8,none,0,s3fifo,1,4391,std,128,0,119.54,2.00,6.39,8198.5,10367,a21902ea2f7fa3eb,EXACT,90.95,4.137,471,8486.2,5.7,345.7,4.288,11548.7,0
F_nat_8G_t8_s3nu_4dom,native,8,8,none,0,s3fifo,1,4391,4dom,256,0,116.64,9.11,7.66,8195.9,11143,1a963539b88d6c44,EXACT,88.62,10.539,1079,11425.6,0.0,865.5,4.288,11576.5,0
E_nat_6G_t8_none,native,6,8,none,1,s3fifo,1,3385,std,128,0,40.60,3.69,7.65,5593.6,5727,a21902ea2f7fa3eb,EXACT,88.13,5.375,851,6492.3,0.0,451.5,3.305,8670.1,1
E_nat_6G_t8_lru,native,6,8,none,1,lru,0,3385,std,128,0,38.35,3.70,8.75,5590.8,5792,a21902ea2f7fa3eb,EXACT,89.28,4.783,951,4336.5,15.8,405.9,3.306,8654.4,1
E_nat_6G_t8_d1,native,6,8,d1,1,s3fifo,1,3385,std,128,0,45.00,3.90,6.85,5773.6,5537,cfeeec9e2a81690a,EXACT,84.21,6.955,679,12697.8,0.0,587.2,3.305,8652.1,1
E_nat_8G_t8_none,native,8,8,none,1,s3fifo,1,5433,std,128,0,41.70,4.86,9.85,7565.8,5618,a21902ea2f7fa3eb,EXACT,93.19,3.186,849,3121.7,18.8,250.0,5.306,14579.7,1
E_nat_8G_t8_lru,native,8,8,none,1,lru,0,5433,std,128,0,40.00,4.77,11.07,7666.1,5612,a21902ea2f7fa3eb,EXACT,94.08,2.647,879,1909.5,38.1,228.2,5.305,14509.3,1
E_nat_8G_t8_d1,native,8,8,d1,1,s3fifo,1,5433,std,128,0,42.15,5.51,10.61,7847.7,5558,cfeeec9e2a81690a,EXACT,90.69,4.241,791,5969.3,0.0,337.5,5.306,14701.6,1
E_nat_10G_t8_d1,native,10,8,d1,1,s3fifo,1,7481,std,128,0,43.25,9.08,14.50,9874.3,5515,cfeeec9e2a81690a,EXACT,94.80,2.464,957,2338.6,11.3,185.4,7.306,20727.3,1
E_nat_12G_t8_d1,native,12,8,d1,1,s3fifo,1,9529,std,128,0,46.26,19.72,17.43,11866.8,5494,cfeeec9e2a81690a,EXACT,97.88,1.052,1443,631.3,15.5,76.9,9.306,26222.5,1
E_4dom_6G_s3nu,native,6,8,none,1,s3fifo,1,3385,4dom,256,0,69.01,8.13,6.25,5616.7,5971,1a963539b88d6c44,EXACT,84.97,13.778,925,20148.9,0.0,1137.3,3.305,8669.3,1
E_4dom_8G_s3nu,native,8,8,none,1,s3fifo,1,5433,4dom,256,0,58.01,11.22,9.65,7626.7,5891,1a963539b88d6c44,EXACT,91.30,8.180,1219,6494.8,5.5,648.2,5.306,14514.6,1
E_avx2_6G_t4_none,avx2,6,4,none,1,s3fifo,1,3385,std,128,0,43.15,3.57,6.67,5570.2,4544,c9a5be8b7017f00d,EXACT,88.23,5.292,890,4941.4,18.9,429.3,3.305,8658.6,1
E_avx2_8G_t4_none,avx2,8,4,none,1,s3fifo,1,5433,std,128,0,44.60,4.65,7.93,7542.5,4332,c9a5be8b7017f00d,EXACT,93.16,3.192,890,2298.7,37.4,239.3,5.306,14523.1,1
E_avx2_8G_t4_d1,avx2,8,4,d1,1,s3fifo,1,5433,std,128,0,43.60,5.51,9.35,7822.7,4364,3e3c4d2075d8c457,EXACT,90.77,4.155,910,3945.1,15.6,314.9,5.306,14526.5,1
```

## 附录 D　13 份 40 层解剖、动态 Top-K / HotSub / 解耦归一化与静态 REAP 原始资料

<a id="raw_b04_dynk_40layer_sens_csv"></a>

### `b04_dynk_40layer_sens.csv`（41 行 · 2,696 B）

```csv
layer,layer_type,ppl,ppl_err,mean_kld,kld_err,same_top1_pct,avg_k,elapsed_s
0,DeltaNet,8.303846,0.426956,0.023641,0.001176,93.020,7.899,59.18
1,DeltaNet,8.359830,0.433019,0.023498,0.001321,92.471,7.899,58.75
2,DeltaNet,8.383347,0.432830,0.023410,0.001274,92.863,7.899,58.88
3,QSA,8.388635,0.432651,0.024957,0.001237,92.941,7.899,58.76
4,DeltaNet,8.318291,0.427676,0.022580,0.001155,93.333,7.899,58.96
5,DeltaNet,8.346083,0.430665,0.020945,0.001077,94.314,7.899,58.57
6,DeltaNet,8.328446,0.429508,0.021879,0.001087,93.216,7.899,58.53
7,QSA,8.369420,0.432007,0.023784,0.001255,92.863,7.899,58.75
8,DeltaNet,8.373970,0.432859,0.021485,0.001045,93.176,7.899,58.53
9,DeltaNet,8.337580,0.430131,0.019640,0.001380,93.608,7.899,58.72
10,DeltaNet,8.370895,0.431229,0.022485,0.001243,92.314,7.899,58.83
11,QSA,8.298750,0.427173,0.019950,0.000927,93.490,7.899,58.67
12,DeltaNet,8.290457,0.425613,0.018569,0.000751,94.275,7.899,58.57
13,DeltaNet,8.304680,0.428245,0.018753,0.000829,92.941,7.899,59.84
14,DeltaNet,8.443531,0.435646,0.025076,0.001711,93.569,7.899,58.10
15,QSA,8.323686,0.428138,0.019405,0.000781,93.686,7.899,58.52
16,DeltaNet,8.359703,0.430666,0.018309,0.000682,93.922,7.899,58.12
17,DeltaNet,8.383665,0.434223,0.017885,0.000694,93.373,7.899,38.63
18,DeltaNet,8.373214,0.432820,0.020721,0.002714,93.765,7.899,38.42
19,QSA,8.368648,0.430922,0.022189,0.000793,92.627,7.899,38.44
20,DeltaNet,8.362380,0.430224,0.027854,0.001235,92.275,7.899,38.42
21,DeltaNet,8.385525,0.433507,0.019959,0.000856,93.059,7.899,38.22
22,DeltaNet,8.389456,0.432276,0.015218,0.000571,93.725,7.899,38.43
23,QSA,8.406967,0.434231,0.014213,0.000521,94.588,7.899,38.42
24,DeltaNet,8.496083,0.441794,0.025080,0.001267,92.392,7.899,38.22
25,DeltaNet,8.415452,0.435935,0.018428,0.000869,92.980,7.899,38.22
26,DeltaNet,8.387326,0.432757,0.014188,0.000596,94.471,7.899,38.42
27,QSA,8.352481,0.431590,0.014933,0.000608,93.725,7.899,38.22
28,DeltaNet,8.339482,0.430281,0.011968,0.000423,94.941,7.899,38.42
29,DeltaNet,8.383185,0.433275,0.009208,0.000436,95.765,7.899,38.42
30,DeltaNet,8.411406,0.436651,0.010154,0.000395,95.137,7.899,38.42
31,QSA,8.386883,0.434124,0.014677,0.000901,94.941,7.899,38.42
32,DeltaNet,8.405917,0.434771,0.015559,0.001133,94.941,7.899,38.22
33,DeltaNet,8.402457,0.435500,0.013354,0.000759,95.373,7.899,38.62
34,DeltaNet,8.437896,0.437598,0.012873,0.001008,95.255,7.899,38.43
35,QSA,8.366436,0.431364,0.012949,0.000672,94.824,7.899,38.42
36,DeltaNet,8.466897,0.438123,0.016332,0.000881,93.882,7.899,38.22
37,DeltaNet,8.387183,0.432188,0.013901,0.000682,94.118,7.899,38.42
38,DeltaNet,8.486684,0.437477,0.014110,0.000473,94.471,7.899,38.42
39,QSA,8.446631,0.433151,0.017421,0.000806,93.059,7.949,38.22
```

<a id="raw_b04_dynk_40layer_config_json"></a>

### `b04_dynk_40layer_config.json`（53 行 · 780 B）

```json
{
  "qsa_mean_kld": 0.018448,
  "deltanet_mean_kld": 0.018569,
  "ranked_layers_desc": [
    0,
    20,
    24,
    14,
    3,
    7,
    1,
    2,
    4,
    10,
    19,
    6,
    8,
    5,
    18,
    21,
    11,
    9,
    15,
    13,
    12,
    25,
    16,
    17,
    39,
    36,
    32,
    22,
    27,
    31,
    23,
    26,
    38,
    37,
    33,
    35,
    34,
    28,
    30,
    29
  ],
  "dir1_40l": "8,8,8,8,8,7,7,8,7,7,8,7,5,7,8,7,5,5,7,7,8,7,5,4,8,5,4,5,4,4,4,5,5,4,4,4,5,4,4,5",
  "dir1_40l_mean_k": 6.0,
  "combo_kmin": "8,7,7,7,6,6,6,7,6,6,6,6,5,6,7,6,5,5,6,6,7,6,5,4,7,5,4,5,4,4,4,5,5,4,4,4,5,4,4,5",
  "combo_kmax": "8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,7,8,8,7,8,7,7,7,8,8,7,7,7,8,7,7,8",
  "tau": "0.80",
  "hot_tau": "1.0",
  "alpha": "0.0"
}
```

<a id="raw_b04_dynk_probe_wt2_layers_csv"></a>

### `b04_dynk_probe_wt2_layers.csv`（41 行 · 13,733 B）

```csv
layer,tokens,out_tokens,h_norm,w0,w1,w2,w3,w4,w5,w6,w7,norm0,norm1,norm2,norm3,norm4,norm5,norm6,norm7,reap0,reap1,reap2,reap3,reap4,reap5,reap6,reap7,cos0,cos1,cos2,cos3,cos4,cos5,cos6,cos7,k_p75,k_p80,k_p85,k_p90,k_p92,k_p95,k_elbow
0,20482,5122,0.971283,0.259763,0.175133,0.134430,0.105935,0.090843,0.082550,0.077388,0.073958,3.55047,3.37710,2.93655,2.40714,1.89500,1.60620,1.43057,1.33457,0.92757,0.59438,0.40130,0.26214,0.17881,0.13710,0.11340,0.10052,0.20524,0.19676,0.18156,0.14840,0.11175,0.08704,0.06820,0.05764,5.2185,5.7002,6.4605,6.9485,7.4225,7.8903,3.4703
1,20482,5122,0.980787,0.213225,0.157952,0.130982,0.115049,0.104734,0.097512,0.092203,0.088343,2.47365,2.17115,1.99393,1.85574,1.74520,1.66157,1.58392,1.52320,0.53327,0.34619,0.26274,0.21499,0.18424,0.16344,0.14736,0.13582,0.08082,0.07103,0.06168,0.05364,0.04669,0.04151,0.03701,0.03274,5.8010,6.1938,6.9115,7.1621,7.7657,8.0000,3.3432
2,20482,5122,0.979910,0.214796,0.159797,0.131273,0.114598,0.103870,0.096653,0.091449,0.087564,3.05570,2.75393,2.52271,2.33200,2.19495,2.09395,2.00078,1.94567,0.66670,0.44462,0.33399,0.26880,0.22901,0.20333,0.18371,0.17107,0.06177,0.05440,0.04728,0.04144,0.03659,0.03230,0.02813,0.02529,5.7846,6.1622,6.9048,7.1369,7.7494,7.9996,3.3881
3,20482,5122,0.975597,0.230246,0.163061,0.131024,0.111917,0.100307,0.092659,0.087365,0.083420,2.87832,2.74254,2.49994,2.32977,2.18501,2.08842,2.01204,1.95713,0.66706,0.45241,0.32974,0.26289,0.22100,0.19487,0.17697,0.16435,0.04114,0.03926,0.03542,0.03080,0.02684,0.02303,0.02071,0.01839,5.6401,6.0756,6.7986,7.0816,7.6091,7.9990,3.3377
4,20482,5122,0.969162,0.245545,0.168172,0.131975,0.110538,0.096916,0.087835,0.081759,0.077261,4.30941,3.59149,3.16695,2.85857,2.68371,2.54311,2.40131,2.34132,1.08551,0.61300,0.42357,0.31886,0.26333,0.22672,0.19909,0.18343,0.08465,0.07471,0.06274,0.05156,0.04384,0.03741,0.03196,0.02840,5.4260,5.9327,6.5991,7.0479,7.4206,7.9762,3.3500
5,20482,5122,0.978584,0.218879,0.156719,0.130467,0.114486,0.103897,0.096689,0.091386,0.087477,4.06740,3.62716,3.31225,3.07315,2.89638,2.75335,2.63916,2.55633,0.90336,0.57640,0.43764,0.35564,0.30206,0.26723,0.24199,0.22452,0.03863,0.03461,0.03088,0.02711,0.02376,0.02140,0.01909,0.01742,5.7696,6.1568,6.8817,7.1427,7.7526,7.9918,3.3119
6,20482,5122,0.968112,0.253198,0.164479,0.128035,0.109038,0.096894,0.088508,0.082272,0.077576,5.88058,5.21652,4.77953,4.51675,4.32645,4.20031,4.09156,3.98207,1.52096,0.87118,0.61889,0.49633,0.42218,0.37356,0.33799,0.30995,0.02792,0.02622,0.02371,0.02097,0.01909,0.01734,0.01527,0.01407,5.4386,5.9218,6.6207,7.0334,7.4415,7.9689,3.2393
7,20482,5122,0.969423,0.244198,0.165812,0.132303,0.112009,0.098614,0.088887,0.081712,0.076466,5.97731,4.92622,4.58493,4.35770,4.13821,4.00015,3.87517,3.76616,1.50516,0.82647,0.61189,0.49095,0.40924,0.35647,0.31796,0.28913,0.02406,0.02304,0.02117,0.01896,0.01682,0.01483,0.01321,0.01164,5.4366,5.9192,6.6012,7.0214,7.4105,7.9634,3.3110
8,20482,5122,0.975803,0.220195,0.159485,0.132575,0.115263,0.103364,0.095194,0.089227,0.084696,3.67677,3.25059,3.03701,2.84378,2.67384,2.60497,2.52241,2.45451,0.81876,0.52287,0.40575,0.33042,0.27813,0.24923,0.22626,0.20894,0.03054,0.02674,0.02420,0.02122,0.01843,0.01659,0.01488,0.01284,5.7092,6.1053,6.8359,7.1015,7.6570,7.9974,3.3622
9,20482,5122,0.979778,0.209730,0.152990,0.129638,0.115643,0.106350,0.099784,0.094850,0.091014,3.57611,3.19065,2.96661,2.79019,2.66808,2.56377,2.49162,2.42583,0.76492,0.49198,0.38683,0.32395,0.28480,0.25683,0.23720,0.22148,0.03234,0.02850,0.02540,0.02226,0.02013,0.01792,0.01622,0.01476,5.8566,6.2728,6.9413,7.2246,7.8307,8.0000,3.3029
10,20482,5122,0.968967,0.218802,0.160182,0.132137,0.114992,0.103479,0.095515,0.089699,0.085195,3.64299,3.23235,3.02818,2.87606,2.76423,2.67659,2.60158,2.54618,0.82794,0.52125,0.40193,0.33093,0.28674,0.25613,0.23406,0.21725,0.03593,0.03179,0.02824,0.02527,0.02259,0.02026,0.01816,0.01658,5.7107,6.1285,6.8340,7.1213,7.6635,7.9979,3.3815
11,20482,5122,0.973899,0.201039,0.153432,0.131090,0.117439,0.107907,0.101090,0.095954,0.092048,3.29173,3.07874,2.54017,2.42232,2.30003,2.22196,2.14620,2.08354,0.70990,0.48880,0.33399,0.28496,0.24854,0.22502,0.20607,0.19182,0.03345,0.02973,0.02533,0.02344,0.02080,0.01901,0.01691,0.01545,5.8968,6.2946,6.9573,7.2361,7.8725,7.9998,3.3919
12,20482,5122,0.976727,0.197565,0.151979,0.130307,0.117442,0.108768,0.102437,0.097590,0.093911,3.63599,3.08210,2.85549,2.69662,2.57180,2.49288,2.39394,2.33327,0.76066,0.47312,0.37447,0.31772,0.28016,0.25544,0.23368,0.21923,0.02966,0.02660,0.02401,0.02184,0.01983,0.01816,0.01666,0.01527,5.9192,6.3581,6.9697,7.2954,7.9026,8.0000,3.3555
13,20482,5122,0.975873,0.198293,0.150344,0.129255,0.117174,0.109002,0.102915,0.098313,0.094704,3.62624,3.27456,3.05456,2.86573,2.73999,2.63871,2.54056,2.45885,0.72710,0.49741,0.39756,0.33729,0.29972,0.27247,0.25046,0.23361,0.03402,0.02974,0.02707,0.02459,0.02269,0.02050,0.01940,0.01754,5.9253,6.3930,6.9680,7.3312,7.9150,7.9981,3.3170
14,20482,5122,0.961391,0.231160,0.166580,0.134773,0.114472,0.100416,0.090602,0.083534,0.078464,5.72533,5.01725,4.41923,3.94464,3.58331,3.32963,3.11118,2.97172,1.32737,0.84187,0.60469,0.45784,0.36567,0.30679,0.26395,0.23629,0.07790,0.07015,0.06082,0.05332,0.04567,0.03921,0.03275,0.02692,5.5113,5.9761,6.6682,7.0470,7.4646,7.9830,3.4256
15,20482,5122,0.947608,0.261991,0.161166,0.126030,0.107551,0.096073,0.087969,0.081924,0.077295,3.58988,3.29717,3.10910,2.92911,2.80880,2.73025,2.68129,2.64289,0.94447,0.53773,0.39464,0.31629,0.27003,0.23992,0.21915,0.20333,0.02591,0.02423,0.02258,0.01992,0.01816,0.01659,0.01510,0.01416,5.4114,5.8975,6.5980,7.0240,7.4520,7.9457,3.1578
16,20482,5122,0.962893,0.212477,0.157350,0.132088,0.116026,0.105349,0.097602,0.091786,0.087322,3.14409,2.88793,2.76553,2.66017,2.56933,2.51037,2.45868,2.39340,0.67723,0.45633,0.36607,0.30991,0.27095,0.24548,0.22624,0.20937,0.01931,0.01754,0.01652,0.01509,0.01355,0.01254,0.01167,0.01064,5.7952,6.1572,6.8935,7.1323,7.7505,7.9977,3.3583
17,20482,5122,0.970913,0.203298,0.153859,0.130528,0.116683,0.107466,0.100703,0.095689,0.091774,5.82931,5.46388,5.10973,4.81997,4.58835,4.38843,4.25438,4.09588,1.20541,0.84952,0.67092,0.56452,0.49333,0.44117,0.40571,0.37424,0.02867,0.02772,0.02582,0.02418,0.02219,0.01995,0.01908,0.01763,5.8760,6.2973,6.9467,7.2411,7.8523,7.9997,3.3550
18,20482,5122,0.954401,0.229017,0.166645,0.135994,0.115431,0.101017,0.090691,0.083267,0.077936,4.15712,3.83357,3.53665,3.29683,3.08070,2.93944,2.82762,2.73083,0.95461,0.64042,0.48358,0.38326,0.31402,0.26928,0.23817,0.21524,0.06037,0.05784,0.05132,0.04442,0.03862,0.03333,0.02900,0.02534,5.5116,5.9631,6.6686,7.0263,7.4420,7.9834,3.5338
19,20482,5122,0.945495,0.262889,0.171928,0.131245,0.107562,0.093787,0.084079,0.076777,0.071733,5.43559,4.85903,4.73562,4.48441,4.25320,4.15525,4.02811,3.93939,1.45760,0.84758,0.62671,0.48539,0.39976,0.34983,0.30872,0.28174,0.02085,0.01990,0.01793,0.01691,0.01513,0.01425,0.01263,0.01158,5.2426,5.7969,6.4399,6.9846,7.2785,7.9332,3.2588
20,20482,5122,0.960982,0.210498,0.158823,0.133163,0.116862,0.105504,0.097409,0.091310,0.086431,5.82368,5.21285,4.89832,4.70702,4.50779,4.36367,4.26137,4.18107,1.24334,0.83482,0.65575,0.55183,0.47815,0.42646,0.39039,0.36271,0.02200,0.01906,0.01727,0.01588,0.01406,0.01278,0.01237,0.01101,5.7625,6.1573,6.8621,7.1366,7.7062,7.9978,3.4295
21,20482,5122,0.964876,0.209943,0.156059,0.131444,0.116188,0.106006,0.098587,0.093056,0.088717,5.48956,5.25061,4.95913,4.69948,4.53517,4.36631,4.26389,4.19089,1.15379,0.82356,0.65632,0.54884,0.48332,0.43228,0.39796,0.37318,0.02351,0.02150,0.01954,0.01769,0.01627,0.01496,0.01391,0.01313,5.7977,6.2142,6.8849,7.1839,7.7685,7.9918,3.3548
22,20482,5122,0.965517,0.190588,0.150308,0.130754,0.118548,0.110344,0.104244,0.099503,0.095711,15.75265,13.19889,11.45265,10.52919,9.75903,9.15735,8.74902,8.42612,3.21414,2.01298,1.50612,1.25302,1.07806,0.95491,0.86981,0.80514,0.03287,0.02829,0.02488,0.02163,0.01989,0.01797,0.01621,0.01500,5.9353,6.4459,6.9694,7.3699,7.9216,7.9996,3.3857
23,20482,5122,0.964260,0.196553,0.150912,0.130303,0.117976,0.109321,0.102927,0.097992,0.094016,16.54023,14.18176,12.77446,11.60598,10.94286,10.41173,9.88684,9.59649,3.33217,2.17460,1.67752,1.37873,1.20142,1.07379,0.97094,0.90305,0.02996,0.02607,0.02288,0.02036,0.01856,0.01689,0.01555,0.01437,5.8949,6.3953,6.9437,7.3311,7.8778,7.9983,3.3577
24,20482,5122,0.957673,0.214067,0.161722,0.134741,0.117192,0.104690,0.095570,0.088678,0.083340,10.55224,9.54093,8.66950,7.92511,7.36179,6.91331,6.62010,6.38698,2.29142,1.56104,1.18161,0.93760,0.77581,0.66366,0.58939,0.53414,0.03193,0.02878,0.02620,0.02283,0.02056,0.01852,0.01684,0.01472,5.6859,6.0974,6.7966,7.1030,7.6183,7.9872,3.4567
25,20482,5122,0.950559,0.269194,0.166631,0.126656,0.106732,0.093959,0.084924,0.078493,0.073412,8.78962,7.90497,7.16735,6.80180,6.48685,6.15240,5.92591,5.79934,2.40379,1.32728,0.91680,0.73202,0.61388,0.52677,0.46769,0.42830,0.01181,0.01172,0.01079,0.00982,0.00895,0.00793,0.00704,0.00657,5.2809,5.8213,6.4736,7.0023,7.3346,7.9225,3.1438
26,20482,5122,0.955879,0.209066,0.158805,0.134375,0.117758,0.105873,0.097254,0.090839,0.086030,29.15991,25.29547,22.28829,19.72026,17.44718,15.72206,14.37030,13.50141,6.16755,4.06177,3.04146,2.35966,1.87549,1.54857,1.31790,1.17112,0.04002,0.03756,0.03238,0.02797,0.02244,0.01914,0.01588,0.01401,5.7449,6.1385,6.8496,7.1261,7.6947,7.9891,3.5243
27,20482,5122,0.953799,0.243638,0.162352,0.129929,0.111280,0.099180,0.090458,0.084092,0.079070,10.45288,9.33664,8.53926,7.98836,7.59191,7.33939,7.13075,7.01185,2.57914,1.53062,1.11666,0.89593,0.76046,0.67260,0.60669,0.56088,0.01217,0.01117,0.00989,0.00878,0.00828,0.00729,0.00651,0.00608,5.4842,5.9502,6.6400,7.0415,7.5051,7.9410,3.3026
28,20482,5122,0.953607,0.234759,0.162216,0.131322,0.113233,0.101099,0.092193,0.085345,0.079834,7.97420,7.71799,7.35011,6.86058,6.57552,6.31381,6.15587,6.00290,1.87710,1.25693,0.97484,0.78473,0.67007,0.58547,0.52871,0.48223,0.00916,0.00913,0.00847,0.00755,0.00693,0.00614,0.00535,0.00503,5.5413,5.9489,6.6885,7.0124,7.5277,7.9418,3.3596
29,20482,5122,0.950337,0.249713,0.167109,0.131288,0.110202,0.096899,0.087679,0.081036,0.076074,10.51923,9.48071,8.67439,8.09569,7.58776,7.28741,7.03105,6.80885,2.61383,1.59780,1.15527,0.90676,0.74678,0.64978,0.57716,0.52259,0.01138,0.01153,0.01020,0.00924,0.00796,0.00724,0.00633,0.00546,5.3782,5.8617,6.5550,6.9949,7.4155,7.9255,3.3336
30,20482,5122,0.955332,0.234318,0.161395,0.131245,0.113082,0.100900,0.092258,0.085848,0.080954,10.72185,9.48428,8.68118,8.01941,7.54022,7.30440,7.06433,6.91984,2.50636,1.54605,1.15573,0.91577,0.76742,0.67767,0.60900,0.56156,0.01271,0.01148,0.01027,0.00839,0.00708,0.00630,0.00576,0.00515,5.5672,5.9948,6.7089,7.0484,7.5544,7.9605,3.3561
31,20482,5122,0.955710,0.246775,0.163351,0.130180,0.111294,0.098383,0.089341,0.082851,0.077826,13.46882,11.73245,10.81937,10.15850,9.48570,8.98865,8.70698,8.46604,3.41750,1.94428,1.42432,1.13862,0.93542,0.80033,0.71909,0.65525,0.01328,0.01116,0.00974,0.00873,0.00746,0.00662,0.00596,0.00514,5.4535,5.8990,6.6155,7.0038,7.4729,7.9338,3.2914
32,20482,5122,0.958585,0.238196,0.162014,0.131113,0.112771,0.100376,0.091418,0.084619,0.079494,12.59480,12.00895,11.64973,10.12599,9.37429,8.85963,8.45761,8.27192,3.04857,1.98466,1.55981,1.15403,0.94645,0.81405,0.71815,0.65893,0.00935,0.00886,0.00816,0.00686,0.00655,0.00582,0.00517,0.00452,5.5199,5.9451,6.6642,7.0167,7.5159,7.9398,3.3353
33,20482,5122,0.958769,0.247878,0.160897,0.129821,0.110841,0.098256,0.089748,0.083576,0.078983,13.04379,11.61956,10.75584,10.03773,9.24127,8.72701,8.46661,8.17776,3.34288,1.90342,1.41312,1.12420,0.91119,0.78641,0.70923,0.64601,0.01229,0.01169,0.01076,0.00960,0.00859,0.00787,0.00693,0.00628,5.4842,5.9499,6.6610,7.0326,7.4904,7.9546,3.2157
34,20482,5122,0.965482,0.219246,0.159252,0.132057,0.115536,0.104329,0.095878,0.089377,0.084325,13.73228,12.33587,11.30872,10.58892,9.82373,9.40853,8.87511,8.64699,3.04601,1.98826,1.50550,1.23158,1.03221,0.90801,0.79569,0.73221,0.01119,0.01065,0.00978,0.00888,0.00787,0.00760,0.00662,0.00624,5.6821,6.1053,6.7945,7.1150,7.6514,7.9793,3.4373
35,20482,5122,0.963237,0.235097,0.159193,0.130376,0.113559,0.101662,0.092771,0.086170,0.081173,14.53128,12.97089,12.12278,11.23712,10.25368,9.25968,8.64850,8.29195,3.46940,2.08568,1.59488,1.28710,1.05019,0.86349,0.74710,0.67406,0.01089,0.01191,0.01199,0.01141,0.00981,0.00878,0.00742,0.00697,5.5798,5.9938,6.7171,7.0529,7.5774,7.9585,3.3069
36,20482,5122,0.970413,0.196191,0.151318,0.131955,0.118929,0.109499,0.102326,0.096924,0.092859,16.85657,14.34436,12.61134,11.27621,10.11841,9.62942,9.01725,8.65107,3.37720,2.20449,1.68409,1.35158,1.11095,0.98599,0.87540,0.80439,0.02189,0.02200,0.02107,0.02038,0.01927,0.01816,0.01711,0.01723,5.8333,6.3733,6.8854,7.3376,7.8387,7.9805,3.4594
37,20482,5122,0.971961,0.193032,0.151051,0.132681,0.119653,0.110231,0.102940,0.097369,0.093043,16.19738,14.40578,13.15059,12.15346,11.43506,10.47990,9.84362,9.31955,3.26710,2.21631,1.75738,1.45980,1.25951,1.07468,0.95240,0.85914,0.02904,0.03018,0.03066,0.02931,0.02809,0.02662,0.02508,0.02398,5.8598,6.3835,6.9138,7.3361,7.8370,7.9934,3.5460
38,20482,5122,0.965374,0.218224,0.160636,0.132850,0.116057,0.104525,0.095612,0.088720,0.083376,17.08401,14.10404,12.97648,11.71989,10.85835,10.04511,9.47342,8.84653,3.88528,2.29637,1.73723,1.36642,1.14381,0.96374,0.83914,0.73429,0.03641,0.03773,0.03740,0.03560,0.03406,0.03224,0.03076,0.02921,5.6944,6.0786,6.8244,7.0713,7.6240,7.9906,3.4500
39,10241,2561,0.968058,0.200359,0.155488,0.133911,0.118825,0.108247,0.100230,0.093848,0.089093,30.85354,27.96569,25.18340,22.39794,19.67758,17.57863,14.82500,13.39178,6.37749,4.44632,3.43599,2.69073,2.14999,1.77623,1.39908,1.19961,0.11563,0.11359,0.10783,0.10049,0.09151,0.08094,0.06803,0.05590,5.8092,6.2510,6.8859,7.2155,7.7650,7.9941,3.5083
```

<a id="raw_b04_dynk_layer_sens_csv"></a>

### `b04_dynk_layer_sens.csv`（11 行 · 965 B）

```csv
region,layer_k_spec,chunks,rc,wall_s,ppl,ppl_stderr,mean_kld,kld_stderr,same_top1_pct,avg_k
S0_L00_04,"4,8,8,8,8,8,8,8",20,0,113.27,7.615360,0.273929,0.043459,0.001997,91.431,7.494
S1_L05_09,"8,4,8,8,8,8,8,8",20,0,112.22,7.689440,0.278039,0.044410,0.001336,90.804,7.494
S2_L10_14,"8,8,4,8,8,8,8,8",20,0,112.67,7.710736,0.278216,0.050585,0.001654,89.529,7.494
S3_L15_19,"8,8,8,4,8,8,8,8",20,0,112.69,7.847861,0.284871,0.059283,0.001923,89.706,7.494
S4_L20_24,"8,8,8,8,4,8,8,8",20,0,112.67,7.925283,0.288824,0.069738,0.001899,87.765,7.494
S5_L25_29,"8,8,8,8,8,4,8,8",20,0,112.38,7.891753,0.288726,0.048261,0.001154,90.706,7.494
S6_L30_34,"8,8,8,8,8,8,4,8",20,0,112.76,7.951975,0.292424,0.050843,0.001912,91.314,7.494
S7_L35_39,"8,8,8,8,8,8,8,4",20,0,112.39,8.072124,0.290700,0.066738,0.002056,88.000,7.544
L00_only,L00_only=4,20,0,114.0,7.581405,0.272703,0.021651,0.000790,93.588,7.899
L39_only,L39_only=4,20,0,113.12,7.686452,0.275911,0.016728,0.000507,94.000,7.949
```

<a id="raw_b04_dynk_quality_ppl_csv"></a>

### `b04_dynk_quality_ppl.csv`（11 行 · 1,554 B）

```csv
arm,desc,chunks,rc,wall_s,maxrss_mib,ppl,ppl_stderr,mean_kld,kld_stderr,same_top1_pct,avg_k,hot_kept,cold_kept,cold_pruned,cold_prune_pct
Base_K8,Baseline Fixed K=8,40,0,255.04,22224.6,6.6396,0.16613,0.000000,0.000000,100.000,8.000,-,-,-,-
Static_K6,Fixed K=6 all 40 layers,40,0,210.34,22103.3,7.100922,0.180987,0.088887,0.001850,87.529,6.000,0,0,0,0.00
Static_K4,Fixed K=4 all 40 layers,40,0,203.72,22103.4,8.675757,0.229749,0.338787,0.005527,76.294,4.000,0,0,0,0.00
Dir1_LayerK,"Layer sensitivity K=4,4,5,7,8,5,7,8",40,0,209.78,22103.4,7.072418,0.180258,0.114799,0.002617,86.314,5.975,0,0,0,0.00
Dir2_TopP,"Router Top-P tau=0.790 K in [4,8]",40,0,210.43,22103.4,7.145615,0.182602,0.095419,0.002140,87.569,5.982,0,0,0,0.00
Dir2_Elbow,"Harvard Elbow-Based K in [4,8]",40,0,204.49,22103.4,8.344390,0.220030,0.302965,0.005212,77.088,4.244,0,0,0,0.00
Dir4_Cache6G,Cache-aware 6G shadow S3-FIFO cold tau=0.750 Kmin=4,40,0,213.74,22103.1,6.968389,0.177368,0.060751,0.001373,89.902,6.891,3547762,2027512,897038,30.67
Dir4_Cache4G,Cache-aware 4G shadow S3-FIFO cold tau=0.750 Kmin=4,40,0,211.44,22103.1,7.080725,0.180287,0.087129,0.001787,87.765,6.215,1584091,3444292,1443929,29.54
Combo_124_6G,"1+2+4 Layer[3,3,4,5,6,4,5,6..7,7,8,8,8,8,8,8] + cold tau=0.750 + 6G S3-FIFO",40,0,213.78,22103.4,6.943943,0.176360,0.060444,0.001305,89.922,6.772,3415456,2063044,788992,27.66
Combo_124_4G,"1+2+4 Layer[3,3,4,5,6,4,5,6..7,7,8,8,8,8,8,8] + cold tau=0.750 + 4G S3-FIFO",40,0,211.26,22103.3,7.070496,0.180272,0.084485,0.001764,87.696,6.198,1530768,3483814,1252910,26.45
```

<a id="raw_b04_dynk_gsm8k_humaneval_csv"></a>

### `b04_dynk_gsm8k_humaneval.csv`（6 行 · 397 B）

```csv
arm,gsm8k_correct,gsm8k_total,gsm8k_pct,gsm8k_tps,he_passed,he_total,he_pct,he_tps,avg_k,cold_prune_pct
Base_K8_ref,44,50,88.00,16.32,36,40,90.00,16.90,8.000,0.00
Static_K6,39,50,78.00,13.36,35,40,87.50,12.26,6.000,0.00
Dir1_LayerK,43,50,86.00,14.22,35,40,87.50,15.76,5.960,0.00
Dir2_TopP,40,50,80.00,14.93,35,40,87.50,14.91,6.093,0.00
Combo_124_6G,43,50,86.00,13.83,35,40,87.50,14.44,7.504,37.97
```

<a id="raw_b04_dynk_speed_csv"></a>

### `b04_dynk_speed.csv`（21 行 · 3,048 B）

```csv
run_id,arm,isa,ram_gb,threads,hot_mib,prompt_tag,n_pred,rc,wall_s,prompt_tps,gen_tps,maxrss_mib,majflt,hits_pct,cold_gib,io_eff_mibs,raw_io_ms,io_wait_ms,hidden_pct,promo_ms,pref_ready,avg_k,hot_kept,cold_kept,cold_pruned,cold_prune_pct
DK_6G_avx2_Base_K8,Base_K8,avx2,6,4,4150,std,128,0,46.43,7.5,9.0,6071.4,7768,91.42,2.743,159,4011.1,3275.1,18.3,0.0,2816,8.000,-,-,-,-
DK_6G_avx2_Static_K6,Static_K6,avx2,6,4,4150,std,128,0,41.43,10.4,10.4,6061.1,7598,92.05,1.915,186,2405.2,1846.5,23.2,0.0,1913,6.000,0,0,0,0.00
DK_6G_avx2_Dir1_LayerK,Dir1_LayerK,avx2,6,4,4150,std,128,0,41.43,10.0,10.4,6069.9,7507,93.19,1.607,157,2179.5,1733.0,20.5,0.0,1809,5.986,0,0,0,0.00
DK_6G_avx2_Dir2_TopP,Dir2_TopP,avx2,6,4,4150,std,128,0,41.02,10.8,10.4,6058.2,7517,92.59,1.770,183,2261.9,1844.9,18.4,0.0,1893,5.974,0,0,0,0.00
DK_6G_avx2_Dir2_Elbow,Dir2_Elbow,avx2,6,4,4150,std,128,0,38.62,15.2,11.0,6045.3,7560,91.72,1.403,217,1653.7,1344.7,18.7,0.0,1495,4.245,0,0,0,0.00
DK_6G_avx2_Dir4_Cache,Dir4_Cache,avx2,6,4,4150,std,128,0,40.63,11.9,10.3,6053.1,7552,94.52,1.674,190,2064.7,1602.5,22.4,0.0,1650,7.479,48695,4772,3725,43.84
DK_6G_avx2_Combo_124,Combo_124,avx2,6,4,4150,std,128,0,41.03,11.4,10.1,6052.4,7531,94.35,1.664,184,2077.6,1640.4,21.0,0.0,1757,7.300,47297,4889,3206,39.60
DK_4G_avx2_Base_K8,Base_K8,avx2,4,4,1850,std,128,0,57.23,3.9,4.4,3811.8,7541,78.21,7.065,117,19001.4,17757.1,6.5,0.0,6652,8.000,-,-,-,-
DK_4G_avx2_Static_K6,Static_K6,avx2,4,4,1850,std,128,0,44.23,5.3,6.5,3793.0,7485,80.49,4.763,137,10058.6,9015.1,10.4,0.0,4378,6.000,0,0,0,0.00
DK_4G_avx2_Dir2_TopP,Dir2_TopP,avx2,4,4,1850,std,128,0,43.43,5.3,6.7,3792.5,7497,81.11,4.592,139,8841.2,7844.2,11.3,0.0,4404,5.974,0,0,0,0.00
DK_4G_avx2_Dir4_Cache,Dir4_Cache,avx2,4,4,1850,std,128,0,41.83,5.7,7.1,3783.8,7557,85.47,4.232,143,7708.0,6602.3,14.3,0.0,4019,6.963,38575,11200,7417,39.84
DK_4G_avx2_Combo_124,Combo_124,avx2,4,4,1850,std,128,0,42.23,5.6,7.0,3789.2,7576,84.62,4.398,142,8360.4,7435.3,11.1,0.0,4141,6.856,37456,11561,6375,35.54
DK_6G_4dom_Base_K8,Base_K8,avx2,6,4,4150,4dom,256,0,61.64,11.3,9.5,6147.9,7790,93.31,4.161,168,4720.9,3760.3,20.3,0.0,4617,8.000,-,-,-,-
DK_6G_4dom_Static_K6,Static_K6,avx2,6,4,4150,4dom,256,0,56.23,14.9,10.5,6128.8,7723,93.67,2.959,176,2921.6,2270.8,22.3,0.0,3218,6.000,0,0,0,0.00
DK_6G_4dom_Dir2_TopP,Dir2_TopP,avx2,6,4,4150,4dom,256,0,56.43,14.9,10.4,6130.5,7698,93.39,3.133,181,3097.1,2440.8,21.2,3.8,3416,6.055,0,0,0,0.00
DK_6G_4dom_Combo_124,Combo_124,avx2,6,4,4150,4dom,256,0,56.23,15.8,10.3,6124.1,7725,95.25,2.764,185,2694.0,2040.3,24.3,0.0,3011,7.334,97967,11460,6181,35.04
DK_28G_nat_Base_K8,Base_K8,native,28,8,0,std,128,0,50.98,71.3,15.9,19081.8,40134,-,-,-,-,-,-,-,-,8.000,-,-,-,-
DK_28G_nat_Static_K6,Static_K6,native,28,8,0,std,128,0,50.43,68.1,16.8,19083.1,39873,-,-,-,-,-,-,-,-,6.000,0,0,0,0.00
DK_28G_nat_Dir2_TopP,Dir2_TopP,native,28,8,0,std,128,0,50.62,71.5,16.7,19083.5,39899,-,-,-,-,-,-,-,-,5.975,0,0,0,0.00
DK_28G_nat_Dir2_Elbow,Dir2_Elbow,native,28,8,0,std,128,0,50.77,75.8,16.8,19083.5,39921,-,-,-,-,-,-,-,-,4.241,0,0,0,0.00
```

<a id="raw_b04_dynk_finale_ppl_csv"></a>

### `b04_dynk_finale_ppl.csv`（16 行 · 1,293 B）

```csv
arm,ppl,ppl_err,mean_kld,kld_err,same_top1_pct,avg_k,cold_prune_pct,cold_subbed,elapsed_s
Dir1_40L,7.691766,0.200144,0.155794,0.002824,83.980,6.013,0.00,0,124.06
Combo_124_40L_6G,6.884735,0.174424,0.043391,0.000971,91.480,7.118,19.91,0,121.66
Combo_124_40L_4G,6.948173,0.176160,0.057818,0.001284,90.402,6.740,19.20,0,120.86
Static_K4_k2_0,8.675757,0.229749,0.338787,0.005527,76.294,4.000,0.00,0,117.45
Static_K4_k2_8,7.178733,0.182435,0.150407,0.002873,84.373,4.000,0.00,0,117.06
Static_K4_k2_12,7.132649,0.179698,0.189516,0.003503,82.353,4.000,0.00,0,116.25
Static_K4_k2_16,7.463380,0.189327,0.262163,0.004370,79.020,4.000,0.00,0,116.66
Combo_124_40L_4G_k2_12,6.599550,0.163579,0.080395,0.001762,88.020,6.731,19.48,0,120.66
Combo_124_40L_6G_k2_12,6.584805,0.163291,0.073713,0.001535,88.343,7.114,20.19,0,121.26
HotSub_4G_w24,6.745906,0.169939,0.050632,0.001160,91.098,8.000,0.00,994403,121.86
HotSub_Drop_4G_w24,6.769757,0.170502,0.055538,0.001235,90.333,7.892,2.58,993298,121.66
REAP_25pct,6.626244,0.165604,0.014970,0.000584,95.049,8.000,0.00,0,121.86
REAP_50pct,6.729478,0.169187,0.060534,0.002361,90.931,8.000,0.00,0,121.26
HOPE_approx_25pct,6.631522,0.165866,0.015661,0.000761,94.961,8.000,0.00,0,122.86
REAP25_Combo40L_4G,6.920720,0.175326,0.056033,0.001284,90.412,6.815,19.26,0,121.66
```

<a id="raw_b04_dynk_finale_speed_clean_csv"></a>

### `b04_dynk_finale_speed_clean.csv`（18 行 · 1,509 B）

```csv
arm,budget,workload,tps,prompt_tps,rss_mib,hits_pct,cold_gib,io_eff_mibs,raw_io_ms,io_wait_ms,hidden_pct,avg_k,cold_prune_pct,cold_subbed
Base_K8,4G,std,4.3,3.9,3809.1,78.21,7.065,110,21108.9,19899.4,5.7,8.000,0.00,0
Combo_124_40L,4G,std,5.9,5.0,3804.6,82.40,5.208,128,13333.1,12350.2,7.4,-,-,0
Combo_124_40L_k2_8,4G,std,5.9,5.0,3803.7,82.55,5.182,129,12587.4,11651.0,7.4,-,-,0
Static_K4_k2_8,4G,std,8.7,8.0,3765.2,80.87,3.101,157,6177.5,5550.2,10.2,-,-,0
HotSub_4G_w24,4G,std,6.3,5.1,3794.7,84.70,4.958,130,11729.0,10767.8,8.2,-,-,0
HotSub_Drop_4G_w24,4G,std,6.5,5.3,3792.0,85.55,4.655,127,11102.4,10095.2,9.1,-,-,0
REAP_25pct,4G,std,4.4,4.3,3797.7,78.18,6.967,115,20625.0,19326.9,6.3,8.000,0.00,0
REAP_50pct,4G,std,5.2,5.5,3780.3,81.79,5.800,132,15277.7,14102.0,7.7,8.000,0.00,0
Base_K8,6G,std,9.2,7.5,6071.5,91.42,2.743,151,5063.2,4377.0,13.6,8.000,0.00,0
Combo_124_40L,6G,std,10.5,10.1,6060.5,93.45,1.978,176,3074.1,2581.1,16.0,-,-,0
Static_K4_k2_8,6G,std,12.1,17.4,6040.8,92.12,1.249,210,1972.3,1661.1,15.8,-,-,0
HotSub_4G_w24,6G,std,10.5,10.6,6058.5,94.09,1.898,173,3242.1,2716.5,16.2,-,-,0
REAP_25pct,6G,std,10.1,9.5,6062.5,93.62,1.995,159,3546.9,3036.6,14.4,8.000,0.00,0
REAP_50pct,6G,std,12.2,22.3,6039.5,97.68,0.721,231,1085.5,926.1,14.7,8.000,0.00,0
Combo_124_40L,6G,4dom,10.4,14.4,6124.6,93.82,3.669,177,4941.8,4200.4,15.0,-,-,0
HotSub_4G_w24,6G,4dom,10.9,14.9,6125.3,95.34,2.907,166,3952.6,3352.0,15.2,-,-,0
REAP_25pct_mix,6G,4dom,10.5,15.9,6122.4,94.35,3.522,186,4842.2,4141.7,14.5,8.000,0.00,0
```

<a id="raw_b04_dynk_finale_speed_csv"></a>

### `b04_dynk_finale_speed.csv`（17 行 · 1,217 B）

```csv
arm,budget,workload,tps,rss_mib,hits_pct,cold_gib,avg_k,cold_prune_pct,cold_subbed,io_wait_ms,hidden_pct
Combo_124_40L,4G,std,2.7,3810.7,82.40,5.208,7.140,24.54,0,5277.8,0.0
Combo_124_40L_k2best,4G,std,2.6,3804.8,82.55,5.182,7.149,24.29,0,5368.7,0.0
Static_K4_k2best,4G,std,4.3,3765.7,80.87,3.101,4.000,0.00,0,3352.4,0.0
HotSub_4G_w24,4G,std,2.7,3796.7,84.70,4.958,8.000,0.00,5656,5309.0,0.0
HotSub_Drop_4G_w24,4G,std,2.9,3792.2,85.55,4.655,7.949,2.85,5468,4941.9,0.0
REAP_25pct,4G,std,1.9,3798.4,78.18,6.967,8.000,0.00,0,7276.0,0.0
REAP_50pct,4G,std,2.4,3781.1,81.79,5.800,8.000,0.00,0,5999.4,0.0
REAP25_Combo40L,4G,std,2.6,3784.3,81.36,5.445,7.176,23.39,0,5692.5,0.0
Combo_124_40L,6G,std,5.2,6060.1,93.45,1.978,7.446,27.51,0,2170.7,0.0
Static_K4_k2best,6G,std,6.7,6041.5,92.12,1.249,4.000,0.00,0,1431.2,0.0
HotSub_4G_w24,6G,std,5.2,6058.6,94.09,1.898,8.000,0.00,2936,2050.9,0.8
REAP_25pct,6G,std,5.1,6064.2,93.62,1.995,8.000,0.00,0,2403.2,0.0
REAP_50pct,6G,std,7.1,6040.2,97.68,0.721,8.000,0.00,0,862.4,0.1
Combo_124_40L,6G,4dom,4.9,6126.0,93.82,3.669,7.437,25.37,0,4415.8,0.0
HotSub_4G_w24,6G,4dom,5.5,6127.3,95.34,2.907,8.000,0.00,5762,3754.0,0.0
REAP_25pct,6G,4dom,5.6,6122.6,95.07,3.052,8.000,0.00,0,3676.2,0.0
```

<a id="raw_b04_dynk_finale_tasks_csv"></a>

### `b04_dynk_finale_tasks.csv`（9 行 · 528 B）

```csv
arm,gsm8k_correct,gsm8k_total,gsm8k_pct,he_pass,he_total,he_pct,he_syntax_err,avg_k,elapsed_s
Combo_124_40L_6G,45,50,90.00,36,40,90.00,0,7.642,450.6
Combo_124_40L_4G_k2best,42,50,84.00,37,40,92.50,0,7.322,426.2
Static_K4_k2best,38,50,76.00,34,40,85.00,0,4.000,479.5
HotSub_4G_w24,44,50,88.00,36,40,90.00,0,8.000,450.9
REAP_25pct,34,50,68.00,0,40,0.00,23,8.000,1050.3
REAP_50pct,22,50,44.00,0,40,0.00,29,8.000,1047.2
HOPE_approx_25pct,32,50,64.00,0,40,0.00,21,8.000,949.0
REAP25_Combo40L_4G,32,50,64.00,0,40,0.00,23,7.478,1078.6
```

<a id="raw_b04_dynk_reap_mix_closure_csv"></a>

### `b04_dynk_reap_mix_closure.csv`（2 行 · 320 B）

```csv
arm,ppl,ppl_err,mean_kld,kld_err,same_top1_pct,gsm8k_correct,gsm8k_total,gsm8k_pct,he_pass,he_total,he_pct,he_syntax_err,ppl_wall_s,task_wall_s,overlap_pct,wt2_mass_rm_pct,4dom_mass_rm_pct,heavy_4dom_pruned
REAP_25pct_mix,6.660729,0.167025,0.029330,0.001190,93.402,43,50,86.00,3,40,7.50,16,205.8,2179.1,56.29,2.4,1.85,0
```

<a id="raw_b04_reap_he_samples_txt"></a>

### `b04_reap_he_samples.txt`（118 行 · 7,387 B）

```text
=== B04 REAP HumanEval #0 & #1 Raw Completions ===
MASK_STATS: {"overlap_cnt": 1441, "overlap_pct": 56.29, "wt2_mass_rm_wt2mask_pct": 0.51, "wt2_mass_rm_mixmask_pct": 2.4, "4dom_mass_rm_wt2mask_pct": 22.66, "4dom_mass_rm_mixmask_pct": 1.85, "heavy_4dom_ge50_wt2mask": 103, "heavy_4dom_ge50_mixmask": 0}

================ REAP_25pct (WT2-calibrated) ================
--- [REAP_25pct (WT2-calibrated)] HE #0 (HumanEval/0) status=FAIL: AssertionError len=545 ---
    # 1.0, 2.0, 3.0
    # 1.0, 2.8, 3.0, 4.0, 5.0, 2.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 3.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 3.0, 4.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 3.0, 4.0, 5.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 3.0, 4.0, 5.0, 6.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
    # 1.0, 2.0, 3.0, 4.0, 5.0, 2.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0
    # 1.0, 2.0, 3.0, 4.0, 5.0,

--- [REAP_25pct (WT2-calibrated)] HE #1 (HumanEval/1) status=FAIL: AssertionError len=2789 ---
    # Write a function to separate groups of nested parentheses from a string.
    # The function should return a list of the separated groups.
    # The function should ignore any spaces in the input string.
    # The function should only consider balanced groups (each open brace is properly closed).
    # The function should not consider nested groups within each other.
    # The function should return the list of separated groups.
    # The function should be able to handle multiple groups of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested parentheses.
    # The function should be able to handle groups of parentheses with different numbers of parentheses.
    # The function should be able to handle groups of parentheses with different numbers of nested

================ REAP_25pct_mix (0.5*WT2 + 0.5*4dom) ================
--- [REAP_25pct_mix (0.5*WT2 + 0.5*4dom)] HE #0 (HumanEval/0) status=FAIL: AssertionError len=1802 ---
    # Solution by @jsgallagher
    # https://humanwritten.com/problems/has-close-elements
    # https://github.com/humanwritten.com/humanwritten-solutions
    # https://github.com/humanwritten.com/humanwritten-problems
    # https://github.com/humanwritten.com/humanwritten-tests
    # https://github.com/humanwritten.com/humanwritten-website
    # https://github.com/humanwritten.com/humanwritten-ai
    # https://github.com/humanwritten.com/humanwritten-ai-website
    # https://github.com/humanwritten.com/humanwritten-ai-problems
    # https://github.com/humanwritten.com/humanwritten-ai-tests
    # https://github.com/humanwritten.com/humanwritten-ai-solutions
    # https://github.com/humanwritten.com/humanwritten-ai-website
    # https://github.com/humanwritten.com/humanwritten-ai-ai
    # https://github.com/humanwritten.com/humanwritten-ai-ai-website
    # https://github.com/humanwritten.com/humanwritten-ai-ai-problems
    # https://github.com/humanwritten.com/humanwritten-ai-ai-tests
    # https://github.com/humanwritten.com/humanwritten-ai-ai-solutions
    # https://github.com/humanwritten.com/humanwritten-ai-ai-website
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-website
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-problems
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-tests
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-solutions
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-website
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-ai
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-ai-website
    # https://github.com/humanwritten.com/humanwritten-ai-ai-ai-ai-problems
    # https://github

--- [REAP_25pct_mix (0.5*WT2 + 0.5*4dom)] HE #1 (HumanEval/1) status=FAIL: AssertionError len=1413 ---
    # Solution
    # 1. Iterate through the string and keep track of the number of open and close parentheses.
    # 2. When the number of open and close parentheses are equal, add the string to the list of separate groups.
    # 3. Return the list of separate groups.
    # 4. Time complexity: O(n)
    # 5. Space complexity: O(n)
    # 6. Space complexity: O(n)
    # 7. Space complexity: O(n)
    # 8. Space complexity: O(n)
    # 9. Space complexity: O(n)
    # 10. Space complexity: O(n)
    # 11. Space complexity: O(n)
    # 12. Space complexity: O(n)
    # 13. Space complexity: O(n)
    # 14. Space complexity: O(n)
    # 15. Space complexity: O(n)
    # 16. Space complexity: O(n)
    # 17. Space complexity: O(n)
    # 18. Space complexity: O(n)
    # 19. Space complexity: O(n)
    # 20. Space complexity: O(n)
    # 21. Space complexity: O(n)
    # 22. Space complexity: O(n)
    # 23. Space complexity: O(n)
    # 24. Space complexity: O(n)
    # 25. Space complexity: O(n)
    # 26. Space complexity: O(n)
    # 27. Space complexity: O(n)
    # 28. Space complexity: O(n)
    # 29. Space complexity: O(n)
    # 30. Space complexity: O(n)
    # 31. Space complexity: O(n)
    # 32. Space complexity: O(n)
    # 33. Space complexity: O(n)
    # 34. Space complexity: O(n)
    # 35. Space complexity: O(n)
    # 36. Space complexity: O(n)
    # 37. Space complexity: O(n)
    # 38. Space complexity: O
```
