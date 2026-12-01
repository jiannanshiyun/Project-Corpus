# Corpus-01 实验数据档案：CPU vs 传统 GPU 按层卸载

## 1. 硬件与软件环境
- **CPU**：`Intel(R) Core(TM) i5-10210U CPU @ 1.60GHz`（4 核 8 线程，支持 AVX2 / FMA）
- **内存**：`7.76 GiB`（`2 × 4 GiB LPDDR3-2133`）；STREAM Copy `17.20 GB/s`，Triad `18.19 GB/s`
- **核显**：`Intel(R) UHD Graphics`（UMA 共享内存）；Vulkan 识别 `3971 MiB` 总量 / `3574 MiB` 空闲，`fp16=1`，`int_dot=0`，`matrix_cores=none`
- **存储**：NVMe SSD；无缓冲顺序读 `2198.21 MB/s`，随机 4K 读 `59.49 MB/s`（`p50 = 65.4 μs`，`14,524 IOPS`）
- **操作系统**：Windows 10 Home
- **推理引擎**：`llama.cpp b12842`（commit `a43d06ef9`），Windows x64 CPU 版 / Windows x64 Vulkan 版
- **模型**：`inclusionAI/Ring-mini-2.0` `Q4_K_M` GGUF（`9,905,077,248` 字节 / `9.23 GiB`，`16.26B` 总参数 / `1.4B` 激活，`bailingmoe2` 架构：共 20 层 = 1 层 Dense `25.8 MiB` + 19 层 MoE 每层 `442.1–508.3 MiB`，256 选 8 专家 + 1 共享专家，`token_embd 172.7 MiB` + `output 251.8 MiB`）

## 2. 统一测试口径（原生 `llama.cpp b12842`）
- **基线与对照配置**：
  - 纯 CPU（`-ngl 0`）：全部层权重以 `mmap` 驻留主机内存/虚拟内存并在 CPU 执行；
  - 传统 GPU 按层卸载（Vulkan `-ngl 6`）：前 6 层卸载至核显（`2368.7 MiB`），其余层及词表保留 CPU + `mmap`（`7077.5 MiB`）。
- **`llama-bench` 吞吐基准口径**：`pp = 512`、`tg = 128`、重复 `3` 轮、`4` 线程、KV Cache `Q8_0`、`mmap` 加载。
- **`llama-server` 真实长思考对话口径**：`ctx = 4096`、单并发（`np = 1`）、`4` 线程、KV Cache `Q8_0`、开启 Flash Attention、`deepseek` 思考格式（不限制思考预算）；`/v1/chat/completions` 请求设置 `temperature = 0.0`、`max_tokens = 1536`。
- **测试题目（依次输入）**：`HumanEval/132`（`is_nested`）、`HumanEval/145`（`order_by_points`）、`HumanEval/129`（`minPath`）、`MATH-500 intermediate_algebra/1247`，以及第 5 题 `MATH-500 precalculus/1146`（生成至 `249` token 中断）。

## 3. 实测数据对比

### 3.1 `llama-bench`（`-p 512 -n 128 -r 3`）
| 指标 | 纯 CPU (`-ngl 0`) | 传统 GPU 按层卸载 (`Vulkan -ngl 6`) |
| :--- |      :---         |             :---                   |
| 设备权重切分 | CPU+mmap `9446.2 MiB` | GPU `2368.7 MiB` (`blk.0–5`) / CPU+mmap `7077.5 MiB` (`blk.6–19` + 词表) |
| 总耗时（加载 + 基准） | `84.49 s` | `223.49 s` |
| Prefill (`pp=512`, 3次) | — *(stdout 未单独落盘)* | `13.58 ± 0.20 tok/s`（`13.34 / 13.73 / 13.65`） |
| Decode (`tg=128`, 3次) | — *(stdout 未单独落盘)* | `6.36 ± 0.20 tok/s`（`6.31 / 6.19 / 6.58`） |
| 进程工作集 RSS 均值 / 峰值 | `5049.8 MB` / `6406.3 MB` | `2665.6 MB` / `5130.6 MB` |
| 进程提交 Private 峰值 | `7495.9 MB` | `3480.4 MB` |
| 进程累计缺页（软+硬） | `6,987,703` | `8,378,825` |
| 系统物理盘读取均值 / 峰值 | `231.43 MB/s` / `1022.63 MB/s` | `138.95 MB/s` / `1192.97 MB/s` |
| 系统 Page Reads/s 均值 / 峰值 | `4049.7 /s` / `25293.4 /s` | `3568.3 /s` / `21006.6 /s` |
| 进程 CPU 占用均值 / 峰值（800% 满载口径） | `245.7%` / `448.5%` | `153.4%` / `380.8%` |

### 3.2 `llama-server`（`-c 4096 -fa on`）与任务管理器观测
- **纯 CPU（`-ngl 0`）**：模型加载后连续完成前 4 题（第 5 题生成至 `249` token 手动中断）；任务管理器观测 CPU `~70%`，RAM `95%`（约 `4.5G`），磁盘第 1 题约 `10%`、后续约 `20%`：
  - 第 1 题（`HumanEval/132`，`prompt=137, gen=1536`）：`pp 11.70 tok/s` / `tg 16.43 tok/s`（`tg_3s 11.94–20.50`），用时 `105.14 s`
  - 第 2 题（`HumanEval/145`，`prompt=129, gen=1536`）：`pp 17.65 tok/s` / `tg 12.85 tok/s`（`tg_3s 7.56–15.91`），用时 `126.79 s`
  - 第 3 题（`HumanEval/129`，`prompt=130, gen=1536`）：`pp 17.10 tok/s` / `tg 12.95 tok/s`（`tg_3s 7.98–19.38`），用时 `126.14 s`
  - 第 4 题（`MATH-500/1247`，`prompt=87, gen=1536`）：`pp 11.41 tok/s` / `tg 13.34 tok/s`（`tg_3s 6.95–17.27`），用时 `122.67 s`
  - 第 5 题（`MATH-500/1146` 截断前 `249` token）：`tg 15.06 tok/s`（`tg_3s 11.25–19.27`）
- **传统 GPU（`Vulkan -ngl 6`）**：
  - `llama-bench` 阶段任务管理器观测：CPU `~30%`（剧烈波动），RAM `99%`，磁盘 `20%`，GPU 占用剧烈波动无法稳定读数；
  - `llama-server` 阶段启动 `1.88 s` 于加载阶段报错退出：`vk::Device::allocateMemory: ErrorOutOfDeviceMemory`（连续 `Failed to allocate pinned memory` 后，申请 `1048576` 字节失败）。
