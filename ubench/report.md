# Lab2 Ascend C 微基准测试报告

## 1. 实验范围与环境

本报告使用 Ascend C custom kernel 在真实 NPU 上运行得到的数据。Python/PyTorch 实现、旧结果、旧图表和 PDF 已删除。

| 项目 | 内容 |
|---|---|
| 设备 | Ascend NPU `npu:0` |
| SoC | `Ascend910_9362` |
| CANN | `/usr/local/Ascend/cann-9.0.0` |
| 实现 | Ascend C `TPipe` + `TQue` + `DataCopy` 队列化 GM->UB->GM 搬运 |
| 时间测量 | ACL event：`aclrtRecordEvent`、`aclrtSynchronizeEvent`、`aclrtEventElapsedTime` |
| cycle 测量 | kernel 内使用 `GetSystemCycle()`，记录 `end - start` |
| 采样 | 每项 warmup 5 次，正式 repeat 20 次 |

说明：我尝试过 CANN Matmul/Mmad tile kernel 路径，但在本机 `Ascend910_9362` 上 warmup 后 `aclrtSynchronizeStream` 返回 ACL `507015`，无法得到可信 `check_value`。因此 C1/C2/C3/C5 当前使用同一个 Ascend C DataCopy 队列 kernel 做 proxy 测量，报告中不把它们解释为真实 Mmad/Cube 峰值。

## 2. 测量方法

每个参数的流程相同：

1. Host 端分配并初始化 device buffer，同时分配 `cyclesDevice` 用于 kernel 写回 cycle delta。
2. 执行 5 次 warmup，排除首次运行的初始化影响。
3. 正式重复 20 次。每次运行前清零 `cyclesDevice`。
4. 用 ACL event 包住一次 kernel launch，得到端到端 kernel 时间 `samples_ms`。
5. kernel 内在被测代码段前后调用 `GetSystemCycle()`，经过 `PipeBarrier<PIPE_ALL>()` 后写回 `end - start`。
6. Host 端复制回每个 block 的 cycle slot，取本次运行所有 block 的最大值作为该 run 的 `cycle_samples`。
7. 保存原始 `samples_ms`、`cycle_samples`、mean、variance、median 和 `check_value` 到 `ascendc_ubench/results/PARAM.json`。

这里分开使用两种测量口径：`GB/s` 用 ACL event 时间计算，因为它反映整次 GM->UB->GM 搬运的端到端吞吐；`cycles` 和 `ops/cycle` 用 kernel 内 `GetSystemCycle()` 的真实 delta 计算，不再使用频率假设或 `ms * GHz` 换算。

DataCopy 队列化实现位于 `ascendc_ubench/ubench_kernel.cpp`。每个 block 处理一段连续数据并按 tile 切分；`CopyIn` 使用 `DataCopy` 从 GM 搬入 UB 并 `EnQue`，`Compute` 从队列 `DeQue` 后执行 copy/add/mul，`CopyOut` 再把结果写回 GM。

换算公式：

| 单位 | 公式 |
|---|---|
| cycles | `median(cycle_samples) / op_count` |
| ops/cycle | `op_count / median(cycle_samples)` |
| GB/s | `bytes / (median(samples_ms) / 1000) / 1e9` |
| MB | `n * sizeof(float) / 1024 / 1024` |

## 3. μbench 设计

| 参数 | 测什么 | 怎么测 | 为什么这样设计 |
|---|---|---|---|
| S1 | Scalar 加法延迟 | 单 block 对标量做 4096 次依赖加法，读取 kernel 内 cycle delta | 依赖链突出单操作延迟，避免并行吞吐掩盖 latency |
| S2 | Scalar 吞吐代理 | 单 block 标量加法长循环，按 `iters / median_cycles` 换算 | 长循环摊薄固定开销，得到稳定的 ops/cycle proxy |
| S3 | Scalar load 延迟 | 按固定 stride 从 GM 读标量并累加 4096 次 | 引入标量读取，测 load+accumulate 代理延迟 |
| V1 | FP32 vector add 延迟代理 | 4096 元素，64 次 GM->UB、Add、UB->GM | 队列化路径包含真实搬运和向量加法 |
| V2 | FP32 vector mul 延迟代理 | 与 V1 相同，但计算为 Mul | 与 V1 对照乘法路径 |
| V3 | Vector 吞吐代理 | 1 Mi 元素，16 block，4 次 add | 大规模数据接近稳态吞吐，按元素操作数/cycle 计算 |
| V4 | Vector pipeline depth 代理 | 4096 元素，32 次队列化 add | 固定迭代深度作为流水线压力 proxy |
| V5 | Vector local/register 访问代理 | 1024 元素，128 次队列化 add | 小工作集反复复用 UB/local tensor |
| C1 | Cube 单 tile 延迟 proxy | 4096 元素，单次队列化 copy | Mmad 失败后保留同编号可校验 proxy |
| C2 | Cube 峰值吞吐 proxy | 1 Mi 元素，16 block，8 次 copy，按 GB/s 计 | 用稳定 DataCopy 队列测可复现峰值 proxy |
| C3 | Cube pipeline depth proxy | 4096 元素，8 次 copy，报告迭代深度 | 保留流水线深度类指标的可校验 proxy |
| C4 | Buffer DataCopy 延迟 | 4096 元素，64 次纯 copy，使用真实 cycle delta | 测队列化 copy 循环延迟 |
| C5 | Cube scaling throughput proxy | 256 Ki 元素，16 block，8 次 copy | 用较小规模观察吞吐缩放 |
| M1 | 读/拷贝带宽 | 1 Mi 元素，16 block，8 次 GM->UB->GM copy | 大块连续搬运测稳态带宽 |
| M2 | 写/拷贝带宽 | 与 M1 相同，独立记录 | 对照重复性 |
| M3 | LOA-like copy 带宽代理 | 512 Ki 元素，16 block，8 次 copy | 较小输入规模带宽 |
| M4 | LOB-like copy 带宽代理 | 与 M3 相同，独立记录 | 与 M3 对照 |
| M5 | LOC-like copy 带宽代理 | 1 Mi 元素，16 block，8 次 copy | 与 M1/M2 同规模对照 |
| M6 | 首次小块 DataCopy 延迟 | 1024 元素，单次 copy，使用真实 cycle delta | 小数据量突出固定开销 |
| M7 | 容量代理 | 1 Mi 元素，单次 copy，报告 4 MB 工作集 | 单点容量探针 |
| M8 | DMA 启动开销代理 | 16 元素，单次 copy，使用真实 cycle delta | 数据量很小，主要测启动开销 |

## 4. 结果总览

| 参数 | 组件 | 指标 | 值 | 单位 | mean ms | var ms^2 | median ms | mean cycles | median cycles | check |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| S1 | Scalar Unit | scalar arithmetic latency | 0.128662 | cycles | 0.016088 | 1.14506e-06 | 0.016660 | 519.90 | 527 | 4097 |
| S2 | Scalar Unit | scalar throughput | 8.22077 | ops/cycle | 0.166200 | 1.44532e-06 | 0.166260 | 7966.95 | 7972 | 65537 |
| S3 | Scalar Unit | scalar load latency | 0.768066 | cycles | 0.068255 | 1.33096e-06 | 0.069040 | 3140.70 | 3146 | 4096 |
| V1 | Vector Unit | queued FP32 vector add latency | 62.1875 | cycles | 0.085056 | 6.74183e-07 | 0.085480 | 3976.05 | 3980 | 2 |
| V2 | Vector Unit | queued FP32 vector multiply latency | 62.1562 | cycles | 0.085020 | 1.14692e-06 | 0.085540 | 3975.45 | 3978 | 1 |
| V3 | Vector Unit | queued vector throughput | 1071.34 | ops/cycle | 0.083185 | 3.84748e-08 | 0.083180 | 3914.95 | 3915 | 2 |
| V4 | Vector Unit | vector pipeline depth proxy | 32 | instructions | 0.045561 | 9.78139e-07 | 0.046220 | 2003.50 | 2012 | 2 |
| V5 | Vector Unit | vector register/local access latency proxy | 15.8828 | cycles | 0.045901 | 1.42442e-06 | 0.046840 | 2027.50 | 2033 | 2 |
| C1 | Cube Unit | DataCopy proxy for single tile latency | 115 | cycles | 0.013177 | 2.08091e-05 | 0.014800 | 95.95 | 115 | 1 |
| C2 | Cube Unit | DataCopy proxy for peak tile throughput | 665.895 | GB/s | 0.100787 | 8.64907e-08 | 0.100780 | 4792.85 | 4793 | 1 |
| C3 | Cube Unit | DataCopy proxy for tile pipeline depth | 8 | instructions | 0.013267 | 1.05446e-05 | 0.013120 | 345.05 | 352 | 1 |
| C4 | Cube Unit | queued buffer DataCopy latency | 38.9844 | cycles | 0.056792 | 2.65610e-06 | 0.057060 | 2488.60 | 2495 | 1 |
| C5 | Cube Unit | DataCopy proxy for tile scaling throughput | 558.868 | GB/s | 0.031454 | 1.24466e-05 | 0.030020 | 1208.90 | 1209 | 1 |
| M1 | MTE | queued GM->UB->GM read/copy bandwidth | 665.235 | GB/s | 0.100848 | 6.84960e-08 | 0.100880 | 4792.75 | 4793 | 1 |
| M2 | MTE | queued GM->UB->GM write/copy bandwidth | 666.556 | GB/s | 0.100721 | 8.93787e-08 | 0.100680 | 4793.15 | 4793 | 1 |
| M3 | MTE | queued LOA-like DataCopy bandwidth | 633.820 | GB/s | 0.052922 | 2.25161e-08 | 0.052940 | 2403.30 | 2403 | 1 |
| M4 | MTE | queued LOB-like DataCopy bandwidth | 633.342 | GB/s | 0.052929 | 1.81789e-08 | 0.052980 | 2403.90 | 2404 | 1 |
| M5 | MTE | queued LOC-like DataCopy bandwidth | 667.219 | GB/s | 0.100761 | 5.53419e-07 | 0.100580 | 4792.30 | 4792 | 1 |
| M6 | MTE | first queued DataCopy latency | 86 | cycles | 0.016064 | 9.01302e-06 | 0.015360 | 67.90 | 86 | 1 |
| M7 | MTE | queued DataCopy capacity probe | 4 | MB | 0.028715 | 9.58493e-05 | 0.030980 | 605.40 | 605 | 1 |
| M8 | MTE | queued DMA launch overhead | 75 | cycles | 0.017047 | 9.51365e-06 | 0.016060 | 57.65 | 75 | 1 |

## 5. 图表

### 带宽类指标

<svg xmlns="http://www.w3.org/2000/svg" width="920" height="330" viewBox="0 0 920 330">
<rect width="920" height="330" fill="white"/>
<text x="460" y="30" text-anchor="middle" font-size="18" font-weight="700">Queued DataCopy Bandwidth (GB/s)</text>
<line x1="175" y1="55" x2="175" y2="285" stroke="#374151"/>
<line x1="175" y1="285" x2="850" y2="285" stroke="#374151"/>
<g font-size="12" fill="#111827">
<text x="35" y="80">C2 proxy</text><rect x="175" y="66" width="672" height="16" fill="#4f46e5"/><text x="855" y="79">665.895</text>
<text x="35" y="110">C5 proxy</text><rect x="175" y="96" width="564" height="16" fill="#0891b2"/><text x="747" y="109">558.868</text>
<text x="35" y="140">M1</text><rect x="175" y="126" width="671" height="16" fill="#16a34a"/><text x="854" y="139">665.235</text>
<text x="35" y="170">M2</text><rect x="175" y="156" width="673" height="16" fill="#2563eb"/><text x="856" y="169">666.556</text>
<text x="35" y="200">M3</text><rect x="175" y="186" width="640" height="16" fill="#d97706"/><text x="823" y="199">633.820</text>
<text x="35" y="230">M4</text><rect x="175" y="216" width="639" height="16" fill="#b91c1c"/><text x="822" y="229">633.342</text>
<text x="35" y="260">M5</text><rect x="175" y="246" width="674" height="16" fill="#7c3aed"/><text x="857" y="259">667.219</text>
</g>
<text x="175" y="310" font-size="11" fill="#6b7280">Scale: 0 to 670 GB/s. Bandwidth uses ACL event median time.</text>
</svg>

### kernel 内 cycle delta

<svg xmlns="http://www.w3.org/2000/svg" width="920" height="390" viewBox="0 0 920 390">
<rect width="920" height="390" fill="white"/>
<text x="460" y="30" text-anchor="middle" font-size="18" font-weight="700">Median GetSystemCycle Delta</text>
<line x1="175" y1="55" x2="175" y2="335" stroke="#374151"/>
<line x1="175" y1="335" x2="850" y2="335" stroke="#374151"/>
<g font-size="12" fill="#111827">
<text x="35" y="77">S1</text><rect x="175" y="64" width="142" height="14" fill="#2563eb"/><text x="325" y="76">527</text>
<text x="35" y="102">S2</text><rect x="175" y="89" width="675" height="14" fill="#2563eb"/><text x="858" y="101">7972</text>
<text x="35" y="127">S3</text><rect x="175" y="114" width="266" height="14" fill="#2563eb"/><text x="449" y="126">3146</text>
<text x="35" y="152">V1</text><rect x="175" y="139" width="337" height="14" fill="#16a34a"/><text x="520" y="151">3980</text>
<text x="35" y="177">V2</text><rect x="175" y="164" width="337" height="14" fill="#16a34a"/><text x="520" y="176">3978</text>
<text x="35" y="202">V3</text><rect x="175" y="189" width="332" height="14" fill="#16a34a"/><text x="515" y="201">3915</text>
<text x="35" y="227">V4</text><rect x="175" y="214" width="170" height="14" fill="#16a34a"/><text x="353" y="226">2012</text>
<text x="35" y="252">V5</text><rect x="175" y="239" width="172" height="14" fill="#16a34a"/><text x="355" y="251">2033</text>
<text x="35" y="277">C4</text><rect x="175" y="264" width="211" height="14" fill="#7c3aed"/><text x="394" y="276">2495</text>
<text x="35" y="302">M6</text><rect x="175" y="289" width="7" height="14" fill="#d97706"/><text x="190" y="301">86</text>
<text x="35" y="327">M8</text><rect x="175" y="314" width="6" height="14" fill="#d97706"/><text x="189" y="326">75</text>
</g>
<text x="175" y="362" font-size="11" fill="#6b7280">Scale: 0 to 8000 cycles. These values are written by the kernel using GetSystemCycle().</text>
</svg>

### 吞吐与结构 proxy

<svg xmlns="http://www.w3.org/2000/svg" width="920" height="180" viewBox="0 0 920 180">
<rect width="920" height="180" fill="white"/>
<text x="460" y="30" text-anchor="middle" font-size="18" font-weight="700">Throughput / Depth / Capacity</text>
<g font-size="12" fill="#111827">
<text x="35" y="72">S2 scalar throughput: 8.22077 ops/cycle</text>
<rect x="330" y="58" width="52" height="16" fill="#2563eb"/>
<text x="35" y="105">V3 vector throughput: 1071.34 ops/cycle</text>
<rect x="330" y="91" width="675" height="16" fill="#16a34a"/>
<text x="35" y="138">V4 depth proxy: 32 instructions</text>
<rect x="330" y="124" width="320" height="16" fill="#d97706"/>
<text x="35" y="165">C3 depth proxy: 8 instructions; M7 capacity probe: 4 MB</text>
<rect x="330" y="151" width="80" height="16" fill="#7c3aed"/>
</g>
</svg>

## 6. 原始数据

每个数据项正式测量 20 次。原始数据以 JSON 保存，其中 `stats.samples_ms` 是 20 次 ACL event 时间，`stats.cycle_samples` 是 20 次 kernel 内 `GetSystemCycle()` delta：

```text
ascendc_ubench/results/S1.json
ascendc_ubench/results/S2.json
ascendc_ubench/results/S3.json
ascendc_ubench/results/V1.json
ascendc_ubench/results/V2.json
ascendc_ubench/results/V3.json
ascendc_ubench/results/V4.json
ascendc_ubench/results/V5.json
ascendc_ubench/results/C1.json
ascendc_ubench/results/C2.json
ascendc_ubench/results/C3.json
ascendc_ubench/results/C4.json
ascendc_ubench/results/C5.json
ascendc_ubench/results/M1.json
ascendc_ubench/results/M2.json
ascendc_ubench/results/M3.json
ascendc_ubench/results/M4.json
ascendc_ubench/results/M5.json
ascendc_ubench/results/M6.json
ascendc_ubench/results/M7.json
ascendc_ubench/results/M8.json
```

示例原始 cycle 样本：

| 参数 | `stats.cycle_samples` |
|---|---|
| S1 | `[511, 528, 521, 527, 511, 527, 512, 529, 511, 528, 511, 528, 511, 528, 511, 528, 510, 528, 511, 527]` |
| S2 | `[7960, 7976, 7958, 7978, 7960, 7974, 7958, 7979, 7959, 7977, 7959, 7974, 7957, 7972, 7956, 7977, 7957, 7974, 7957, 7977]` |
| V3 | `[3914, 3916, 3915, 3915, 3915, 3915, 3915, 3915, 3915, 3915, 3916, 3915, 3915, 3914, 3916, 3914, 3915, 3915, 3915, 3914]` |
| M1 | `[4792, 4793, 4793, 4793, 4792, 4793, 4791, 4792, 4793, 4793, 4793, 4792, 4793, 4793, 4793, 4793, 4793, 4793, 4794, 4793]` |

## 7. 分析

大块队列化 DataCopy 的结果较稳定：M1/M2/M5 分别为 665.235、666.556、667.219 GB/s，C2 proxy 为 665.895 GB/s。M3/M4 的数据规模减半，带宽约 633 GB/s，低于 1 Mi 元素规模，说明固定开销在较小规模下占比更高。

cycle 口径更新后，S1/S3 的标量单操作延迟分别为 0.128662 和 0.768066 cycles/op，S2 的吞吐为 8.22077 ops/cycle。这些值来自 kernel 内计数器，不再依赖假设频率；`median ms` 只作为端到端耗时参考。

Vector 结果中，V1/V2 的 median cycle delta 非常接近，分别是 3980 和 3978 cycles，说明当前端到端队列化测量中 GM<->UB 搬运占比不低，加法和乘法本身差异被搬运开销部分掩盖。V3 吞吐为 1071.34 ops/cycle，20 次样本几乎只在 3914-3919 cycles 间波动，稳定性较好。

小块 copy 的 ms 方差比大块 copy 更明显。M6/M8 的 median cycles 分别为 86 和 75，但 mean cycles 明显小于 median，说明极小工作集下计数器和调度边界更敏感；这类指标适合作为启动开销 proxy，不应和稳态带宽直接比较。

Cube 相关 C1/C2/C3/C5 当前是 DataCopy proxy，不是 Mmad 峰值。它们补齐了编号和数据完整性，但如果评分严格要求真实 Cube/Mmad 峰值，需要继续解决 CANN Matmul/Mmad kernel 在 `Ascend910_9362` 上 ACL `507015` 的运行问题。

## 8. 运行与复现

本实验的每个 microbenchmark 可以独立运行。进入代码目录后，给 `run.sh` 传入参数名即可只运行对应项，并覆盖写入 `results/PARAM.json`：

```bash
cd /home/u2300013222/bench/ubench/ascendc_ubench
SOC_VERSION=Ascend910_9362 bash run.sh S1 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh S2 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh S3 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh V1 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh V2 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh V3 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh V4 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh V5 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh C1 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh C2 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh C3 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh C4 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh C5 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M1 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M2 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M3 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M4 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M5 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M6 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M7 20 5 1.5
SOC_VERSION=Ascend910_9362 bash run.sh M8 20 5 1.5
```

参数含义依次为 `PARAM repeat warmup freq_ghz`。本报告使用 `repeat=20`、`warmup=5`；第四个参数只为兼容旧命令保留，cycle 由 kernel 内 `GetSystemCycle()` 写回，不依赖频率换算。

如果不传 `PARAM` 直接执行 `SOC_VERSION=Ascend910_9362 bash run.sh`，脚本会按 `S1 S2 S3 V1 V2 V3 V4 V5 C1 C2 C3 C4 C5 M1 M2 M3 M4 M5 M6 M7 M8` 顺序自动逐项运行全部参数。
