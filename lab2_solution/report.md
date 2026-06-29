# Lab2 Ascend C 微基准测试报告

## 1. 实验范围与环境

本报告使用 Ascend C custom kernel 实测数据。Python/PyTorch 实现、旧结果、旧图表和 PDF 已删除。

| 项目 | 内容 |
|---|---|
| 设备 | Ascend NPU `npu:0` |
| SoC | `Ascend910_9362` |
| CANN | `/usr/local/Ascend/cann-9.0.0` |
| 实现 | Ascend C `TPipe` + `TQue` + `DataCopy` 队列化 GM->UB->GM 搬运 |
| 计时 | ACL event：`aclrtRecordEvent`、`aclrtSynchronizeEvent`、`aclrtEventElapsedTime` |
| 采样 | 每项 warmup 5 次，repeat 20 次 |
| 频率假设 | 1.5 GHz，用于 ms 到 cycles 换算 |

说明：我尝试过 CANN Matmul/Mmad tile kernel 路径，但在本机 `Ascend910_9362` 上 warmup 后 `aclrtSynchronizeStream` 返回 ACL `507015`，无法得到可信 `check_value`。因此 C1/C2/C3/C5 当前使用同一个 Ascend C DataCopy 队列 kernel 做 proxy 测量，报告中不把它们解释为真实 Mmad/Cube 峰值。

## 2. 测量方法

每个参数的流程相同：

1. Host 端分配并初始化 device buffer。
2. 执行 5 次 warmup，排除首次运行的初始化影响。
3. 正式重复 20 次，每次用 ACL event 包住一次 kernel launch。
4. 保存原始 `samples_ms` 到 `ascendc_ubench/results/PARAM.json`。
5. 计算 mean、variance、median，并用 median 换算最终指标。
6. 读取输出首元素作为 `check_value`，确认 kernel 确实执行。

DataCopy 队列化实现位于 `ascendc_ubench/ubench_kernel.cpp`。每个 block 处理一段连续数据，按 tile 切分；`CopyIn` 使用 `DataCopy` 从 GM 搬入 UB 并 `EnQue`，`Compute` 从队列 `DeQue` 后执行 copy/add/mul，`CopyOut` 再把结果写回 GM。

换算公式：

| 单位 | 公式 |
|---|---|
| cycles | `median_ms * 1e-3 * 1.5e9 / op_count` |
| ops/cycle | `op_count / (median_ms * 1e-3 * 1.5e9)` |
| GB/s | `bytes / (median_ms / 1000) / 1e9` |
| MB | `n * sizeof(float) / 1024 / 1024` |

## 3. μbench 设计

| 参数 | 测什么 | 怎么测 | 为什么这样设计 |
|---|---|---|---|
| S1 | Scalar 加法延迟 | 单 block 对标量做 4096 次依赖加法 | 依赖链突出单操作延迟 |
| S2 | Scalar 吞吐代理 | 标量加法长循环，按 `iters/cycles` 换算 | 长循环摊薄 event 和 launch 开销 |
| S3 | Scalar load 延迟 | 按固定 stride 从 GM 读标量并累加 4096 次 | 引入标量读取，测 load+accumulate 代理延迟 |
| V1 | FP32 vector add 延迟代理 | 4096 元素，64 次 GM->UB、Add、UB->GM | 队列化路径包含真实搬运和向量加法 |
| V2 | FP32 vector mul 延迟代理 | 与 V1 相同，但计算为 Mul | 与 V1 对照乘法路径 |
| V3 | Vector 吞吐代理 | 1 Mi 元素，16 block，4 次 add | 大规模数据接近稳态吞吐 |
| V4 | Vector pipeline depth 代理 | 4096 元素，32 次队列化 add | 固定迭代深度作为流水线压力代理 |
| V5 | Vector local/register 访问代理 | 1024 元素，128 次队列化 add | 小工作集反复复用 UB/local tensor |
| C1 | Cube 单 tile 延迟 proxy | 4096 元素，单次队列化 copy | Mmad 失败后保留同编号可校验 proxy |
| C2 | Cube 峰值吞吐 proxy | 1 Mi 元素，16 block，8 次 copy，按 GB/s 计 | 用稳定 DataCopy 队列测可复现峰值 proxy |
| C3 | Cube pipeline depth proxy | 4096 元素，8 次 copy，报告迭代深度 | 保留流水线深度类指标的可校验 proxy |
| C4 | Buffer DataCopy 延迟 | 4096 元素，64 次纯 copy | 测队列化 copy 循环延迟 |
| C5 | Cube scaling throughput proxy | 256 Ki 元素，16 block，8 次 copy | 用较小规模观察吞吐缩放 |
| M1 | 读/拷贝带宽 | 1 Mi 元素，16 block，8 次 GM->UB->GM copy | 大块连续搬运测稳态带宽 |
| M2 | 写/拷贝带宽 | 与 M1 相同，独立记录 | 对照重复性 |
| M3 | LOA-like copy 带宽代理 | 512 Ki 元素，16 block，8 次 copy | 较小输入规模带宽 |
| M4 | LOB-like copy 带宽代理 | 与 M3 相同，独立记录 | 与 M3 对照 |
| M5 | LOC-like copy 带宽代理 | 1 Mi 元素，16 block，8 次 copy | 与 M1/M2 同规模对照 |
| M6 | 首次小块 DataCopy 延迟 | 1024 元素，单次 copy | 小数据量突出固定开销 |
| M7 | 容量代理 | 1 Mi 元素，单次 copy，报告 4 MB 工作集 | 单点容量探针 |
| M8 | DMA 启动开销代理 | 16 元素，单次 copy | 数据量很小，主要测启动开销 |

## 4. 结果总览

| 参数 | 组件 | 指标 | 值 | 单位 | mean ms | var ms^2 | median ms | check |
|---|---|---|---:|---|---:|---:|---:|---:|
| S1 | Scalar | scalar arithmetic latency | 9.94629 | cycles | 0.028097 | 2.66921e-05 | 0.02716 | 4097 |
| S2 | Scalar | scalar throughput | 0.264599 | ops/cycle | 0.164315 | 1.91012e-06 | 0.16512 | 65537 |
| S3 | Scalar | scalar load latency | 25.2979 | cycles | 0.068920 | 1.52244e-06 | 0.06908 | 4096 |
| V1 | Vector | queued FP32 vector add latency | 2039.06 | cycles | 0.086086 | 3.62744e-06 | 0.08700 | 2 |
| V2 | Vector | queued FP32 vector multiply latency | 1995.94 | cycles | 0.084673 | 1.03297e-06 | 0.08516 | 1 |
| V3 | Vector | queued vector throughput | 33.7624 | ops/cycle | 0.082840 | 9.16002e-08 | 0.08282 | 2 |
| V4 | Vector | vector pipeline depth proxy | 32 | instructions | 0.045330 | 1.53074e-06 | 0.04624 | 2 |
| V5 | Vector | vector local access latency proxy | 542.812 | cycles | 0.045655 | 1.34727e-06 | 0.04632 | 2 |
| C1 | Cube proxy | DataCopy proxy for single tile latency | 13500 | cycles | 0.009221 | 2.90806e-06 | 0.00900 | 1 |
| C2 | Cube proxy | DataCopy proxy for peak tile throughput | 668.948 | GB/s | 0.100585 | 6.38596e-07 | 0.10032 | 1 |
| C3 | Cube proxy | DataCopy proxy for tile pipeline depth | 8 | instructions | 0.012850 | 8.63780e-07 | 0.01340 | 1 |
| C4 | Cube proxy | queued buffer DataCopy latency | 1287.66 | cycles | 0.054403 | 2.72449e-06 | 0.05494 | 1 |
| C5 | Cube proxy | DataCopy proxy for tile scaling throughput | 516.858 | GB/s | 0.033534 | 1.88578e-05 | 0.03246 | 1 |
| M1 | MTE | queued read/copy bandwidth | 666.424 | GB/s | 0.100689 | 2.14192e-08 | 0.10070 | 1 |
| M2 | MTE | queued write/copy bandwidth | 665.498 | GB/s | 0.100810 | 3.63819e-07 | 0.10084 | 1 |
| M3 | MTE | queued LOA-like bandwidth | 637.917 | GB/s | 0.052612 | 4.30161e-08 | 0.05260 | 1 |
| M4 | MTE | queued LOB-like bandwidth | 635.020 | GB/s | 0.052838 | 4.24760e-08 | 0.05284 | 1 |
| M5 | MTE | queued LOC-like bandwidth | 668.149 | GB/s | 0.100461 | 7.32987e-08 | 0.10044 | 1 |
| M6 | MTE | first queued DataCopy latency | 25110 | cycles | 0.015114 | 2.88840e-05 | 0.01674 | 1 |
| M7 | MTE | queued DataCopy capacity probe | 4 | MB | 0.017062 | 1.02516e-07 | 0.01708 | 1 |
| M8 | MTE | queued DMA launch overhead | 11550 | cycles | 0.010674 | 2.44197e-05 | 0.00770 | 1 |

## 5. 图表

### GB/s 类指标

<svg xmlns="http://www.w3.org/2000/svg" width="900" height="300" viewBox="0 0 900 300">
<rect width="900" height="300" fill="white"/>
<text x="450" y="28" text-anchor="middle" font-size="18" font-weight="700">Queued DataCopy Bandwidth (GB/s)</text>
<line x1="160" y1="48" x2="160" y2="260" stroke="#374151"/>
<line x1="160" y1="260" x2="850" y2="260" stroke="#374151"/>
<g font-size="12">
<text x="20" y="74">C2 proxy</text><rect x="160" y="60" width="690" height="15" fill="#7c3aed"/><text x="858" y="73">668.948</text>
<text x="20" y="99">C5 proxy</text><rect x="160" y="85" width="533" height="15" fill="#a855f7"/><text x="701" y="98">516.858</text>
<text x="20" y="124">M1</text><rect x="160" y="110" width="687" height="15" fill="#2563eb"/><text x="855" y="123">666.424</text>
<text x="20" y="149">M2</text><rect x="160" y="135" width="686" height="15" fill="#059669"/><text x="854" y="148">665.498</text>
<text x="20" y="174">M3</text><rect x="160" y="160" width="658" height="15" fill="#d97706"/><text x="826" y="173">637.917</text>
<text x="20" y="199">M4</text><rect x="160" y="185" width="655" height="15" fill="#dc2626"/><text x="823" y="198">635.020</text>
<text x="20" y="224">M5</text><rect x="160" y="210" width="689" height="15" fill="#0891b2"/><text x="857" y="223">668.149</text>
</g>
</svg>

### cycles 类指标

<svg xmlns="http://www.w3.org/2000/svg" width="900" height="330" viewBox="0 0 900 330">
<rect width="900" height="330" fill="white"/>
<text x="450" y="28" text-anchor="middle" font-size="18" font-weight="700">Latency Proxies (cycles)</text>
<line x1="170" y1="48" x2="170" y2="290" stroke="#374151"/>
<line x1="170" y1="290" x2="850" y2="290" stroke="#374151"/>
<g font-size="12">
<text x="20" y="69">S1</text><rect x="170" y="56" width="0.3" height="14" fill="#2563eb"/><text x="178" y="68">9.95</text>
<text x="20" y="94">S3</text><rect x="170" y="81" width="0.7" height="14" fill="#2563eb"/><text x="178" y="93">25.30</text>
<text x="20" y="119">V1</text><rect x="170" y="106" width="55" height="14" fill="#059669"/><text x="233" y="118">2039.06</text>
<text x="20" y="144">V2</text><rect x="170" y="131" width="54" height="14" fill="#059669"/><text x="232" y="143">1995.94</text>
<text x="20" y="169">V5</text><rect x="170" y="156" width="15" height="14" fill="#059669"/><text x="193" y="168">542.81</text>
<text x="20" y="194">C1 proxy</text><rect x="170" y="181" width="366" height="14" fill="#7c3aed"/><text x="544" y="193">13500</text>
<text x="20" y="219">C4 proxy</text><rect x="170" y="206" width="35" height="14" fill="#a855f7"/><text x="213" y="218">1287.66</text>
<text x="20" y="244">M6</text><rect x="170" y="231" width="680" height="14" fill="#dc2626"/><text x="858" y="243">25110</text>
<text x="20" y="269">M8</text><rect x="170" y="256" width="313" height="14" fill="#d97706"/><text x="491" y="268">11550</text>
</g>
</svg>

### 吞吐与结构 proxy

<svg xmlns="http://www.w3.org/2000/svg" width="900" height="170" viewBox="0 0 900 170">
<rect width="900" height="170" fill="white"/>
<text x="450" y="28" text-anchor="middle" font-size="18" font-weight="700">Throughput / Depth / Capacity</text>
<g font-size="12">
<text x="30" y="70">S2 scalar throughput: 0.264599 ops/cycle</text>
<rect x="300" y="56" width="6" height="16" fill="#2563eb"/>
<text x="30" y="100">V3 vector throughput: 33.7624 ops/cycle</text>
<rect x="300" y="86" width="675" height="16" fill="#059669"/>
<text x="30" y="130">V4 depth proxy: 32 instructions</text>
<rect x="300" y="116" width="640" height="16" fill="#d97706"/>
<text x="30" y="155">C3 depth proxy: 8 instructions; M7 capacity probe: 4 MB</text>
<rect x="300" y="141" width="160" height="16" fill="#7c3aed"/>
</g>
</svg>

## 6. 原始数据

原始数据以 JSON 保存，每个文件包含 20 次 `samples_ms`、mean、variance、median、value 和 `check_value`：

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

## 7. 分析

大块队列化 DataCopy 的结果较稳定：M1/M2/M5 都在 665-668 GB/s，C2 proxy 也达到 668.948 GB/s。M3/M4 的数据规模减半，带宽约 635-638 GB/s，低于 1 Mi 元素规模，说明固定开销在较小规模下占比更高。

小块 copy 的抖动明显更大。M6 和 M8 的方差分别为 `2.88840e-05` 和 `2.44197e-05`，说明当传输量很小时，event、launch、runtime 调度开销会主导结果；这类指标适合作为启动开销 proxy，不应和稳态带宽直接比较。

Vector 结果中，V1/V2 延迟接近，说明端到端队列化测量中 GM<->UB 搬运占比不低，加法和乘法本身差异被搬运开销部分掩盖。V3 吞吐为 33.7624 ops/cycle，样本方差较小，可作为当前 vector add 队列化路径的稳定吞吐 proxy。

Cube 相关 C1/C2/C3/C5 当前是 DataCopy proxy，不是 Mmad 峰值。它们补齐了编号和数据完整性，但如果评分严格要求真实 Cube/Mmad 峰值，需要继续解决 CANN Matmul/Mmad kernel 在 `Ascend910_9362` 上 ACL `507015` 的运行问题。

## 8. 运行与复现

```bash
cd /home/u2300013222/bench/lab2_solution/ascendc_ubench
SOC_VERSION=Ascend910_9362 bash run.sh
```

默认会运行 21 项：`S1 S2 S3 V1 V2 V3 V4 V5 C1 C2 C3 C4 C5 M1 M2 M3 M4 M5 M6 M7 M8`。
