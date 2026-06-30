# Lab2 Ascend C ubench

本目录保留 Ascend C 实现，不再包含 Python/PyTorch 版微基准。

## 文件

- `ascendc_ubench/ubench_kernel.cpp`: Ascend C kernel。MTE/Vector 路径使用 `TPipe` + `TQue` + `DataCopy` 完成 GM->UB->GM 队列化搬运，Scalar 路径使用 `GlobalTensor::GetValue/SetValue`。
- `ascendc_ubench/main.cpp`: ACL host launcher、event 计时、kernel cycle 样本回收、JSON 输出。
- `ascendc_ubench/run.sh`: CANN 9.0 构建与运行脚本。
- `ascendc_ubench/results/`: 本次真实 NPU 运行得到的 JSON 原始数据。
- `report.md`: 实验报告，包含测量方法、原始样本、统计信息和内嵌图表。

## 运行

逐项独立运行时，进入代码目录后给 `run.sh` 传入参数名：

```bash
cd bench/ubench/ascendc_ubench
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

参数含义依次为：`PARAM repeat warmup freq_ghz`。第四个参数只为兼容旧命令保留；当前 cycles 由 kernel 内 `GetSystemCycle()` 写回，不使用频率假设换算。每条命令只运行一个 microbenchmark，并覆盖写入 `results/PARAM.json`。不带 `PARAM` 执行 `bash run.sh` 时，脚本会按 `S1 S2 S3 V1 V2 V3 V4 V5 C1 C2 C3 C4 C5 M1 M2 M3 M4 M5 M6 M7 M8` 顺序自动逐项运行全部参数。

Cube/Mmad tile kernel 曾尝试接入 CANN Matmul 接口，但在本机 `Ascend910_9362` 上 warmup 同步返回 ACL `507015`，未能得到可信校验值。因此 C1/C2/C3/C5 在当前交付中使用同一个 Ascend C DataCopy 队列 kernel 作为 proxy 测量，报告中已明确标注，不把它们解释为真实 Mmad 峰值。
