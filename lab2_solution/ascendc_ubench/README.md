# Ascend C ubench

本目录是 Lab2 微基准的 Ascend C 实现。当前交付只保留真实运行并通过 `check_value` 校验的路径：Scalar、Vector 和 MTE/DataCopy。

## 构建和运行

```bash
cd bench/lab2_solution/ascendc_ubench
SOC_VERSION=Ascend910_9362 bash run.sh
```

单独运行某一项：

```bash
SOC_VERSION=Ascend910_9362 bash run.sh M1 20 5 1.5
```

参数含义为 `PARAM repeat warmup freq_ghz`。第四个参数只为兼容旧命令保留；当前 cycles 由 kernel 内 `GetSystemCycle()` 写回，不使用频率假设换算。默认完整列表为：

```text
S1 S2 S3 V1 V2 V3 V4 V5 C1 C2 C3 C4 C5 M1 M2 M3 M4 M5 M6 M7 M8
```

## 实现

- `ubench_kernel.cpp`: Ascend C kernel。MTE/Vector 使用 `TPipe`、`TQue`、`DataCopy`，执行 GM->UB->GM 队列化搬运，并用 `GetSystemCycle()` 写回 kernel 内 cycle delta。
- `main.cpp`: ACL host launcher，使用 ACL event 计时，回收 kernel cycle 样本并输出 JSON。
- `CMakeLists.txt`: CANN 9.0 `ascendc_library` 构建配置。
- `results/`: 当前机器上使用 `SOC_VERSION=Ascend910_9362` 得到的实测 JSON。

Cube/Mmad tile kernel 路径在本机 warmup 同步阶段返回 ACL `507015`，没有可信校验值。因此 C1/C2/C3/C5 使用当前稳定的 DataCopy 队列 kernel 作为 proxy 测量，报告中不会把它们解释为真实 Mmad 峰值。
