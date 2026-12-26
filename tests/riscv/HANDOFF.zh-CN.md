# 在另一台电脑上接手 Tiramisu 的 K3 X100 验收

这条工作线使用 [qingwan12138/tiramisu 的 riscv 分支](https://github.com/qingwan12138/tiramisu/tree/riscv)。编译在 x86-64 Linux 上完成，板端只运行生成的 RV64 Linux 程序。另一台电脑只需能把文件传到板子并取回结果。开发板上无需安装 Codex、Tiramisu、LLVM 或 Python。

## 给接手的 Codex

> 请读完本文件。仅在独立目录中工作，记录当前提交，确认用户指定的 K3 连接和可用时间。先执行默认正确性验收，取回并校验结果包，给出 CPU、VLEN、提交和各项结果。若运行环境不符合要求，请保留日志并说明原因。只有确认板子空闲且允许计时后，再在同一颗 X100 核上做独立的性能测量。不要操作其他项目、虚拟机、计时实验、全局依赖或已有网络转发。不要把连接信息和实测数据上传到公开仓库。

## 进度和剩余工作

| 阶段 | 已有能力 | 还需确认 |
| --- | --- | --- |
| 1. 原生 AOT | RV64GC、LP64D，保留 x86 接口，提供单线程向量加、GEMM、2mm | 后续改动继续跑两套回归 |
| 2. X100 向量化 | RVV 1.0、Zvl256b，按结果类型选宽度，支持交换、分块和展开组合 | CI 的 QEMU 和反汇编只证明模拟环境下的功能与指令 |
| 3. K3 真机 | 提供离线包、核心筛选、能力检测和结果校验 | 需要真实 K3 的验收包 |
| 4. 性能 | 提供同核、成对、分轮的 FP32 GEMM 测量程序 | 需要独占时段、重复实测和退化分析 |
| 5. 维护 | 锁定 Halide，隔离 LLVM 13 与 LLVM 14，验证无 V 和短向量机器的标量路径 | 持续扩大形状、类型、系统版本与真机回归覆盖 |

当前以 X100 为第一目标。暂不把厂商扩展、板端自举、PSES 集成或其他芯片调优算入这次验收。

## 1. 在有板端连接的电脑上取包

已有随附的 `x100-rvv1p0-vlen256.tar.gz` 时可直接使用，保存它对应的完整提交号。需要从仓库开始时，在新的工作目录运行以下命令。下载前确认当前提交的两项托管检查均成功。

```sh
git clone --single-branch --branch riscv https://github.com/qingwan12138/tiramisu.git tiramisu-x100
cd tiramisu-x100
git rev-parse HEAD
gh run list --repo qingwan12138/tiramisu --branch riscv --workflow riscv.yml --event push --commit "$(git rev-parse HEAD)" --status success --limit 1 --json databaseId,headSha,url
```

把下面的 `RUN_ID` 替换成上一步返回的数字 `databaseId`。也可在 [Actions](https://github.com/qingwan12138/tiramisu/actions/workflows/riscv.yml?query=branch%3Ariscv) 选择相同提交的成功记录，下载并解开名为 `x100-rvv1p0-vlen256` 的外层 ZIP。

```sh
gh run download RUN_ID --repo qingwan12138/tiramisu --name x100-rvv1p0-vlen256 --dir board-package
```

托管产物有保存期限。若已过期，可从已保存的副本取包，或按 [X100 构建说明](X100.md) 在隔离的 Linux 主机上重建。不要在正在做计时实验的机器上编译。源代码中的 `tests/riscv/rvv_generator.cpp` 是调度示例，`utils/rvv/halide14-x100.patch` 仅应用于独立导出的 Halide 源码。

## 2. 在板子上先验证正确性

使用用户已有且授权的传输方式，例如局域网 SSH 或移动存储。将压缩包放到 K3 上新建的可执行目录，先对照 Actions 日志末尾或提供者给出的 SHA-256，再解压。板端需要 Bash、GNU Coreutils、tar、gzip 和 taskset。

```bash
sha256sum x100-rvv1p0-vlen256.tar.gz
tar -xzf x100-rvv1p0-vlen256.tar.gz
head -n 1 build-info.txt
sha256sum -c --quiet SHA256SUMS
bash run-x100.sh
```

`build-info.txt` 首行必须对应要测的提交。脚本只选择设备树标为 `spacemit,x100`、在线且允许绑核的 CPU。传入 Linux CPU 编号可指定其中一颗，例如 `bash run-x100.sh 4` 仅在 CPU 4 已确认可用时运行。它只改变子进程的亲和性，不改频率、电源策略或系统配置。

成功时需要看到 `VLEN=256`、`PASS: 3 RVV kernels`、`PASS: 6 GEMM variants`，并得到 `x100-results-XXXXXXXX.tar.gz`。请把压缩包及其 SHA-256 原样取回。脚本不会自动上传任何内容。

- 退出 77 代表核心或向量能力未通过检查。查看 Linux 设备树、在线状态、允许的 CPU 范围和线程 V 状态。不要跳过检测后把结果当作 X100 验收。
- 其他非零退出表示参数、环境、完整性或数值检查失败。保留终端输出和已生成的日志目录，排除问题后重新运行。
- 只想诊断普通 RV64 主机时，可在校验文件后运行 `HL_NUM_THREADS=1 ./x100_compare`。无可用 V 或 VLEN 小于 256 时只调用三个标量内核。此路径不确认核心型号。

## 3. 在接手电脑上核验

从已检出的仓库根目录执行，Python 3.9 或更高版本即可。把 `RESULT.tar.gz` 换成实际结果包路径。如果分支已经前进，用验收开始时记录的 40 位提交号替换命令中的提交查询。离线包也带有同一个 `report-x100.py`。

```sh
python3 tests/riscv/report-x100.py RESULT.tar.gz --commit "$(git rev-parse HEAD)"
```

工具检查清单、文件内容、提交、CPU、VLEN 和通过标记。校验和可发现损坏，无法独立证明物理设备来源。结果中 `report.txt` 的 `MANIFEST_SHA256` 可与原始板端包的 `sha256sum SHA256SUMS` 对照。不要将模拟运行输出、合成样本或退出 77 记作真机通过。

## 4. 仅在板子空闲时做性能对照

默认验收不计时。先确认没有其他实验占用板子，并使用前一步成功的同一颗核。把下例中的 `CPU_NUMBER` 换成已记录的数字。

```bash
bash run-x100.sh --benchmark CPU_NUMBER
```

取回新的结果包，按第 3 步校验。包内保留 `samples.csv`。每个版本执行相同的 64×64×64 FP32 矩阵乘，从零初始化输出。三组调度分别为连续列访问、4×4 行与归约维分块、相同分块再显式展开内层归约。每组都有标量和 RVV 版本，先核对数值，再各预热 3 次。24 轮交替先后，每批 16 次调用。报告给出每次调用的纳秒中位数、绝对中位差，以及各轮标量时间除以 RVV 时间所得比值的中位数。

保存多次独立运行的原始包、系统内核版本和 CPU 编号。比较相同提交、相同核心与相同环境下的结果。若波动大或 RVV 变慢，先检查负载、频率策略、访存和实际指令。这个固定形状的结果不能直接外推到其他规模或算子。不要用 QEMU 推断性能。
