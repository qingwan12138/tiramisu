# Tiramisu · SpacemiT K3 X100 上机指南

这份交接包直接面向 K3 的 X100 核。主机负责编译和分析，板端只需要 RV64 Linux、Bash、GNU Coreutils、tar、gzip、grep 和 util-linux 的 taskset。板子上无需安装 Codex、Python、LLVM 或 Tiramisu。

## 快速开始

从可信来源取得完整的 `x100-rvv1p0-vlen256` 产物。解开外层 ZIP，保留其中 8 个文件，内层 `.tar.gz` 不用手动解压。两种运行方式任选其一。默认只验收正确性。

| 场景 | 在哪里运行 | 命令 |
| --- | --- | --- |
| 不联网，检查整包 | 电脑上的解压目录 | `python3 k3.py --check` |
| 已有受信任的 K3 SSH 别名 | 同一目录 | `python3 k3.py --ssh k3-x100` |
| 离线复制整个目录 | K3 上可写、可执行的新目录 | `bash k3.sh` |
| 核对取回的结果 | 电脑上的解压目录 | `python3 k3.py --report 结果包.tar.gz` |

主机需要 Python 3.9 或更高版本，仅用标准库。Windows 可把 `python3` 换成 `py -3`。连接别名 `k3-x100` 只是示例。主机必须能使用 OpenSSH 直接登录这个已核实身份的目标。请勿在对话、脚本或 Git 仓库中保存口令或私钥。

## 给另一台电脑上的 Codex

> 从 [qingwan12138/tiramisu 的 riscv 分支](https://github.com/qingwan12138/tiramisu/tree/riscv) 接手。只用独立目录和用户指定的 K3，记录版本，先离线校验，再探测核心并执行默认验收，取回结果后核对清单、提交、CPU、VLEN 和各项结果。仅在板子空闲且允许计时的时段，在同一颗 X100 核上测量。保留原始结果和诊断。不要操作其他项目、虚拟机、现有实验、全局依赖或已有转发。不要把连接信息和实测数据上传到公开仓库。

| 阶段 | 已准备 | 上机后需要的证据 |
| --- | --- | --- |
| 1. 原生 AOT | RV64GC、LP64D，原有 x86 回归，向量加、GEMM、2mm | 实际运行环境与发布的 ABI 匹配 |
| 2. X100 向量化 | RVV 1.0、Zvl256b，按类型选宽度，交换、分块和展开 | 真机结果与参考实现一致 |
| 3. 真机验收 | 设备树、亲和性、线程能力、保护性退出和离线报告 | 真机生成的 `verify` 包 |
| 4. 性能 | 同核标量与 RVV 对照，批次轮换、原始数据、配对统计 | 多个独立的真机 `benchmark` 包，记录波动和退化 |
| 5. 维护 | 隔离工具链、安装验证、短向量标量回退、托管回归 | 根据实际系统版本与性能结果选择参数并建立板端基线 |

## 取得相同版本并核对来源

已有可信副本可以跳过下载。需要从仓库开始时，在独立的工作目录执行以下命令。确认标量、X100、OpenSSH 传输与 Windows 交接检查全部通过。若分支已前进，可以使用交接时固定的 40 位提交号替换下方查询。

```sh
git clone --single-branch --branch riscv https://github.com/qingwan12138/tiramisu.git tiramisu-x100
cd tiramisu-x100
git rev-parse HEAD
gh run list --repo qingwan12138/tiramisu --branch riscv --workflow riscv.yml --event push --commit "$(git rev-parse HEAD)" --status success --limit 1 --json databaseId,headSha,url
```

把 `RUN_ID` 换成返回的数字 `databaseId`。也可以从 [Actions](https://github.com/qingwan12138/tiramisu/actions/workflows/riscv.yml?query=branch%3Ariscv) 选择同一提交下载。产物有保存期限，建议保留完整副本。过期后可在独立的 x86-64 Linux 环境按[构建说明](https://github.com/qingwan12138/tiramisu/blob/riscv/tests/riscv/X100.md)重建。

```sh
gh run download RUN_ID --repo qingwan12138/tiramisu --name x100-rvv1p0-vlen256 --dir board-package
cd board-package
```

若产物过期，在已装好[构建依赖](https://github.com/qingwan12138/tiramisu/blob/riscv/tests/riscv/X100.md#reproduce-on-the-host)的独立 Ubuntu 24.04 x86-64 环境中，从没有 `build/` 的干净源码目录执行 `JOBS=2 bash tests/riscv/build-kit.sh x100`。它会在仓库内构建、测试和打包，结果在 `build/rvv-x100/ready/`。保留该次生成的摘要。不同构建的压缩包和清单可能不同，不能混用。

在执行前，用已核实的提交号和 Actions 中 **Build and test AOT kernels and prepare the portable K3 kit** 步骤打印的 `K3-SHA256SUMS SHA-256` 核对。该值是清单文件的摘要，和外层 ZIP 或内层 tar.gz 的摘要不同。在 PowerShell 可先用 `Get-FileHash .\K3-SHA256SUMS` 核对。下面两个占位符要换成实际值。

```sh
python3 k3.py --check --commit FULL_COMMIT --digest KIT_DIGEST
```

此检查不会联网。两个入口都会检查整包、内层清单与提交是否相符。校验和用于排查文件损坏和版本混用，物理设备来源需要单独确认。

## 从电脑运行

仅使用用户已授权的具体 SSH 别名。电脑当前目录必须可写，板端登录目录需要可写、可执行。非交互式 SSH 启动脚本不应向标准输出打印欢迎信息，以免污染传输的压缩包。脚本使用现有主机密钥记录和非交互登录，禁止转发和复用现有控制连接，不修改 SSH 配置。每次都在板端登录目录下新建 `k3-x100-随机值`，不覆盖旧数据。主机不需要管理员权限。

```sh
python3 k3.py --ssh k3-x100 --probe
python3 k3.py --ssh k3-x100
```

需要锁定给定版本时，可以在 `--ssh` 和 `--report` 命令后继续传入相同的 `--commit` 和 `--digest`。探测会逐核读取当前线程可用的向量宽度，列出 `eligible X100 VLEN=256` 和排除原因，不运行计算内核。实际验收会在允许使用的 CPU 范围中筛选在线、可绑定、设备树含 `spacemit,x100` 的核心。可追加 `--cpu 4` 指定核，仅在探测确认 CPU 4 可用时这样做。脚本只给子进程绑核，不改变频率或电源策略。主机自动取回一个 `k3-x100-*-results.tar.gz`，并检查其构建清单与提交。若连接中断，按输出的板端目录找回日志，失败时不要将残缺结果当成通过。

## 直接在板上运行

将整套 8 个文件按原样复制到 K3 上的新目录。建议在本地 Linux 文件系统上解压，避免不可执行的挂载点或行尾被转换。进入该目录后运行以下命令。

```bash
bash k3.sh --check
bash k3.sh --probe
bash k3.sh
```

指定 CPU 时把编号放在最后，如 `bash k3.sh 4`。每次使用新目录。记下最后打印的 `K3_RESULT=` 路径，把对应的压缩包原样带回电脑后执行 `python3 k3.py --report 结果包.tar.gz`。工具会自动使用原始 `X100-SHA256SUMS` 和 `K3-COMMIT.txt` 检查结果。压缩包不必解开，不会自动上传。

## 判断是否通过

验收需要退出码 0、完整结果包和以下标记。检查覆盖 I32 加法及两种浮点矩阵运算、I8/U16/I64 加法、应用端自动选择向量内核、带一圈边界的五点模板计算、长度为 1、7、8、9、16、17 的数组首尾保护页检查，以及 3 种尺寸 × 3 种调度 × 2 种指令集的 FP32 GEMM 对照。

```text
VLEN=256
PASS: 3 RVV kernels
Integer VLEN=256
PASS: 3 RVV integer widths
PASS: application selected rvv
PASS: five-point stencil
Edge VLEN=256
PASS: 6 RVV lengths guarded at both ends
PASS: 3 RVV schedules guarded at both ends
PASS: 18 GEMM variants
```

- 退出 77 表示不满足核心或向量条件。检查 Linux 设备树、CPU 在线状态、继承的 CPU 允许列表、Linux V 状态与 VLEN。不要绕过保护来宣称真机通过。
- 退出 127 表示缺少工具，退出 2 表示用法错误。遇到其他错误请保留终端输出和日志，检查包摘要、执行权限和首个报错。SSH 登录失败时可改用离线方案。
- 只需排查普通 RV64 主机时，可在已经验证的内层工作目录运行 `HL_NUM_THREADS=1 ./x100_compare`。无可用 V 或 VLEN 小于 256 时仅运行标量版本，不能用于确认核心型号。
- QEMU、模拟的 CPU 列表和合成 CSV 都只用于功能检查。它们没有提供任何 K3 实测性能数据。

## 在自己的程序里使用标量回退

内层目录的 `x100_example.cpp` 可以独立重链。它调用 `tiramisu::runtime::select_x100_kernel(gemm_plain_scalar, gemm_plain_rvv)`，每次选择时读取当前线程可用的向量能力。两份内核需要相同的函数签名、语义和数据布局。将调用程序和公共运行库编译为 RV64GC，在已绑定的同一线程上选择并调用。该接口检查指令能力，X100 型号由板端启动脚本另行确认。

```bash
riscv64-linux-gnu-g++ -std=c++17 -O2 -march=rv64gc -mabi=lp64d -static -I. \
  x100_example.cpp gemm_plain_scalar.o gemm_plain_rvv.o -pthread -ldl -lm -o my_example
```

要从自己的生成器开始，可参考内层目录的 `stencil_generator.cpp`。同一份源码用已安装的 Tiramisu 生成主机、RV64GC 或 X100 的目标文件。它处理 39×17 的 FP32 图像并生成 37×15 的结果。构建脚本为仓库中的 `tests/riscv/installed.sh`，仅在独立的 Linux 开发环境中使用。先做交换和分块，再选择独立循环调用 `vectorize(j, target)`。多定义和带谓词的计算会保留现有调度。不要在向量化后交换循环，以免向量标记落到其他循环上。

## 在空闲板子上测量

先通过默认验收。确认板端没有其他实验在运行，将 `CPU_NUMBER` 换成上一步记录的可用编号。选用一种方式，主机模式和离线模式不要同时运行。

```sh
python3 k3.py --ssh k3-x100 --benchmark --cpu CPU_NUMBER --repeat 3
```

```bash
bash k3.sh --benchmark CPU_NUMBER
```

程序在同一颗核心上对比 3 种 FP32 GEMM，输出每次从零初始化。矩阵 A 为 M×K，B 为 K×N。

| 用例 | M | N | K | 检查重点 |
| --- | --- | --- | --- | --- |
| square | 64 | 64 | 64 | 方阵基线 |
| wide | 96 | 128 | 96 | 更宽的输出与较大工作集 |
| tail | 36 | 67 | 52 | 每行末尾 3 个元素 |

三种调度分别是连续列访问、4×4 行与归约维分块、同样分块再显式展开内层归约。LLVM 也可能自动展开。每版先校验两次，再各预热 3 次。24 轮内标量与 RVV 交替先后，每批 16 次调用，全部尺寸测量完成后把 432 个原始批次和 18 条汇总写入 `samples.csv`。

主机命令中的 `--repeat 3` 会在同一颗指定核心上依次独立运行 3 次，每次重新校验，分别取回并自动联合分析。离线命令每次运行一次。保留每个结果包。在电脑上联合分析同一构建和运行条件的多次结果。

```sh
python3 k3.py --report 第一次.tar.gz 第二次.tar.gz 第三次.tar.gz
```

报告给出每次调用的纳秒中位数、绝对中位差，以及同轮标量时间除以 RVV 时间所得比值的中位数。大于 1 表示该计划下 RVV 更快。跨次汇总对每次结果等权。若波动大或性能下降，先检查负载、频率策略、缓存和实际指令。固定规模的结果不外推到其他形状或算子。
