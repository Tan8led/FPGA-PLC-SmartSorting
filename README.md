# FPGA-PLC Smart Sorting · 智能工厂双仓物流、六实例视觉分拣与六台 ST20 联合仿真

> **运行演示视频（Demo Video）**：本项目已内置最新版 **Light Studio** 完整联合仿真演示视频（70 秒，`1600×900 · 25 fps`，真实 6 路 Vivado XSim 并行推理 + 6 台西门子 S7-200 SMART ST20 协同运行，含双车进场、双仓 40+40 存取、5 台 AGV 避让、五工位分拣与 **Vision & trace** 追溯展示）。
> - **查看演示视频文件**：[docs/studio/studio_demo.mp4](docs/studio/studio_demo.mp4)
> - **直接播放 / 下载 MP4**：[下载或打开 studio_demo.mp4（7.73 MB）](https://github.com/Tan8led/FPGA-PLC-SmartSorting/raw/main/docs/studio/studio_demo.mp4)

[![点击查看智能工厂完整运行演示视频（studio_demo.mp4）](docs/studio/studio_demo_preview.jpg)](docs/studio/studio_demo.mp4)

基于 **Xilinx Vivado 2018.3 XSim (Zynq-7000 INT8 CNN RTL)**、**六台 Siemens S7-200 SMART (CPU ST20) AWL 软扫描控制器** 与 **PySide6 桌面控制台** 的智能工厂视觉分拣与双仓物流联合仿真系统。

> 本仓库除内置完整运行演示视频 [docs/studio/studio_demo.mp4](docs/studio/studio_demo.mp4) 外，仅保留项目完整运行、仿真、PLC/FPGA 工程打开与模型复现所需的核心文件（不含冗余过程截图与原始大体积抓取素材）。953 张测试/演示图片已做精度保持压缩（148.89 MB → 11.27 MB），经校验在全部 937 张基准样本上 **Top-1 与工位决策保持 937/937（100%）完全一致**（Top-1 准确率 814/937）。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| [docs/studio/](docs/studio/) | 最新版 Light Studio 完整运行演示视频（[studio_demo.mp4](docs/studio/studio_demo.mp4)）与预览图 |
| [hmi/](hmi/) | PySide6 工厂控制台（`vivado_line.py`、`twin_hmi.py`、`studio.py`）、6 路 XSim 进程池（`xsim_pool.py`）、ST20 AWL 解释器（`plc_st20_engine.py`）与双仓物流模型（`twin.py`） |
| [fpga/](fpga/) | V4 INT8 CNN 与 PLC 桥接 RTL（`fpga/parallel/`、`fpga/rtl/`）、Testbench（`fpga/tb/`）及 Vivado 2018.3 工程（`fpga/vivado/parallel_fast/line_fast.xpr`） |
| [plc/](plc/) | 6 台 ST20 PLC 的 AWL 源码、符号表与 STEP 7-MicroWIN SMART 工程（[plc/twin/](plc/twin/)），含 I/O 分配说明 [IO_Assignment_ST20.md](plc/IO_Assignment_ST20.md) |
| [model/](model/) | 已量化部署的 INT8 五分类模型权重、划分索引与黄金测试向量（[model/cnn5_int8/](model/cnn5_int8/)、[model/cnn5_tiny/](model/cnn5_tiny/)） |
| [dataset/](dataset/) | 953 张压缩测试/演示图（`splits_10cls/test/`）、814 张演示清单（[dataset/production/images.txt](dataset/production/images.txt)）及 `56×56 RGB565` 全量训练缓存（`cached_56x56_rgb565.npz`） |
| [scripts/](scripts/) | PLC AWL 生成脚本（`build_line.py`、`build_factory.py`）、INT8 CNN 训练脚本（`train_fpga_cnn5.py`）及验证/基准脚本 |
| [tests/](tests/) | 控制器联锁、产线分拣、双仓调度、视觉通道与 HMI 回归单元测试 |

## 环境要求

- **操作系统**：Windows 10 / 11
- **Python**：3.10+，安装运行依赖：
  ```bash
  pip install -r requirements.txt
  ```
- **Xilinx Vivado 2018.3**：用于后台 6 实例 XSim RTL 仿真（默认路径 `E:\Vivado\2018.3\bin`，若安装到其他路径，运行前设置环境变量 `VIVADO_BIN`，例如 `set VIVADO_BIN=C:\Xilinx\Vivado\2018.3\bin`）
- **STEP 7-MicroWIN SMART V2.8**（可选）：仅打开 `plc/twin/cell1.smart` ~ `cell6.smart` 离线梯形图工程时需要

## 快速启动

1. **启动双仓智能工厂与 6 路 Vivado XSim 并行分拣控制台**
   双击 [Start Smart Factory.bat](Start%20Smart%20Factory.bat)（或 [启动Vivado并行分拣.bat](启动Vivado并行分拣.bat)），或命令行运行：
   ```bash
   cd hmi
   python -B -X utf8 vivado_line.py --workers 6 --profile fast
   ```
   控制台会自动启动 6 个 XSim 进程，无需手动打开 Vivado GUI。等心跳稳定后点击 **Start** 即可观察双车进场、双仓 80 货位、两台堆垛机、5 台 AGV、六路视觉分拣、五工位与双发货口联合运行（按 `F11` 全屏）。

2. **打开 FPGA / PLC 工程**
   - FPGA（Vivado 2018.3）：双击 [Open Vivado.bat](Open%20Vivado.bat)（对应 [fpga/vivado/parallel_fast/line_fast.xpr](fpga/vivado/parallel_fast/line_fast.xpr)）
   - 6 台 ST20 梯形图工程：双击 `Open PLC1 Sorting.bat` ~ `Open PLC6 Feeder.bat`

3. **演示连续复检质量联锁（E12 / M17.0）**
   在停机、空线、自动模式下进入 **Tools → PLC & bus**，勾选「连续复检联锁」后再按 **Start**。连续 3 件确认进入 S5（异物或低分差复检）时，`M17.0` 锁住入口并排空已入线物料，全部气缸回位后触发 E12；在 **Tools → History & export → Parts** 查看追溯记录，确认后点击 **Clear line / Reset bins** 并重新启动。

## 运行测试与重新生成 PLC 程序

```bash
# 运行 Python 单元测试（不依赖 Vivado GUI）
python -B -X utf8 -m unittest discover -s tests -v

# 重新生成单线与六台双仓 PLC 的 AWL 和符号表
python -B -X utf8 scripts/build_line.py
python -B -X utf8 scripts/build_factory.py --twin
```

## 说明

- 模拟相机从 814 张演示清单（[dataset/production/images.txt](dataset/production/images.txt)）随机抽图并逐件执行完整 V4 INT8 RTL；准确率评估基准为 `splits_10cls/test` 中 937 张五分类测试样本（[docs/multi/validation/parallel/xsim6_937.csv](docs/multi/validation/parallel/xsim6_937.csv)，Top-1 为 814/937）。
- 若需重新训练五分类 INT8 模型，安装 PyTorch 后可直接基于仓库内置的 `dataset/splits_10cls/cached_56x56_rgb565.npz` 运行 `python -X utf8 scripts/train_fpga_cnn5.py`。
