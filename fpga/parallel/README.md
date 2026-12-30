# 正式配置

- 控制台使用 [fast](fast) 的 V4 时序 RTL 与 [六个常驻 XSim 实例](../../hmi/xsim_pool.py)。启动时核对 [10 个权重文件摘要](v4.sha256)。
- [tb_server.sv](tb_server.sv) 为上位机逐件读取当前像素。[server.tcl](server.tcl) 在相邻请求之间等待。实例拥有独立工作目录，按槽位区分。
- [line_fast.xpr](../vivado/parallel_fast/line_fast.xpr) 用于在 Vivado 中查看电路和单独跑单帧 Testbench。示例帧与工作台随机来料独立。
- tiny、原版流水线独立仿真、CUDA 合批与其他实例数已弃用于生产演示，保留复现实验。请保留共享的 fpga_plc_bridge.v、sorting_pl.sv 和 stream.xdc。

[返回项目说明](../../README.md) · [验收记录](../../docs/multi/Vivado并行验收.md)
