// ============================================================================
// Module: fpga_sorting_top
// Description:
//   Top-level integration connecting 5-class parallel FC inference head
//   (npu_fc_5cls) with the industrial FPGA-to-PLC interface bridge
//   (fpga_plc_bridge) targeting Siemens S7-200 SMART CPU ST20.
// ============================================================================
`timescale 1ns / 1ps

module fpga_sorting_top #(
    parameter integer FEATURES      = 576,
    parameter integer NUM_CLASSES   = 5,
    parameter integer REJECT_CLASS  = 4,
    parameter signed [31:0] MARGIN_TH = 32'sd11500,
    parameter integer HOLD_CYCLES   = 8_000_000, // 160 ms @ 50 MHz
    parameter integer GAP_CYCLES   = 5_000_000,
    parameter integer PURGE_UNIT   = 10_000_000,
    parameter integer HB_HALF_PER   = 25_000_000, // 1 Hz @ 50 MHz
    parameter         WEIGHT_FILE   = "fc_weights.mem",
    parameter         BIAS_FILE     = "fc_bias.mem"
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               npu_start,
    input  wire               hb_enable,
    input  wire               flush_req,
    output wire               input_ready,

    // Conv4 feature buffer read interface
    output wire               feat_re,
    output wire [9:0]         feat_addr,
    input  wire signed [7:0]  feat_data,

    // Outputs wired to Siemens S7-200 SMART CPU ST20 (I0.5-I0.7, I1.0, I1.1)
    output wire [2:0]         plc_class_code,
    output wire               plc_valid,
    output wire               plc_heartbeat,

    // Diagnostic / waveform ports
    output wire               npu_busy,
    output wire               npu_done,
    output wire               score_we,
    output wire [2:0]         score_index,
    output wire signed [31:0] score_value,
    output wire [2:0]         raw_top1_class,
    output wire signed [31:0] margin_score,
    output wire               low_conf_reject,
    output wire               decision_ready
);

    wire core_start;
    npu_fc_5cls #(
        .FEATURES    (FEATURES),
        .NUM_CLASSES (NUM_CLASSES),
        .WEIGHT_FILE (WEIGHT_FILE),
        .BIAS_FILE   (BIAS_FILE)
    ) u_fc (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (core_start),
        .feat_re     (feat_re),
        .feat_addr   (feat_addr),
        .feat_data   (feat_data),
        .busy        (npu_busy),
        .done        (npu_done),
        .score_we    (score_we),
        .score_index (score_index),
        .score_value (score_value)
    );

    fpga_plc_bridge #(
        .NUM_CLASSES  (NUM_CLASSES),
        .REJECT_CLASS (REJECT_CLASS),
        .MARGIN_TH    (MARGIN_TH),
        .HOLD_CYCLES  (HOLD_CYCLES),
        .GAP_CYCLES   (GAP_CYCLES),
        .PURGE_UNIT   (PURGE_UNIT),
        .HB_HALF_PER  (HB_HALF_PER)
    ) u_bridge (
        .clk             (clk),
        .rst_n           (rst_n),
        .npu_start       (npu_start),
        .npu_done        (npu_done),
        .core_busy       (npu_busy),
        .core_start      (core_start),
        .input_ready     (input_ready),
        .flush_req       (flush_req),
        .score_we        (score_we),
        .score_index     (score_index),
        .score_value     (score_value),
        .hb_enable       (hb_enable),
        .plc_class_code  (plc_class_code),
        .plc_valid       (plc_valid),
        .plc_heartbeat   (plc_heartbeat),
        .raw_top1_class  (raw_top1_class),
        .top1_score      (),
        .top2_score      (),
        .margin_score    (margin_score),
        .low_conf_reject (low_conf_reject),
        .decision_ready  (decision_ready)
    );

endmodule
