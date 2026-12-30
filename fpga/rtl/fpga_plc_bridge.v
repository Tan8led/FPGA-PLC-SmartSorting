// ============================================================================
// Module: fpga_plc_bridge
// Author: Original FPGA-to-PLC Industrial Interface Wrapper
// Target: Xilinx Zynq-7000 / Artix-7 PL -> Siemens S7-200 SMART CPU ST20
// Description:
//   1. Streams 5 signed 32-bit class logits from CNN NPU FC layer
//   2. Tracks Top-1 and Top-2 scores in real-time hardware comparators
//   3. Enforces hardware confidence rejection: if (Top1 - Top2) < MARGIN_TH,
//      overrides output to Reject Lane (3'd4 -> PLC Q0.5) & sets low_conf_reject
//   4. Stretches plc_valid pulse (HOLD_CYCLES) so ms-scale PLC scan cycle
//      reliably samples us-scale FPGA classification results
//   5. Generates continuous plc_heartbeat square wave for PLC T38/T39 watchdog
// ============================================================================
`timescale 1ns / 1ps

module fpga_plc_bridge #(
    parameter integer NUM_CLASSES   = 5,
    parameter integer REJECT_CLASS  = 4,
    parameter signed [31:0] MARGIN_TH = 32'sd11500,
    parameter integer HOLD_CYCLES   = 8_000_000, // 160 ms at 50 MHz
    parameter integer GAP_CYCLES   = 5_000_000,  // 100 ms low at 50 MHz
    parameter integer PURGE_UNIT   = 10_000_000, // 200 ms at 50 MHz
    parameter integer HB_HALF_PER   = 25_000_000 // 1 Hz at 50 MHz
)(
    input  wire               clk,
    input  wire               rst_n,

    // Interface from CNN NPU core (compatible with M-CNN-NPU npu_top.sv)
    input  wire               npu_start,
    input  wire               npu_done,
    input  wire               core_busy,
    input  wire               flush_req,    // simulated PLC Q0.7, synchronous to clk
    output wire               core_start,   // sole launch pulse for core and ranker
    output wire               input_ready,
    input  wire               score_we,
    input  wire [2:0]         score_index,
    input  wire signed [31:0] score_value,

    // Optional fault injection for testing PLC watchdog
    input  wire               hb_enable,

    // Industrial 24V-isolated DI interface to Siemens S7-200 SMART CPU ST20
    output reg  [2:0]         plc_class_code,  // -> I0.5 (B0), I0.6 (B1), I0.7 (B2)
    output reg                plc_valid,       // -> I1.0 (Stretched rising-edge pulse)
    output reg                plc_heartbeat,   // -> I1.1 (Watchdog square wave)

    // Diagnostic outputs for PySide6 Host / ILA waveform inspection
    output reg  [2:0]         raw_top1_class,
    output reg  signed [31:0] top1_score,
    output reg  signed [31:0] top2_score,
    output reg  signed [31:0] margin_score,
    output reg                low_conf_reject,
    output reg                decision_ready
);

    localparam signed [31:0] MIN_INT32 = 32'sh80000000;

    reg [2:0]         cur_top1_idx;
    reg signed [31:0] cur_top1_val;
    reg signed [31:0] cur_top2_val;
    // One frame at 50 MHz: data setup 40 ms, VALID 160 ms, low 100 ms,
    // inverted data VALID 160 ms and low 100 ms. Change bus midway through low.
    localparam integer SETUP = GAP_CYCLES*2/5;
    localparam integer FALL1 = SETUP + HOLD_CYCLES;
    localparam integer RISE2 = FALL1 + GAP_CYCLES;
    localparam integer FALL2 = RISE2 + HOLD_CYCLES;
    localparam integer END_TX = FALL2 + GAP_CYCLES;
    reg [31:0] tx_age;
    reg transmitting;
    reg [2:0] saved_lane;
    reg [31:0]        hb_cnt;

    wire signed [31:0] cur_margin;
    wire               is_low_conf;
    wire [2:0]         final_lane;

    assign cur_margin  = cur_top1_val - cur_top2_val;
    assign is_low_conf = (cur_top1_idx != REJECT_CLASS[2:0]) && (cur_margin < MARGIN_TH);
    assign final_lane  = is_low_conf ? REJECT_CLASS[2:0] : cur_top1_idx;

    // 1. Heartbeat square-wave generator for PLC dual-state watchdog (T38/T39)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            hb_cnt        <= 32'd0;
            plc_heartbeat <= 1'b0;
        end else if (!hb_enable) begin
            // Freeze heartbeat to simulate FPGA offline fault
            hb_cnt <= 32'd0;
        end else if (hb_cnt >= HB_HALF_PER - 1) begin
            hb_cnt        <= 32'd0;
            plc_heartbeat <= ~plc_heartbeat;
        end else begin
            hb_cnt <= hb_cnt + 32'd1;
        end
    end

    // Requests are rising edges. A rejected edge cannot launch later if held.
    reg prev_start, in_flight, purging;
    reg [31:0] purge_cnt;
    assign input_ready = rst_n && !flush_req && !purging && !core_busy &&
                         !in_flight && !npu_done && !plc_valid && !transmitting;
    assign core_start = input_ready && npu_start && !prev_start;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prev_start <= 0;
            in_flight <= 0;
            purging <= 0;
            tx_age <= 0;
            purge_cnt <= 0;
            cur_top1_idx <= 0;
            cur_top1_val <= MIN_INT32;
            cur_top2_val <= MIN_INT32;
            plc_class_code <= REJECT_CLASS[2:0];
            plc_valid <= 0;
            transmitting <= 0;
            saved_lane <= 0;
            raw_top1_class <= 0;
            top1_score <= 0;
            top2_score <= 0;
            margin_score <= 0;
            low_conf_reject <= 0;
            decision_ready <= 0;
        end else begin
            prev_start <= npu_start;
            decision_ready <= 0;
            if (flush_req) begin
                // Discard the in-flight result. Wait for the producer to drain.
                in_flight <= 0;
                plc_valid <= 0;
                transmitting <= 0;
                saved_lane <= 0;
                tx_age <= 0;
                purging <= 1;
                plc_class_code <= 3'b110;
                if (core_busy || npu_done || npu_start) begin
                    purge_cnt <= 0;
                end else begin
                    // Repeat the response to recover even if an input was stuck.
                    if (purge_cnt >= PURGE_UNIT) plc_class_code <= 3'b111;
                    if (purge_cnt >= 10*PURGE_UNIT-1) purge_cnt <= 0;
                    else purge_cnt <= purge_cnt + 1;
                end
            end else if (purging) begin
                purging <= 0;
                purge_cnt <= 0;
                plc_class_code <= REJECT_CLASS[2:0];
            end else if (core_start) begin
                in_flight <= 1;
                cur_top1_idx <= 0;
                cur_top1_val <= MIN_INT32;
                cur_top2_val <= MIN_INT32;
            end else if (in_flight) begin
                // Both cores assert done strictly after the last score.
                if (score_we && score_index < NUM_CLASSES) begin
                    if (score_value > cur_top1_val) begin
                        cur_top2_val <= cur_top1_val;
                        cur_top1_val <= score_value;
                        cur_top1_idx <= score_index;
                    end else if (score_value > cur_top2_val) begin
                        cur_top2_val <= score_value;
                    end
                end
                if (npu_done) begin
                    in_flight <= 0;
                    raw_top1_class <= cur_top1_idx;
                    top1_score <= cur_top1_val;
                    top2_score <= cur_top2_val;
                    margin_score <= cur_margin;
                    low_conf_reject <= is_low_conf;
                    plc_class_code <= final_lane;
                    saved_lane <= final_lane;
                    tx_age <= 0;
                    transmitting <= 1;
                end
            end else if (transmitting) begin
                tx_age <= tx_age + 1;
                if (tx_age == SETUP-1) begin
                    plc_valid <= 1;
                    decision_ready <= 1; // first data strobe, once per frame
                end
                if (tx_age == FALL1-1 || tx_age == FALL2-1) plc_valid <= 0;
                if (tx_age == FALL1+GAP_CYCLES/2-1) plc_class_code <= ~saved_lane;
                if (tx_age == RISE2-1) plc_valid <= 1;
                if (tx_age == FALL2+GAP_CYCLES/2-1) plc_class_code <= saved_lane;
                if (tx_age == END_TX-1) transmitting <= 0;
            end
        end
    end
endmodule
