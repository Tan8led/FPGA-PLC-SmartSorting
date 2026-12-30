// ============================================================================
// Testbench: tb_fpga_sorting_system
// Description:
//   End-to-end self-checking RTL verification of npu_fc_5cls + fpga_plc_bridge
//   across all 6 real V4 INT8 golden test samples (5 classes + 1 real ambiguous
//   low-confidence image that triggers hardware confidence rejection -> Lane 5),
//   followed by an FPGA heartbeat freeze fault-injection window.
// ============================================================================
`timescale 1ns / 1ps

module tb_fpga_sorting_system;

    localparam integer FEATURES = 576;
    localparam integer NUM_CASES = 6;
    localparam signed [31:0] MARGIN_TH = 32'sd11500;

    reg               clk;
    reg               rst_n;
    reg               npu_start;
    reg               hb_enable;

    wire              feat_re;
    wire [9:0]        feat_addr;
    reg  signed [7:0] feat_data;

    wire [2:0]        plc_class_code;
    wire              plc_valid;
    wire              plc_heartbeat;
    wire              npu_busy;
    wire              npu_done;
    wire              score_we;
    wire [2:0]        score_index;
    wire signed [31:0] score_value;
    wire [2:0]        raw_top1_class;
    wire signed [31:0] margin_score;
    wire              low_conf_reject;
    wire              decision_ready, input_ready;

    // 50 MHz clock (20 ns period)
    initial clk = 1'b0;
    always #10 clk = ~clk;

    // Feature memory storing 6 cases x 576 INT8 Conv4 features
    reg [7:0] all_feats [0:NUM_CASES*FEATURES-1];
    reg [2:0] cur_case;

    // Expected golden reference loaded from Python pure-integer model
    reg [31:0] exp_scores [0:NUM_CASES*5-1];
    reg [7:0]  exp_plc    [0:NUM_CASES-1];
    reg [7:0]  exp_rej    [0:NUM_CASES-1];

    // Synchronous BRAM read model (1-cycle read latency)
    always @(posedge clk) begin
        if (feat_re) begin
            feat_data <= all_feats[cur_case * FEATURES + feat_addr];
        end
    end

    fpga_sorting_top #(
        .FEATURES     (FEATURES),
        .NUM_CLASSES  (5),
        .REJECT_CLASS (4),
        .MARGIN_TH    (MARGIN_TH),
        .HOLD_CYCLES  (16),
        .GAP_CYCLES   (10),
        .HB_HALF_PER  (50),
        .WEIGHT_FILE  ("D:/FPGA_PLC_SmartSorting/model/cnn5_int8/mem/fc_weights.mem"),
        .BIAS_FILE    ("D:/FPGA_PLC_SmartSorting/model/cnn5_int8/mem/fc_bias.mem")
    ) uut (
        .clk             (clk),
        .rst_n           (rst_n),
        .npu_start       (npu_start),
        .flush_req       (1'b0),
        .hb_enable       (hb_enable),
        .feat_re         (feat_re),
        .feat_addr       (feat_addr),
        .feat_data       (feat_data),
        .plc_class_code  (plc_class_code),
        .plc_valid       (plc_valid),
        .plc_heartbeat   (plc_heartbeat),
        .npu_busy        (npu_busy),
        .npu_done        (npu_done),
        .score_we        (score_we),
        .score_index     (score_index),
        .score_value     (score_value),
        .raw_top1_class  (raw_top1_class),
        .margin_score    (margin_score),
        .low_conf_reject (low_conf_reject),
        .input_ready     (input_ready),
        .decision_ready  (decision_ready)
    );

    initial #2_000_000 $fatal(1, "FC simulation timed out");
    reg hb_before;
    integer c, s_idx, errors;
    reg signed [31:0] got_scores [0:4];
    reg signed [31:0] exp_s;

    always @(posedge clk) begin
        if (score_we) begin
            got_scores[score_index] <= score_value;
        end
    end

    initial begin
        $dumpfile("D:/FPGA_PLC_SmartSorting/fpga/sim/fpga_sorting_sim.vcd");
        $dumpvars(0, tb_fpga_sorting_system);

        $readmemh("D:/FPGA_PLC_SmartSorting/fpga/sim/golden_conv4_feats.mem", all_feats);
        $readmemh("D:/FPGA_PLC_SmartSorting/fpga/sim/golden_exp_scores.mem", exp_scores);
        $readmemh("D:/FPGA_PLC_SmartSorting/fpga/sim/golden_exp_plc.mem", exp_plc);
        $readmemh("D:/FPGA_PLC_SmartSorting/fpga/sim/golden_exp_rej.mem", exp_rej);

        rst_n     = 1'b0;
        npu_start = 1'b0;
        hb_enable = 1'b1;
        cur_case  = 3'd0;
        feat_data = 8'sd0;
        errors    = 0;

        repeat (5) @(negedge clk);
        rst_n = 1'b1;
        repeat (5) @(negedge clk);

        for (c = 0; c < NUM_CASES; c = c + 1) begin
            cur_case = c[2:0];
            @(negedge clk);
            npu_start = 1'b1;
            @(negedge clk);
            npu_start = 1'b0;

            // Wait for hardware decision_ready
            @(posedge decision_ready);
            @(posedge clk);

            // Check all 5 INT32 logits bit-exact
            for (s_idx = 0; s_idx < 5; s_idx = s_idx + 1) begin
                exp_s = $signed(exp_scores[c * 5 + s_idx]);
                if (got_scores[s_idx] !== exp_s) begin
                    $display("[FAIL] Case %0d score[%0d]: got=%0d exp=%0d", c, s_idx, got_scores[s_idx], exp_s);
                    errors = errors + 1;
                end
            end

            if (plc_valid !== 1'b1 || plc_class_code !== exp_plc[c][2:0] || low_conf_reject !== exp_rej[c][0]) begin
                $display("[FAIL] Case %0d decision: got_code=%0d(rej=%0b) exp_code=%0d(rej=%0b)",
                         c, plc_class_code, low_conf_reject, exp_plc[c][2:0], exp_rej[c][0]);
                errors = errors + 1;
            end else begin
                $display("[PASS] Case %0d | raw_top1=%0d | margin=%0d | plc_code=%0d | low_conf_reject=%0b | plc_valid=%0b",
                         c, raw_top1_class, margin_score, plc_class_code, low_conf_reject, plc_valid);
            end

            // Sampling outputs from the preceding clock avoids races with registered outputs.
            repeat(16) begin
                if (!plc_valid || plc_class_code !== exp_plc[c][2:0]) $fatal(1,"data");
                @(posedge clk);
            end
            repeat(10) begin
                if (plc_valid || input_ready) $fatal(1,"gap");
                @(posedge clk);
            end
            $display("Inverse %0d = %0d",c,plc_class_code);
            repeat(16) begin
                if (!plc_valid || decision_ready || plc_class_code !== (~exp_plc[c][2:0])) $fatal(1,"inverse");
                @(posedge clk);
            end
            repeat(10) begin
                if (plc_valid || input_ready) $fatal(1,"tail");
                @(posedge clk);
            end
            if (!input_ready || plc_class_code !== exp_plc[c][2:0]) $fatal(1,"idle");
        end

        // Fault injection: freeze FPGA heartbeat to demonstrate watchdog detection window
        $display("[INFO] Injecting FPGA heartbeat freeze fault for PLC T38/T39 watchdog test...");
        @(negedge clk);
        hb_before = plc_heartbeat;
        hb_enable = 1'b0;
        repeat (140) begin
            @(negedge clk);
            if (plc_heartbeat !== hb_before) $fatal(1, "Heartbeat did not freeze");
        end
        hb_enable = 1'b1;
        repeat (50) @(negedge clk);
        if (plc_heartbeat !== ~hb_before) $fatal(1, "Heartbeat did not resume");
        $display("[PASS] Accelerated heartbeat freeze and recovery");
        repeat (70) @(negedge clk);

        if (errors == 0) begin
            $display("============================================================");
            $display("ALL %0d CASES (%0d INT32 LOGITS + %0d PLC DECISIONS) BIT-EXACT PASS!", NUM_CASES, 5*NUM_CASES, NUM_CASES);
            $display("============================================================");
        end else begin
            $fatal(1, "SIMULATION FAILED WITH %0d ERRORS!", errors);
        end
        $finish;
    end

endmodule
