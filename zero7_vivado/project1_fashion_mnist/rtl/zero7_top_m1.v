// =============================================================================
// Module: zero7_top_m1.v
// Target: Spartan-7 ZERO7 (xc7s25csga225-1)
// Description:
//   Spartan-7 ZERO7 top-level wrapper for Project 1 (Fashion-MNIST 2-Layer CNN).
//   - 20 MHz on-board clock (clk, B13)
//   - Trigger inference via on-board button (btn, R4) OR Raspberry Pi GPIO27
//     (rp_gpio27, A4, driven by raspi-zer07_button.py), plus auto-run at boot.
//   - Cycles through 10 pre-loaded Fashion-MNIST test images (de10_images_10.mem)
//     on each trigger pulse.
//   - Outputs status on ZERO7 LEDs (led_rgb, led_left, led_right), PMOD J1, and
//     rp_gpio17.
// =============================================================================
`timescale 1ns / 1ps

module zero7_top_m1 (
    input  wire clk,        // 20 MHz (B13)
    input  wire btn,        // On-board button (R4)
    input  wire rp_gpio27,  // Raspberry Pi GPIO 27 trigger (A4)
    output wire rp_gpio17,  // Done status to Raspberry Pi GPIO 17 (A3)
    output wire led_rgb,    // Activity / LSB of predicted_class (N1)
    output wire led_left,   // Inference done latched (R3)
    output wire led_right,  // 1 Hz heartbeat (R2)
    output wire pmod1_1,    // predicted_class[0] (D15)
    output wire pmod1_2,    // predicted_class[1] (E15)
    output wire pmod1_3,    // predicted_class[2] (F15)
    output wire pmod1_4,    // predicted_class[3] (G15)
    output wire pmod1_5,    // done_latched       (E13)
    output wire pmod1_6,    // img_idx[0]         (E14)
    output wire pmod1_7,    // img_idx[1]         (F14)
    output wire pmod1_8     // img_idx[2]         (G14)
);

    // -------------------------------------------------------------------------
    // Power-on reset (16 cycles @ 20 MHz)
    // -------------------------------------------------------------------------
    reg [3:0] por_cnt = 4'd0;
    reg       rst     = 1'b1;

    always @(posedge clk) begin
        if (por_cnt != 4'd15) begin
            por_cnt <= por_cnt + 4'd1;
            rst     <= 1'b1;
        end else begin
            rst     <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // 1 Hz heartbeat (20 MHz / 10,000,000)
    // -------------------------------------------------------------------------
    reg [23:0] hb_cnt = 24'd0;
    reg        hb_led = 1'b0;

    always @(posedge clk) begin
        if (hb_cnt == 24'd9_999_999) begin
            hb_cnt <= 24'd0;
            hb_led <= ~hb_led;
        end else begin
            hb_cnt <= hb_cnt + 24'd1;
        end
    end

    // -------------------------------------------------------------------------
    // 2-FF input synchronizers & debounce for btn and rp_gpio27
    // -------------------------------------------------------------------------
    reg [2:0] btn_sync = 3'b000;
    reg [2:0] rp_sync  = 3'b000;
    reg [18:0] db_cnt  = 19'd0;
    reg        trig_prev = 1'b0;
    wire       trig_raw  = btn_sync[2] | rp_sync[2];
    reg        trig_clean = 1'b0;

    always @(posedge clk) begin
        btn_sync <= {btn_sync[1:0], btn};
        rp_sync  <= {rp_sync[1:0], rp_gpio27};

        if (trig_raw == trig_clean) begin
            db_cnt <= 19'd0;
        end else if (db_cnt == 19'd400_000) begin // ~20 ms @ 20 MHz
            trig_clean <= trig_raw;
            db_cnt     <= 19'd0;
        end else begin
            db_cnt <= db_cnt + 19'd1;
        end

        trig_prev <= trig_clean;
    end

    wire trig_pulse = trig_clean & ~trig_prev;

    // -------------------------------------------------------------------------
    // 10-image ROM (10 x 1024 bytes = 10,240 bytes)
    // -------------------------------------------------------------------------
    (* rom_style = "block" *) reg [7:0] board_img_rom [0:10239];
    initial $readmemh("de10_images_10.mem", board_img_rom);

    // -------------------------------------------------------------------------
    // CNN Accelerator Instance (Method 1 - Fashion-MNIST)
    // -------------------------------------------------------------------------
    reg        cnn_start = 1'b0;
    wire       cnn_done;
    wire [3:0] cnn_pred_class;
    reg        ext_img_wr_en = 1'b0;
    reg  [9:0] ext_img_wr_addr = 10'd0;
    reg  [7:0] ext_img_wr_data = 8'd0;
    wire [79:0] dbg_fc_scores_flat;

    cnn_top #(
        .CONV1_W_MEM_FILE  ("conv1_weights.mem"),
        .CONV1_B_MEM_FILE  ("conv1_bias.mem"),
        .CONV2_W_MEM_FILE  ("conv2_weights.mem"),
        .CONV2_B_MEM_FILE  ("conv2_bias.mem"),
        .FC_W_MEM_FILE     ("fc_weights.mem"),
        .FC_B_MEM_FILE     ("fc_bias.mem"),
        .QPARAMS_MEM_FILE  ("quantization_params.mem"),
        .TEST_IMG_MEM_FILE ("test_image.mem")
    ) u_cnn (
        .clk                (clk),
        .rst                (rst),
        .start              (cnn_start),
        .done               (cnn_done),
        .predicted_class    (cnn_pred_class),
        .ext_img_wr_en      (ext_img_wr_en),
        .ext_img_wr_addr    (ext_img_wr_addr),
        .ext_img_wr_data    (ext_img_wr_data),
        .dbg_fc_scores_flat (dbg_fc_scores_flat)
    );

    // -------------------------------------------------------------------------
    // Image Loader & Inference Controller
    // -------------------------------------------------------------------------
    localparam [2:0]
        ST_BOOT_WAIT = 3'd0,
        ST_LOAD_IMG  = 3'd1,
        ST_START_CNN = 3'd2,
        ST_RUN_CNN   = 3'd3,
        ST_IDLE      = 3'd4;

    reg [2:0]  st = ST_BOOT_WAIT;
    reg [3:0]  img_idx = 4'd0;
    reg [9:0]  load_cnt = 10'd0;
    reg [13:0] rom_addr = 14'd0;
    reg [7:0]  rom_q    = 8'd0;
    reg [1:0]  load_phase = 2'd0;
    reg        done_latched = 1'b0;
    reg [3:0]  pred_latched = 4'd0;

    always @(posedge clk) begin
        rom_q <= board_img_rom[rom_addr];
    end

    always @(posedge clk) begin
        if (rst) begin
            st            <= ST_BOOT_WAIT;
            cnn_start     <= 1'b0;
            ext_img_wr_en <= 1'b0;
            img_idx       <= 4'd0;
            load_cnt      <= 10'd0;
            rom_addr      <= 14'd0;
            load_phase    <= 2'd0;
            done_latched  <= 1'b0;
            pred_latched  <= 4'd0;
        end else begin
            cnn_start     <= 1'b0;
            ext_img_wr_en <= 1'b0;

            case (st)
                ST_BOOT_WAIT: begin
                    load_cnt   <= 10'd0;
                    rom_addr   <= 14'd0;
                    load_phase <= 2'd0;
                    st         <= ST_LOAD_IMG;
                end

                ST_LOAD_IMG: begin
                    case (load_phase)
                        2'd0: begin
                            // Cycle 0: latch ROM read address (img_idx * 1024 + load_cnt)
                            rom_addr   <= {img_idx, load_cnt};
                            load_phase <= 2'd1;
                        end
                        2'd1: begin
                            // Cycle 1: wait for synchronous BRAM read into rom_q
                            load_phase <= 2'd2;
                        end
                        default: begin
                            // Cycle 2: write rom_q into cnn_top img_ram
                            ext_img_wr_en   <= 1'b1;
                            ext_img_wr_addr <= load_cnt;
                            ext_img_wr_data <= rom_q;
                            load_phase      <= 2'd0;
                            if (load_cnt == 10'd1023) begin
                                st <= ST_START_CNN;
                            end else begin
                                load_cnt <= load_cnt + 10'd1;
                            end
                        end
                    endcase
                end

                ST_START_CNN: begin
                    cnn_start <= 1'b1;
                    st        <= ST_RUN_CNN;
                end

                ST_RUN_CNN: begin
                    if (cnn_done) begin
                        done_latched <= 1'b1;
                        pred_latched <= cnn_pred_class;
                        st           <= ST_IDLE;
                    end
                end

                ST_IDLE: begin
                    if (trig_pulse) begin
                        done_latched <= 1'b0;
                        img_idx      <= (img_idx == 4'd9) ? 4'd0 : (img_idx + 4'd1);
                        load_cnt     <= 10'd0;
                        load_phase   <= 2'd0;
                        st           <= ST_LOAD_IMG;
                    end
                end

                default: st <= ST_IDLE;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // ZERO7 LED, PMOD J1, and Raspberry Pi Outputs
    // -------------------------------------------------------------------------
    assign led_left  = done_latched;
    assign led_right = hb_led;
    assign led_rgb   = (st == ST_RUN_CNN) ? hb_led : pred_latched[0];
    assign rp_gpio17 = done_latched;

    assign pmod1_1 = pred_latched[0];
    assign pmod1_2 = pred_latched[1];
    assign pmod1_3 = pred_latched[2];
    assign pmod1_4 = pred_latched[3];
    assign pmod1_5 = done_latched;
    assign pmod1_6 = img_idx[0];
    assign pmod1_7 = img_idx[1];
    assign pmod1_8 = img_idx[2];

endmodule
