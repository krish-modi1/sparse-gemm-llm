`timescale 1ns / 1ps

module sigma_proxy_top #(
    parameter integer DATA_W = 16,
    parameter integer ACC_W  = 32,
    parameter integer LANES  = 128
) (
    input  wire                         clk,
    input  wire                         rst_n,
    output wire [ACC_W+$clog2(LANES)-1:0] out_sum
);
    reg  [DATA_W*LANES-1:0] in_a;
    reg  [DATA_W*LANES-1:0] in_b;
    reg  [LANES-1:0]        in_valid;
    wire [DATA_W*LANES-1:0] routed_a;
    wire [LANES-1:0]        routed_valid;
    wire [ACC_W*LANES-1:0]  lane_acc;
    integer i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in_a     <= {DATA_W*LANES{1'b0}};
            in_b     <= {DATA_W*LANES{1'b0}};
            in_valid <= {LANES{1'b0}};
        end else begin
            for (i = 0; i < LANES; i = i + 1) begin
                // Internal deterministic traffic generator without wide adders.
                in_a[(i+1)*DATA_W-1 -: DATA_W] <= {
                    in_a[(i+1)*DATA_W-2 -: (DATA_W-1)],
                    in_a[(i+1)*DATA_W-1] ^ in_valid[i]
                };
                in_b[(i+1)*DATA_W-1 -: DATA_W] <= {
                    in_b[(i+1)*DATA_W-3 -: (DATA_W-2)],
                    in_b[(i+1)*DATA_W-2] ^ in_valid[i],
                    in_b[(i+1)*DATA_W-1] ^ ~in_valid[i]
                };
                in_valid[i] <= ~in_valid[i];
            end
        end
    end

    dist_stub #(
        .DATA_W(DATA_W),
        .LANES(LANES)
    ) u_dist_stub (
        .clk(clk),
        .rst_n(rst_n),
        .in_data(in_a),
        .in_valid(in_valid),
        .out_data(routed_a),
        .out_valid(routed_valid)
    );

    pe_array #(
        .DATA_W(DATA_W),
        .ACC_W(ACC_W),
        .LANES(LANES)
    ) u_pe_array (
        .clk(clk),
        .rst_n(rst_n),
        .a_data(routed_a),
        .b_data(in_b),
        .in_valid(routed_valid),
        .lane_acc(lane_acc)
    );

    reduction_tree #(
        .ACC_W(ACC_W),
        .LANES(LANES)
    ) u_reduction_tree (
        .in_acc(lane_acc),
        .out_sum(out_sum)
    );
endmodule