`timescale 1ns / 1ps

module pe_array #(
    parameter integer DATA_W = 16,
    parameter integer ACC_W  = 32,
    parameter integer LANES  = 8
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire [DATA_W*LANES-1:0]      a_data,
    input  wire [DATA_W*LANES-1:0]      b_data,
    input  wire [LANES-1:0]             in_valid,
    output reg  [ACC_W*LANES-1:0]       lane_acc
);
    integer i;
    reg signed [DATA_W-1:0] a_i;
    reg signed [DATA_W-1:0] b_i;
    reg signed [ACC_W-1:0]  mul_i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lane_acc <= {ACC_W*LANES{1'b0}};
        end else begin
            for (i = 0; i < LANES; i = i + 1) begin
                a_i = a_data[(i+1)*DATA_W-1 -: DATA_W];
                b_i = b_data[(i+1)*DATA_W-1 -: DATA_W];
                mul_i = a_i * b_i;
                if (in_valid[i]) begin
                    lane_acc[(i+1)*ACC_W-1 -: ACC_W] <= lane_acc[(i+1)*ACC_W-1 -: ACC_W] + mul_i;
                end
            end
        end
    end
endmodule
