`timescale 1ns / 1ps

module reduction_tree #(
    parameter integer ACC_W = 32,
    parameter integer LANES = 8
) (
    input  wire [ACC_W*LANES-1:0] in_acc,
    output reg  [ACC_W+$clog2(LANES)-1:0] out_sum
);
    integer i;
    reg signed [ACC_W+$clog2(LANES)-1:0] tmp;

    always @(*) begin
        tmp = {(ACC_W+5){1'b0}};
        for (i = 0; i < LANES; i = i + 1) begin
            tmp = tmp + $signed(in_acc[(i+1)*ACC_W-1 -: ACC_W]);
        end
        out_sum = tmp;
    end
endmodule
