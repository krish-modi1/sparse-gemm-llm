`timescale 1ns / 1ps

module dist_stub #(
    parameter integer DATA_W = 16,
    parameter integer LANES  = 8
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire [DATA_W*LANES-1:0]      in_data,
    input  wire [LANES-1:0]             in_valid,
    output reg  [DATA_W*LANES-1:0]      out_data,
    output reg  [LANES-1:0]             out_valid
);
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_data  <= {DATA_W*LANES{1'b0}};
            out_valid <= {LANES{1'b0}};
        end else begin
            // Simple odd-even permutation to emulate lightweight routing.
            for (i = 0; i < LANES; i = i + 1) begin
                if (i[0] == 1'b0) begin
                    out_data[(i+1)*DATA_W-1 -: DATA_W] <= in_data[((i+1) % LANES + 1)*DATA_W-1 -: DATA_W];
                    out_valid[i] <= in_valid[(i+1) % LANES];
                end else begin
                    out_data[(i+1)*DATA_W-1 -: DATA_W] <= in_data[(i+1)*DATA_W-1 -: DATA_W];
                    out_valid[i] <= in_valid[i];
                end
            end
        end
    end
endmodule
