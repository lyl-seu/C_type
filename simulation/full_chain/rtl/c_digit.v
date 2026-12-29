`timescale 1ns/1ps  // 仿真时间单位为纳秒，分辨率为皮秒。

// 以当前逼近值选取下一位。允许高位过冲，低位可沿相反方向补偿。
module c_digit #(   // 模块用于有符号数位选择器，输入以一百二十八分之一为量纲。
    parameter RELU = 0  // 前向将负值截为零，反传和权重允许负值。
)(  // 连接数位输入及正负双轨输出。
    input wire clk,  // 对已发前缀进行同步存储。
    input wire valid,  // 仅有效数位可以改变已发前缀。
    input wire [2:0] plane,  // 零对应单位位，七对应最后的小数位。
    input wire signed [15:0] estimate,  // 已舍入的近似值，尚未限幅。
    output wire pos,  // 正轨置位表示加上该位的量值。
    output wire neg  // 负轨置位表示减去该位的量值。
);  // 数位选择器端口定义完毕。
    localparam signed [15:0] FLOOR_Q = RELU ? 16'sd0 : -16'sd128;  // 按激活类型选择下限。
    wire signed [15:0] limited = estimate > 128 ? 16'sd128 : (estimate < FLOOR_Q ? FLOOR_Q : estimate);  // 将近似结果限制在可表示区间。
    reg signed [9:0] written;  // 记录已送往下一级的带符号前缀。
    wire signed [9:0] prior = plane == 0 ? 10'sd0 : written;  // 首位舍弃上一字的余量。
    wire signed [9:0] unit_q = 10'sd128 >>> plane;  // 本位所对应的整数权值。
    wire signed [10:0] diff = $signed(limited[9:0]) - prior;  // 用尚未表示的余量决定方向。
    wire signed [10:0] threshold = (unit_q + 11'sd1) >>> 1;  // 最后一位需至少一个单位才置位。
    assign pos = valid && diff >= threshold;  // 余量达到正半位时送正一。
    assign neg = valid && diff <= -threshold;  // 余量达到负半位时送负一。
    always @(posedge clk) begin  // 每个有效时钟推进一个数位。
        if (valid) begin  // 停顿期间保持已送数值。
            written <= pos ? prior + unit_q : (neg ? prior - unit_q : prior);  // 累计本次实际发出的有符号数位。
        end  // 结束前缀更新条件。
    end  // 结束数位前缀寄存过程。
endmodule  // 结束有符号数位选择器模块。
