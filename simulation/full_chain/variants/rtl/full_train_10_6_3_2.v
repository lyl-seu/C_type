`timescale 1ns/1ps  // 仿真时间单位为纳秒，分辨率为皮秒。

module full_train_10_6_3_2 (  // 模块用于 C 版 10-6-3-2 网络的固定尺寸入口。
    input wire clk,  // 全网共用时钟。
    input wire reset,  // 高电平同步清除在途操作，训练中断后应重装参数。
    input wire load,  // 全部操作完成后才能进行整字装载。
    input wire [15:0] address,  // 各层权重和偏置按顺序从零开始编号。
    input wire signed [8:0] load_word,  // 权重及偏置的有符号初始值。
    input wire start,  // 就绪时在当前上升沿提交一张样本。
    input wire train,  // 随样本保存本次是否需要更新。
    input wire [89:0] sample,  // 十个九位输入，低地址特征置于低位。
    input wire [1:0] target,  // 两种类别使用独热标签。
    output wire [17:0] scores,  // 每个分数为九位，完成脉冲期间有效。
    output wire ready,  // 仅表示可以接收样本，写回尾段也可能就绪。
    output wire done  // 按接收顺序逐样本指示训练或预测完成。
);  // 顶层接口定义完毕。

    // 固定本网络的有效层数与输出宽度。
    c_train10 #(.H(6), .M(3), .O(2)) core (  // 生成 10-6-3-2 实际训练电路。
        .clk(clk), .reset(reset), .load(load), .address(address), .load_word(load_word),  // 分发时钟和参数装载请求。
        .start(start), .train(train), .sample(sample), .target(target),  // 仅在上升沿握手时锁定本张样本及标签。
        .scores(scores), .ready(ready), .done(done)  // 分开返回接收许可、分数和完成通知。
    );  // 结束本网络的训练核心连接。
endmodule  // 结束 10-6-3-2 全链路训练模块。
