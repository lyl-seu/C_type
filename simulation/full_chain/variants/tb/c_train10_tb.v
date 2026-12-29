`timescale 1ns/1ps  // 仿真时间单位为纳秒，分辨率为皮秒。

module c_train10_tb;  // 测试平台负责连续训练、重叠读写、冻结预测及边界误差自检。
`ifdef NET_10_6_3_2  // 测试双隐藏层和双输出配置。
    localparam H = 6, M = 3, O = 2;  // 设定两级隐藏层宽度以及输出路数。
`elsif NET_10_50_1  // 测试五十路汇合的单输出网络。
    localparam H = 50, M = 0, O = 1;  // 该网络只包含一个宽隐藏层。
`else  // 默认验证十输入三隐藏一输出网络。
    localparam H = 3, M = 0, O = 1;  // 小网络同样没有第二隐藏层。
`endif  // 结束网络尺寸选择。
    localparam FIRST = 11*H;  // 首层需要比对的权重和偏置总数。
    localparam MID = M>0 ? (H+1)*M : 1;  // 未配置中间层时保留单线观察端口。
    localparam FINAL = ((M>0 ? M : H)+1)*O;  // 输出层的矩阵和偏置大小。
    localparam COUNT = FIRST+(H+1)*M+FINAL;  // 每次检查完整网络的全部参数。
    integer tap;  // 选取首轮确实发生变化的第一层参数供波形展示。
    reg clk, reset, load, start, train;  // 由驱动过程在下降沿设置控制量。
    reg [15:0] address;  // 被初始化的参数编号。
    reg signed [8:0] load_word;  // 待装载的参数字。
    reg [89:0] sample;  // 十路输入特征字。
    reg [O-1:0] target;  // 样本对应的类别标签。
    wire [9*O-1:0] scores;  // 所有输出的实际分数。
    wire ready, done;  // 接收许可和按序完成脉冲。

    // 实例化与综合入口一致的完整训练网络。
`ifdef NET_10_6_3_2  // 从完整的固定尺寸入口驱动双隐藏层网络。
    full_train_10_6_3_2 dut (  // 例化双输出被测网络。
`elsif NET_10_50_1  // 从固定尺寸入口驱动宽隐藏层网络。
    full_train_10_50_1 dut (  // 例化五十神经元被测网络。
`else  // 选择三神经元的最小模型。
    full_train_10_3_1 dut (  // 例化三神经元被测网络。
`endif  // 结束本次仿真的被测实例选择。
        .clk(clk), .reset(reset), .load(load), .address(address), .load_word(load_word),  // 驱动时钟、复位及参数接口。
        .start(start), .train(train), .sample(sample), .target(target),  // 样本及模式必须在实际接收时有效。
        .scores(scores), .ready(ready), .done(done)  // 检查输出和两个独立握手标志。
    );  // 结束被测网络端口连接。

    integer cycle, accepted, retired, overlap, trains, checks, repeats;  // 统计真实时钟边沿和核对次数。
    integer fd, rc, op, idx, gap, j, words, count;  // 读取测试命令及参考参数总表。
    reg [8:0] expected [0:131071];  // 参考模型的整字快照，包含每次装载前后的数据。
    reg [89:0] stimulus;  // 缓存下一张待发样本。
    reg [O-1:0] label;  // 缓存下一张标签。
    reg [9*O-1:0] result;  // 当前命令期望的分数。
    integer gates;  // 本样本真实激活区间的有效标志。
    integer slot [0:127];  // 记录每次握手对应的参数快照。
    integer launch [0:127];  // 记录样本实际接收时钟。
    reg [9*O-1:0] answer [0:127];  // 传入新样本时仍保留上一张的期望结果。
    reg [O-1:0] gating [0:127];  // 每次输出的精确导数参考。
    reg is_train [0:127];  // 区分训练耗时与预测耗时。
    reg have_new;  // 本次初始化之后是否发生过首层更新。
    wire accept = dut.core.accept;  // 顶层实际握手。
    wire f1 = dut.core.f1, f2 = (M>0) && dut.core.f2, f3 = dut.core.f3;  // 各层真实前向读数窗口。
    wire score_v = dut.core.score_v;  // 输出数位有效窗口。
    wire d3 = dut.core.d3, d2 = (M>0) && dut.core.d2, d1 = dut.core.d1;  // 各段反传或梯度窗口。
    wire w3 = dut.core.w3, w2 = dut.core.w2, w1 = dut.core.w1;  // 各层权重实际写使能。
    wire [2:0] read_idx = dut.core.i1, write_idx = dut.core.k1;  // 首层读写地址各自独立。
    wire [O-1:0] sp = dut.core.sp, sn = dut.core.sn;  // 各输出的正负数位。
    wire [O-1:0] d3p = dut.core.d3p, d3n = dut.core.d3n;  // 输出端送入反向乘加的正负数位。
    wire [O-1:0] exact_gate = dut.core.gate3;  // 边界样本的真实导数开关。
    wire [O-1:0] gate = dut.core.decision;  // 前瞻四拍做出的决定。
    wire [FIRST-1:0] new_p, new_n;  // 首层全部参数当前写入的正负位。
    reg [FIRST-1:0] last_p [0:7], last_n [0:7];  // 每个写地址单独记住最近一次提交的实际数位。
    reg [MID-1:0] mid_p [0:7], mid_n [0:7];  // 记录第二层前向使用的旧权重。
    reg [FINAL-1:0] out_p [0:7], out_n [0:7];  // 记录输出层前向使用的旧权重。
    wire [MID-1:0] mid_read_p, mid_read_n;  // 接出第二隐藏层的实际物理读口。
    generate  // 仅在存在第二隐藏层时引用其物理权重阵列。
        if (M>0) begin : gen_observe_mid  // 双隐藏层检查中间层参数一致性。
            assign mid_read_p = dut.core.gen_middle.l2.read_p;  // 观察本轮中间层正轨读口。
            assign mid_read_n = dut.core.gen_middle.l2.read_n;  // 观察本轮中间层负轨读口。
        end else begin : gen_no_mid  // 单隐藏层无中间层访问。
            assign mid_read_p = 0;  // 禁用中间层正轨检查输入。
            assign mid_read_n = 0;  // 禁用中间层负轨检查输入。
        end  // 结束隐藏层数量选择。
    endgenerate  // 结束第二隐藏层观察总线生成。
    genvar u;  // 首层物理写数据采集索引。
    generate  // 采集本轮逐位写入的数据，独立于整字参考。
        for (u=0; u<FIRST; u=u+1) begin : gen_taps  // 同时覆盖首层全部连接和偏置。
            assign new_p[u] = dut.core.l1.gen_bank[u].cell_weight.new_p;  // 获取当前待提交的正轨。
            assign new_n[u] = dut.core.l1.gen_bank[u].cell_weight.new_n;  // 获取当前待提交的负轨。
        end  // 结束首层写入位采集展开。
    endgenerate  // 结束全部首层数位观察点生成。
    wire [1:0] read_pair = {dut.core.l1.read_p[tap],dut.core.l1.read_n[tap]};  // 观察本轮首层指定地址的实读双轨。
    wire [1:0] write_pair = {new_p[tap],new_n[tap]};  // 保存同一地址的待提交双轨。
    wire both = f1 && w1;  // 新样本取位与旧样本写回同时发生。
    always #5 clk = ~clk;  // 使用十纳秒时钟周期，仿真时基不代表实际最高频率。

    // 失败报告任务使运行脚本可以识别仿真提前中止。
    task fail;  // 记录失败时钟和原因。
        input [8*96-1:0] reason;  // 简短的自检失败描述。
        begin  // 输出失败对应的样本进度。
            $display("FAIL cycle=%0d accepted=%0d retired=%0d %0s",cycle,accepted,retired,reason);  // 便于在波形中定位错误。
            $finish;  // 第一处错误立即停止。
        end  // 结束失败信息输出过程。
    endtask  // 结束失败报告任务。

    integer a;  // 每次提交后扫描参数表的地址。
    always @(posedge clk) begin  // 先采集本边沿真实操作，再检查更新后的寄存器。
        cycle = cycle + 1;  // 用采样沿而非控制器内部计数衡量间隔。
        if (cycle > 20000) fail("simulation timeout");  // 防止测试因握手异常无限等待。
        if (!reset) begin  // 复位期间丢弃尚未有效的数据。
            if (load) have_new = 0;  // 切换模型时清除上一组写回历史。
            if (accept) begin  // 以实际握手顺序加入参考结果队列。
                slot[accepted] = idx;  // 保存该样本完成时应有的参数版本。
                answer[accepted] = result;  // 保存完整输出预期。
                gating[accepted] = gates[O-1:0];  // 保存本次前瞻判定参考。
                launch[accepted] = cycle;  // 独立记录正式起点。
                is_train[accepted] = train;  // 保存本次训练使能。
                if (accepted < 8) $display("START sample=%0d cycle=%0d train=%0d",accepted+1,cycle,train);  // 展示基准八张样本的接收节拍。
                accepted = accepted + 1;  // 新样本进入队列。
            end  // 结束新样本登记。
            if ((f2 && d2) || (f3 && d3)) fail("forward and backward read conflict");  // 同一参数读口不得同时索取两个位号。
            if (w1 && ((new_p & new_n) !== {FIRST{1'b0}})) fail("invalid signed digit");  // 同一权重数位不可同时置正负轨。
            if (w1) begin  // 保存所有首层实际写数。
                last_p[write_idx] = new_p;  // 同一平面所有正轨一起采样。
                last_n[write_idx] = new_n;  // 保存相同平面的全部负轨。
                have_new = 1;  // 后续前向必须读取刚提交的数位。
            end  // 结束首层写数据采集。
            if (both) begin  // 真实读写并行时检查地址间距。
                if (write_idx !== read_idx+3) fail("incorrect read/write distance");  // 必须先写好该平面才能送入新样本。
                overlap = overlap + 1;  // 仅统计确实发生过的重叠拍。
            end  // 结束首层并行访问检查。
            if (f1 && have_new) begin  // 对比全部正负轨的真实物理读口。
                if (dut.core.l1.read_p !== last_p[read_idx] || dut.core.l1.read_n !== last_n[read_idx]) fail("stale first-layer plane");  // 不能有任何一位来自旧版本。
                checks = checks + FIRST;  // 每个读数位覆盖首层全部参数。
            end  // 结束逐位新版本读取检查。
            if (f2) begin  // 前向建立中间层权重基准。
                mid_p[dut.core.i2] = mid_read_p;  // 缓存中间层原正轨。
                mid_n[dut.core.i2] = mid_read_n;  // 缓存中间层原负轨。
            end  // 结束中间层前向采集。
            if (f3) begin  // 前向建立输出层权重基准。
                out_p[dut.core.i3] = dut.core.l3.read_p;  // 缓存输出层原正轨。
                out_n[dut.core.i3] = dut.core.l3.read_n;  // 缓存输出层原负轨。
            end  // 结束输出层前向采集。
            if (d3) begin  // 前瞻开始后核对导数与该样本使用的参数。
                if (gate !== gating[retired]) fail("incorrect output derivative");  // 含原始和刚好跨过边界的极小误差样本。
                if (dut.core.l3.read_p !== out_p[dut.core.j3] || dut.core.l3.read_n !== out_n[dut.core.j3]) fail("output BP read modified weights");  // 覆盖已读过的位不能污染后续位。
            end  // 结束输出层反向读取检查。
            if (d2 && (mid_read_p !== mid_p[dut.core.j2] || mid_read_n !== mid_n[dut.core.j2])) fail("middle BP read modified weights");  // 反传使用本轮前向版本。
            if ((w1 || w2 || w3 || d3 || d2 || d1) && !is_train[retired]) fail("update during inference");  // 预测期间不得出现更新或反传。
        end  // 结束采样沿的时序一致性检查。
        #1;  // 留出非阻塞赋值提交时间，保证比较的是写完的参数。
        if (!reset && done) begin  // 按完成顺序核对输出与全部权重。
            if (retired >= accepted) fail("completion without sample");  // 无接收事件不得产生额外完成脉冲。
            if (scores !== answer[retired]) begin  // 各输出必须同时精确一致。
                $display("score got=%h expected=%h",scores,answer[retired]);  // 报告实际输出与参考分数的差异。
                fail("score mismatch");  // 发现错误时阻止继续使用错误模型。
            end  // 结束输出不符分支。
            for (a=0; a<COUNT; a=a+1) begin  // 逐个核对本样本结束后的所有参数。
                if (dut.core.snapshot[9*a+:9] !== expected[COUNT*slot[retired]+a]) begin  // 未初始化数位同样视为错误。
                    $display("address=%0d got=%0d expected=%0d",a,$signed(dut.core.snapshot[9*a+:9]),$signed(expected[COUNT*slot[retired]+a]));  // 输出首个不符参数。
                    fail("weight mismatch");  // 任一偏置或连接错误均终止仿真。
                end  // 结束参数差异处理。
            end  // 结束参数快照扫描。
            if (retired < 8) $display("DONE sample=%0d cycle=%0d latency=%0d scores_hex=%h",retired+1,cycle,cycle-launch[retired],scores);  // 留存训练和预测的实测时延。
            if (is_train[retired]) trains = trains + 1;  // 分类统计通过的训练样本。
            retired = retired + 1;  // 本次所有比较成功后出队。
        end  // 结束完成边沿的参考模型比对。
    end  // 结束按拍监视与自检过程。

    initial begin  // 测试文件只负责施加样本，实际接受条件由网络决定。
        clk = 0; reset = 1; load = 0; start = 0; train = 0;  // 以同步复位和空闲握手起步。
        sample = 0; target = 0; address = 0; load_word = 0;  // 数据总线初始化成确定值。
        accepted = 0; retired = 0; cycle = 0; trains = 0;  // 建立空的样本队列。
        overlap = 0; checks = 0; have_new = 0; repeats = 0;  // 清除重叠与读取检查计数。
        if (!$value$plusargs("tap=%d",tap) || tap<0 || tap>=FIRST) fail("invalid probe address");  // 示波地址必须位于第一层参数表中。
        if (!$value$plusargs("words=%d",words)) fail("missing word count");  // 限定文件读入的有效字数。
        if (!$value$plusargs("count=%d",count)) fail("missing sample count");  // 独立确认运行样本总数。
        $readmemh("expected.hex",expected,0,words-1);  // 加载独立参考程序的所有初值及期望结果。
        fd = $fopen("commands.txt","r");  // 打开按执行顺序排列的输入命令。
        if (!fd) fail("missing commands");  // 不能在缺失测试输入时误报成功。
        repeat (3) @(negedge clk);  // 保持三个复位时钟。
        reset = 0;  // 退出复位后开始整网装载。
        while (!$feof(fd)) begin  // 按行处理初值、训练和预测命令。
            rc = $fscanf(fd,"%d %d %h %h %h %d %d\n",op,idx,stimulus,label,result,gap,gates);  // 读取样本、快照位置以及可选间隔。
            if (rc != 7) fail("malformed test record");  // 无效命令不可跳过。
            if (op == 2) begin  // 切换初始化参数组。
                while (retired < accepted) @(negedge clk);  // 等待上一组所有尾位实际提交。
                load = 1;  // 打开整字装载路径。
                for (j=0; j<COUNT; j=j+1) begin  // 从第一层首个权重至输出层最后一个偏置。
                    address = j[15:0];  // 指定本次接收参数的线性地址。
                    load_word = expected[COUNT*idx+j];  // 只将标记为初值的数据写入被测网络。
                    @(negedge clk);  // 在下一次下降沿切换到下个地址。
                end  // 结束本组初始参数装载。
                load = 0;  // 关闭装载并允许接收样本。
                repeats = repeats + 1;  // 记录独立网络模型数量。
                if (repeats == 1) begin  // 从第一次真实输入之前开始记录。
                    $dumpfile("full_train.vcd");  // 原始标准波形可直接在波形查看器中打开。
                    $dumpvars(1,c_train10_tb);  // 记录测试台观察到的真实读写、位号与握手信号。
                    @(negedge clk);  // 空闲一拍使首次握手在波形中可见。
                end  // 结束仿真波形初始化。
            end else begin  // 发起单张训练或冻结预测。
                repeat (gap) @(negedge clk);  // 在指定用例引入额外上游停顿。
                train = op[0]; sample = stimulus; target = label;  // 数据和模式在同一接收沿生效。
                start = 1;  // 直到握手之前均保持请求。
                @(posedge clk);  // 首次尝试接收。
                while (!ready) @(posedge clk);  // 未就绪时保持样本和标签不变。
                @(negedge clk);  // 与设计采样沿错开半拍再改变输入。
                start = 0;  // 结束本次请求。
            end  // 结束装载或样本请求分支。
        end  // 结束全部命令读取。
        $fclose(fd);  // 关闭测试命令输入文件。
        while (retired < accepted) @(negedge clk);  // 排空最后一次写回。
        repeat (5) @(negedge clk);  // 观察是否出现多余的结束脉冲。
        if (retired != count || overlap < 30 || checks == 0) fail("insufficient coverage");  // 不得缺样本或缺少实际重叠。
        $display("PASS samples=%0d train=%0d snapshots=%0d overlap=%0d fresh_digits=%0d",retired,trains,retired*COUNT,overlap,checks);  // 报告各项验证覆盖范围。
        $finish;  // 全部结果通过后正常结束。
    end  // 结束自检激励主过程。
endmodule  // 结束十输入全链路连续训练测试模块。
