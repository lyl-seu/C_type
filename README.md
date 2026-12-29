# MSDF-BP-C

C 版全链路训练的 Verilog 实现，支持三种十输入网络和 30-30-10-2 网络。前向计算、反向传播和权重更新可以并行运行。上一张样本还在更新低位时，下一张样本已经开始读取更新后的高位。

## 仿真结果

点选网络名称可打开对应的 Verilog 入口文件。连续启动间隔表示相邻两张训练样本被接收的时间差，单张训练用时计至该张样本的全部权重写回完成。

| 网络 | 连续启动间隔 | 单张训练 | 单张预测 | 测试样本 | 波形与结果 |
|---|---:|---:|---:|---:|---|
| [10-3-1](simulation/full_chain/variants/rtl/full_train_10_3_1.v) | 33 拍 | 38 拍 | 24 拍 | 56 | [整网](build/full_chain/variants/10-3-1/overview.png) · [交接](build/full_chain/variants/10-3-1/overlap.png) · [VCD](build/full_chain/variants/10-3-1/full_train.vcd) · [日志](build/full_chain/variants/10-3-1/run.log) |
| [10-6-3-2](simulation/full_chain/variants/rtl/full_train_10_6_3_2.v) | 49 拍 | 54 拍 | 32 拍 | 56 | [整网](build/full_chain/variants/10-6-3-2/overview.png) · [交接](build/full_chain/variants/10-6-3-2/overlap.png) · [VCD](build/full_chain/variants/10-6-3-2/full_train.vcd) · [日志](build/full_chain/variants/10-6-3-2/run.log) |
| [10-50-1](simulation/full_chain/variants/rtl/full_train_10_50_1.v) | 36 拍 | 41 拍 | 27 拍 | 62 | [整网](build/full_chain/variants/10-50-1/overview.png) · [交接](build/full_chain/variants/10-50-1/overlap.png) · [VCD](build/full_chain/variants/10-50-1/full_train.vcd) · [日志](build/full_chain/variants/10-50-1/run.log) |
| [30-30-10-2](simulation/full_chain/rtl/full_train.v) | 54 拍 | 59 拍 | 35 拍 | 54 | [整网](build/full_chain/overview.png) · [交接](build/full_chain/overlap.png) · [VCD](build/full_chain/full_train.vcd) · [日志](build/full_chain/run.log) |

四种网络共验证 228 张合成样本。154 次连续交接中，每一次都有 5 拍同时读写。前向与反传使用同一张样本的参数版本，下一张样本按位读取更新后的参数。仿真时钟为 10 ns，实际频率、面积和功耗尚未通过综合与布线确认。

![三组十输入网络在同一拍号下的仿真波形](build/full_chain/variants/compare.png)

## 设计与验证

- [10-3-1、10-6-3-2、10-50-1 设计说明](simulation/full_chain/variants/README.md)包含接口、各层地址、数值测试和单组复现命令。
- [30-30-10-2 设计说明](simulation/full_chain/README.md)给出逐拍时序、数值舍入规则和与 B 版的对比。
- [共用电路](simulation/full_chain/rtl)实现双轨数位计算、逐位参数更新和层间反馈。[十输入网络入口](simulation/full_chain/variants/rtl)按实际层数连接这些电路。

## 复现

在仓库根目录运行。仿真需要 Python 3.9 或更高版本，以及 Icarus Verilog 和 vvp。固定输入已经包含在仓库内。以下命令将复测结果单独保存在本地目录。

~~~sh
python3 -B simulation/full_chain/variants/run.py --out local-runs/variants
python3 -B simulation/full_chain/run.py --out local-runs/30-30-10-2
~~~

重绘波形还需要 Pillow 和中文字体。建议使用微软雅黑、Noto Sans CJK 或苹方。

~~~sh
python3 -B simulation/full_chain/variants/draw.py --out local-runs/variants
python3 -B simulation/full_chain/plot_wave.py local-runs/30-30-10-2
~~~

## 来源

C 版延续 [lylintel/MSDF-BP-784](https://github.com/lylintel/MSDF-BP-784/tree/ac49ac70c9f981f9b8475a0c8cd117dd7b35b288) 的全链路思路。仓库包含原工程的 [软件参考程序](simulation/bp_compare/reference.mjs)，用于生成固定样本并交叉核对结果。
