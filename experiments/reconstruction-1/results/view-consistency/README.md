# 同一物体换个角度，哪些细节对不上？

**结论**　在校车上找到一个同侧窗格图案变化的例子。新增的六个种子未清楚复现。两组新物体的轮廓一致性均值都有提高，网格精度只在细结构组平均提高。现有结果不足以证明预测深度稳定解决了三维结构冲突。

## 校车的同侧对照

![同侧窗格的局部对照](figures/windows.png)

V3 与 V4 分别位于方位角 150°、210°，俯仰角 +30°、−20°。它们都能看到车头朝右的整排侧窗。输入图展示另一侧。只数车尾与生成侧门之间的灰紫色窗格，排除门上的小窗。固定种子 42，无引导时两张图各有 3 格和 4 格，其中一格只有约 5 像素宽。用同一输入的 Splatter Image 预测深度、ControlNet 强度 0.25 后，两张图都画成 3 格。**真实这一侧的车门在前方，门后有 6 格。** 图案数变得一致，布局仍然错误。车辆外壳的灰色网格不能验证印刷图案。

[输入、六视图、预测深度与网格](figures/bus-full.png) · [原车辆实验](../pilot-v1/vehicles.csv) · [种子 42](figures/bus-42.png) · [123](figures/bus-123.png) · [2026](figures/bus-2026.png)。后三张从上到下为 A、weak、B、GT，从左到右为 V3、V4、V1、V6。

[条带检查](../../code/bus_count.py)是看过图后为种子 42 设计的局部核验。沿同一组固定斜线取 5 像素高的条带，按 RGB 中红减蓝的均值分离车窗与黄色车身。统计连续至少 3 像素的区间。阈值 75 时，无引导 V4 的绝对横坐标为 395–404、407–411、414–422、426–437。取样线偏移 −1、0、+1 像素并使用阈值 50、75、100，九次检查中无引导均为 3 对 4，weak 有八次为 3 对 3，一次为 2 对 3。九次使用同一图像，不能当作独立样本。

![固定新种子复测](figures/repeats.png)

追加种子 0 至 5，固定输入、相机、模型与步数，共 12 次生成，仅做视图检查。人工并排检查原图，六对均未清楚复现上述窄分隔。挑选的种子 42 只能作为定性案例。单组网格 F@0.02 从 0.742 到 0.872，也不能归因于窗格的变化。

## 另两组模型试验

先生成无引导六视图作为基线 A。weak 和 B 用单图预测深度分别以 0.25 和 0.5 引导。consensus 在 A 的六个生成轮廓中保留至少五个视角支持、且投影落入输入前景范围的体素，计算最近表面深度，再以 0.5 引导同种子生成。体素分辨率 192³，世界范围每轴 ±0.9。生成视图掩模膨胀 1 像素，640 像素输入掩模膨胀 6 像素。推理假定已知输入相机和透明前景，未使用真值网格或目标深度。它多做一遍扩散，依赖首轮结果，可能抹掉薄片、保留已有错误。与直接预测深度比较时，额外计算量和深度来源均发生变化。

| 子集及样本数 | 方法 | 留一轮廓 IoU ↑ | 真值轮廓 IoU ↑ | CD ↓ | F@0.02 ↑ |
|---|---|---:|---:|---:|---:|
| 常规 8 | A | 0.8718 | 0.7885 | 0.0331 | 0.4566 |
| 常规 8 | weak | 0.8743 | 0.7560 | 0.0364 | 0.4237 |
| 常规 8 | B | 0.8739 | 0.7112 | 0.0397 | 0.3987 |
| 常规 8 | consensus | 0.8891 | 0.7909 | 0.0343 | 0.4359 |
| 细结构 6 | A | 0.7706 | 0.4162 | 0.0600 | 0.2996 |
| 细结构 6 | consensus | 0.8310 | 0.4494 | 0.0553 | 0.3429 |

[逐物体结果](metrics.csv)共 44 次生成和重建。case 为[样本列表](../../code/repro_cases.py)从 0 开始的下标。常规组与细结构组分别有 7/8 和 6/6 个物体留一轮廓 IoU 提高，F@0.02 提高的物体分别有 4/8 和 5/6 个。两组都是按类别选取的探索集，第二组在看过第一组之后追加。每件仅测种子 42。按其余五张轮廓的视锥交集重投影到留出的视角，计算与该视角生成轮廓的 IoU，再对六个视角平均。它对相机、分割、细节和形状简化均敏感。网格由 FreeSplatter 统一重建，48 个融合机位，分位尺度归一化后采样 5 万个表面点计算双向平均最近邻距离及 F@0.02。详见[计分实现](../../code/score.py)。

- 常规组全图包括 [A](figures/sheet-A.jpg)、[weak](figures/sheet-weak.jpg)、[B](figures/sheet-B.jpg)、[consensus](figures/sheet-consensus.jpg) 和 [GT](figures/sheet-GT.jpg)。
- 细结构组全图包括 [A](figures/thin/sheet-A.jpg)、[consensus](figures/thin/sheet-consensus.jpg) 和 [GT](figures/thin/sheet-GT.jpg)。
- [小火车](figures/train.png)仅作局部外观对照。绳结在俯视网格中仍然是实心。长短、宽窄、粗细、正常遮挡或统一画错，单独看都不能证明跨视角几何冲突。

## 复现

使用既有的 A6000 预训练环境和模型，先完成 pilot-v1 及 vehicles。以下命令在实验目录运行，按序执行以降低显存占用。校车图读取已有车辆实验。需要 Node、中文字体和 rsvg-convert 才能生成带文字的排版图。

```bash
source code/env.sh
P="$LAB/envs/geometry/bin/python"
Z="$LAB/envs/zero/bin/python"
for split in repro thin; do
  export CASE_SPLIT="$split"
  arms=(A consensus)
  if [ "$split" = repro ]; then arms=(A weak B consensus); fi
  "$P" code/repro_data.py
  for arm in "${arms[@]}"; do
    if [ "$arm" = consensus ]; then "$P" code/repro_run.py proxy consensus; fi
    "$Z" code/repro_run.py generate "$arm"
    "$P" code/repro_run.py mesh "$arm"
  done
  "$P" code/repro_export.py GT "${arms[@]}"
  "$P" code/repro_check.py audit 42 GT "${arms[@]}"
done
export CASE_SPLIT=repro
"$P" code/repro_check.py figure 5:A 5:consensus 5:GT
"$P" code/bus_panels.py
"$P" code/bus_panels.py 42 weak
"$P" code/bus_count.py
"$Z" code/bus_repeat.py A
"$Z" code/bus_repeat.py weak
"$P" code/bus_repeat.py export
report="$LAB/results/pilot-v1/report/repro"
node code/bus_figure.cjs "$report"
node code/repro_panels.cjs "$report"
```

各组 summary-42.csv 由 repro_check.py 输出。metrics.csv 保留两组中非 GT 行的 case、arm、seed、consistency、iou、cd 和 fscore，并添加组名。输入和真值来自 [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/)，Google LLC，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本实验从扫描数据渲染输入和真值，并为对照图裁切、放大和标注。

展示方法参考 [MVGBench 图 2](https://arxiv.org/pdf/2507.00006#page=2)、[CVPR 2026 的单物体环绕视图比较](https://arxiv.org/html/2604.12309v1#S4.F3) 与 [3DCarGen 图 1、3、4](https://honglixiao.github.io/3dcargen.github.io/)。实际运行的是 Zero123++ v1.1、Splatter Image 和 FreeSplatter 组合，未训练或复现这些论文的完整方法。
