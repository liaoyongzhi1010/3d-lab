# 深度引导的配对图例

每组使用同一张单图和同一个种子。网格图三列依次为真实网格、无引导 A、**预测深度引导**，两排为俯视和斜视。两次渲染沿用评测时的姿态和尺寸归一化。彩色图左半为 A，右半为预测深度。真实深度组 C 未参与图例中的生成与重建。下列图例按结果挑选，用于观察具体误差。均值、物体级改善比例和失败样本请结合[完整记录](README.md)解读。

## 车身被压窄

GSO 的 Melissa_Doug_Cart_Turtle_Block，独立评测组，种子 42。无引导时俯视图近似细长条，车头旁有分离的小片。弱引导使车身变宽，仍未恢复全部积木和连接件。F 分数从 0.3328 升至 0.4445，CD 从 0.05408 降至 0.03093，轮廓相对真实值的 IoU 从 0.5948 升至 0.7806。

![龟车弱引导](figures/turtleweak.jpg)

[同一对的彩色六视图](figures/turtleweak-views.jpg) · [强度 0.5 的网格](figures/turtle.jpg) · [强度 0.5 的六视图](figures/turtle-views.jpg)

## 方盒厚度不足

FemDophilus，独立评测组，种子 42，预测深度强度 0.25。俯视图的长宽比更接近方形，F 分数由 0.3486 升至 0.4161，CD 从 0.06850 降至 0.04398。轮廓一致性从 0.8886 微降至 0.8845，真实轮廓 IoU 却从 0.6841 升至 0.8014。两类轮廓指标衡量不同的现象。

![包装盒弱引导](figures/fem.jpg)

[无引导与弱引导六视图](figures/fem-views.jpg)

## 床面被压成一条线

BEDROOM_CLASSIC，独立评测组，种子 2026，预测深度强度 0.5。床面恢复部分面积，但变成圆形且仍有家具缺失。F 分数从 0.2433 提高至 0.2957，CD 从 0.09015 降至 0.06980。

![卧室家具](figures/bed.jpg)

## 花盆比例改善，但盆口未恢复

Ecoforms_Plant_Container_GP16A_Coral，调参组，种子 123，预测深度强度 0.5。F 分数从 0.2332 升至 0.5393，两个网格都封住了开口。换成种子 2026，F 分数从 0.6717 降至 0.2254。不能用种子 123 代表整个物体的效果。

![花盆](figures/pot.jpg)

[无引导与预测深度引导六视图](figures/pot-views.jpg)

## 黄杯的开口在网格中消失

Room_Essentials_Mug_White_Yellow，独立评测组，种子 42。预测深度中缺少完整杯柄，弱引导的彩色图能看见杯口，但两组网格的开口均被封住。弱引导的 F 分数由 0.1434 降到 0.1304。不能从彩色图推断网格拓扑已经正确。

![黄杯网格对比](figures/mugweak.jpg)

[单图输入](figures/mug-input.png) · [预测深度](figures/mug-depth.png) · [真实深度参照](figures/mug-gt.png) · [无引导](figures/mug-A.png) · [引导 0.5](figures/mug-B.png) · [引导 0.25](figures/mug-weak.png)

## 来源和复现

图例基于 Google LLC 的 [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3)，原始数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。图中包含由原始网格与纹理渲染的输入、模型推理输出及等比例归一化的无纹理网格对照。彩色拼图只做并排与 JPEG 编码。

在重建和评分完成后，从实验根目录执行以下命令。最后一段为输出文件名。

```bash
source code/env.sh
"$LAB/envs/geometry/bin/python" code/compare_pair.py \
  evaluation:Melissa_Doug_Cart_Turtle_Block:42:weak:turtleweak \
  evaluation:Melissa_Doug_Cart_Turtle_Block:42:B:turtle \
  evaluation:FemDophilus:42:weak:fem \
  evaluation:BEDROOM_CLASSIC:2026:B:bed \
  validation:Ecoforms_Plant_Container_GP16A_Coral:123:B:pot \
  evaluation:Room_Essentials_Mug_White_Yellow:42:weak:mugweak
```
