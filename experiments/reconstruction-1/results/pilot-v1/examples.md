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

## 皮鞋的鞋头过窄

Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ，独立评测组。种子 123 的鞋头明显偏尖，弱引导恢复部分宽度，但鞋口和鞋带仍不完整。三个种子的平均 F 分数从 0.5100 提高至 0.5830，平均 CD 从 0.02583 降至 0.02094。三次的 F 和 CD 都改善，但种子 123 的真实轮廓 IoU 略降。

![皮鞋种子 123](figures/mako123.jpg)

[种子 42](figures/mako42.jpg) · [种子 2026](figures/mako2026.jpg)

## 花盆比例改善，但盆口未恢复

Ecoforms_Plant_Container_GP16A_Coral，调参组，种子 123，预测深度强度 0.5。F 分数从 0.2332 升至 0.5393，两个网格都封住了开口。换成种子 2026，F 分数从 0.6717 降至 0.2254。不能用种子 123 代表整个物体的效果。

![花盆](figures/pot.jpg)

[无引导与预测深度引导六视图](figures/pot-views.jpg)

## 黄杯的开口在网格中消失

Room_Essentials_Mug_White_Yellow，独立评测组，种子 42。预测深度中缺少完整杯柄，弱引导的彩色图能看见杯口，但两组网格的开口均被封住。弱引导的 F 分数由 0.1434 降到 0.1304。不能从彩色图推断网格拓扑已经正确。

![黄杯网格对比](figures/mugweak.jpg)

[单图输入](figures/mug-input.png) · [预测深度](figures/mug-depth.png) · [真实深度参照](figures/mug-gt.png) · [无引导](figures/mug-A.png) · [引导 0.5](figures/mug-B.png) · [引导 0.25](figures/mug-weak.png)

## 双车与校车复核

补充组只按车辆类别挑选，包含六个此前没有跑过的玩具模型。下列两个例子来自这个补充组。选例时看过得分，组内结论以全部六个物体的配对结果为准。

**双车**（CITY_TAXI_POLICE_CAR），种子 123。F 分数从 0.5174 升到 0.7892，CD 从 0.02202 降至 0.01297。弱引导让两辆车的相对位置更接近参考，但车轮和车顶仍有较大误差。

![双车网格](figures/taxi123.jpg)

**校车**（SCHOOL_BUS），种子 42。弱引导减少了车头前缘的凹陷。F 分数由 0.7417 提高至 0.8720，真实轮廓 IoU 从 0.9312 微降到 0.9305。种子 2026 的 F 分数则从 0.8046 降到 0.6610。

![校车六视图](figures/school-views.jpg)

## 按种子查看全部对照

表中均比较无引导与预测深度引导 0.25。每个单元格的两个链接分别指向最终网格和生成视图。

| 物体 | 单图和深度 | 种子 42 | 种子 123 | 种子 2026 |
|---|---|---|---|---|
| 龟车 | [输入](figures/turtle-input.png) · [预测](figures/turtle-depth.png) | [网格](figures/turtleweak.jpg) · [六视图](figures/turtleweak-views.jpg) | [网格](figures/turtle123.jpg) · [六视图](figures/turtle123-views.jpg) | [网格](figures/turtle2026.jpg) · [六视图](figures/turtle2026-views.jpg) |
| 包装盒 | [输入](figures/fem-input.png) · [预测](figures/fem-depth.png) | [网格](figures/fem.jpg) · [六视图](figures/fem-views.jpg) | [网格](figures/fem123.jpg) · [六视图](figures/fem123-views.jpg) | [网格](figures/fem2026.jpg) · [六视图](figures/fem2026-views.jpg) |
| 双车 | [输入](figures/taxi-input.png) · [预测](figures/taxi-depth.png) | [网格](figures/taxi.jpg) · [六视图](figures/taxi-views.jpg) | [网格](figures/taxi123.jpg) · [六视图](figures/taxi123-views.jpg) | [网格](figures/taxi2026.jpg) · [六视图](figures/taxi2026-views.jpg) |
| 校车 | [输入](figures/school-input.png) · [预测](figures/school-depth.png) | [网格](figures/school.jpg) · [六视图](figures/school-views.jpg) | [网格](figures/school123.jpg) · [六视图](figures/school123-views.jpg) | [网格](figures/school2026.jpg) · [六视图](figures/school2026-views.jpg) |

## 从网格核对厚度

沿输入相机光轴取网格采样点坐标的第 1 到 99 百分位跨度，除以另外两轴跨度的最大值。这里测量相对厚度，无法推断实际厘米数。种子 42 下，龟车的参考值为 0.790，无引导为 0.352，弱引导为 0.608，引导强度 0.5 时为 0.658。包装盒参考值为 0.506，无引导为 0.244，弱引导为 0.348。这个量在观察形变后补算，数值只用于解释[列出的样例](case-depth.csv)。

## 来源和复现

图例基于 Google LLC 的 [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3)，原始数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。图中包含由原始网格与纹理渲染的输入、模型推理输出及等比例归一化的无纹理网格对照。彩色拼图只做并排与 JPEG 编码。

在重建和评分完成后，从实验根目录执行以下命令。最后一段为输出文件名。

```bash
source code/env.sh
set -- \
  evaluation:Melissa_Doug_Cart_Turtle_Block:42:B:turtle \
  validation:Ecoforms_Plant_Container_GP16A_Coral:123:B:pot \
  evaluation:BEDROOM_CLASSIC:2026:B:bed \
  evaluation:FemDophilus:42:weak:fem \
  evaluation:Melissa_Doug_Cart_Turtle_Block:42:weak:turtleweak \
  evaluation:Room_Essentials_Mug_White_Yellow:42:weak:mugweak \
  vehicles:CITY_TAXI_POLICE_CAR:42:weak:taxi \
  vehicles:SCHOOL_BUS:42:weak:school \
  vehicles:CITY_TAXI_POLICE_CAR:123:weak:taxi123 \
  evaluation:Melissa_Doug_Cart_Turtle_Block:123:weak:turtle123 \
  evaluation:Melissa_Doug_Cart_Turtle_Block:2026:weak:turtle2026 \
  vehicles:CITY_TAXI_POLICE_CAR:2026:weak:taxi2026 \
  vehicles:SCHOOL_BUS:123:weak:school123 \
  vehicles:SCHOOL_BUS:2026:weak:school2026 \
  evaluation:FemDophilus:123:weak:fem123 \
  evaluation:FemDophilus:2026:weak:fem2026 \
  evaluation:Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ:42:weak:mako42 \
  evaluation:Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ:123:weak:mako123 \
  evaluation:Mens_Mako_Canoe_Moc_2Eye_Boat_Shoe_in_Coffee_K9e8FoV73uZ:2026:weak:mako2026
"$LAB/envs/geometry/bin/python" code/compare_pair.py "$@"
"$LAB/envs/geometry/bin/python" code/case_depth.py "${@:1:8}"
```
