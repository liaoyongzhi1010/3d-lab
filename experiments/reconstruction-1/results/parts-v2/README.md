# Zero123++ 多视图生成中的部件缺失与重复

**相邻视角补全减少了参考共见区域的前景分歧，但未稳定恢复缺失部件。** 6 个新物体中，3 个网格 F 分数提高，3 个降低。对仙人掌和木制小狗用两个新种子复测，仅 1/4 提高。覆盖率增长伴随精确率下降。缺失变少和前景扩大都能降低分歧，必须同时检查部件数量、位置与连接。

[逐案例数据](cases.csv) · [分组均值及胜次](summary.csv) · [主对照 66 行](scores.csv) · [相邻视角补充实验 11 行](joint.csv) · [上轮部件实验](../repair-v1/README.md)

![同机位的典型案例](figures/plate.png)

## 六个新物体

在 RTX A6000 上用冻结的 Zero123++ v1.1、Depth Anything V2 Small、深度 ControlNet 与 FreeSplatter 测试。六个新物体按部件类别提前固定，种子 42。每轮扩散 36 步，启用 ControlNet 时强度 0.5，重建用 48 个融合视角。无引导只需要一轮，其他步骤复用相同的无引导首轮。全局组和两个补全组的第二轮使用相同输入、步数和种子。

| 条件 | 可见前景召回 ↑ | 前景精确率 ↑ | 共见分歧 ↓ | 留一轮廓 IoU ↑ | 网格 F@0.02 ↑ | F 超过无引导 |
|---|---:|---:|---:|---:|---:|---:|
| 无引导 A | 72.64% | 70.55% | 30.69% | .8512 | .2681 | — |
| 全局引导 repairG | 75.89% | 71.39% | 27.05% | .8773 | .2415 | 2/6 |
| 输入保留 keepRays | 76.55% | 71.35% | 26.77% | .8720 | .2475 | 2/6 |
| 相邻支持 jointRays | 87.46% | 64.03% | 16.49% | .8532 | .2827 | 3/6 |

- 救援艇的 F 从 .3745 到 .4938，V2 的船身轮廓更接近参考，但 V4 出现额外色块。宽度变化本身不能当作部件冲突已经修复的证据。
- 小鸡车 V2、V5 的轮子旁出现额外轮片。F 从 .3586 降至 .3261。图中印刷数字未恢复是单独的外观问题。
- 插柱板的 F 从 .3271 到 .3474，柱子间仍有粘连。其余两个 F 下降的物体是仙人掌和木制小狗。捞网的 F 从 .0330 到 .1344，绝对值仍低。

## 复测与局限

两个新物体复测种子 123、2026，共 4 对。相邻支持相对无引导的平均共见分歧从 29.61% 到 15.31%，可见前景召回从 71.49% 到 89.65%，精确率从 59.41% 到 50.44%，F 从 .2965 到 .2266。只有木制小狗种子 123 的 F 提高。这两件物体不同于新物体全组，组间均值不能直接解释成换种子导致的差异。

上轮四个案例按原种子配对，共 12 对。无引导、全局引导、输入保留的平均 F 分别为 .2325、.2527、.2589。相邻支持在旧物体中只追加玩具马种子 2026。该例从 .1956 提到 .2862，V1 红框的腿仍没有完整恢复。旧样本为已看过的压力测试案例。相邻支持是在看到输入保留的失败后提出的探索性变体，未对其余 11 对旧样本运行。

共 10 个物体，22 个物体与种子的组合，77 条生成和重建结果，包含 24 条复用的旧基线与全局引导结果。没有将 77 行当成独立样本。所有图均保留，首页 3 例是事后选择的定性对照。

## 六视图和最终网格

| 编号和物体 | 种子 42 | 种子 123 | 种子 2026 |
|---|---|---|---|
| 0 平衡仙人掌 | [42](figures/case-0-42-mesh.png) | [123](figures/case-0-123-mesh.png) | [2026](figures/case-0-2026-mesh.png) |
| 1 木制小狗 | [42](figures/case-1-42-mesh.png) | [123](figures/case-1-123-mesh.png) | [2026](figures/case-1-2026-mesh.png) |
| 2 几何插柱板 | [42](figures/case-2-42-mesh.png) | — | — |
| 3 捞网玩具 | [42](figures/case-3-42-mesh.png) | — | — |
| 4 小鸡车 | [42](figures/case-4-42-mesh.png) | — | — |
| 5 海岸救援艇 | [42](figures/case-5-42-mesh.png) | — | — |
| 6 兔子车 | [42](figures/case-6-42-mesh.png) | [123](figures/case-6-123-mesh.png) | [2026](figures/case-6-2026-mesh.png) |
| 7 粉笔盒 | [42](figures/case-7-42-mesh.png) | [123](figures/case-7-123-mesh.png) | [2026](figures/case-7-2026-mesh.png) |
| 8 木偶家庭 | [42](figures/case-8-42-mesh.png) | [123](figures/case-8-123-mesh.png) | [2026](figures/case-8-2026-mesh.png) |
| 9 玩具马 | [42](figures/case-9-42-mesh.png) | [123](figures/case-9-123-mesh.png) | [2026](figures/case-9-2026-mesh.png) |

左列展示输入或深度条件，六个机位从 V1 到 V6，后两列为局部放大和网格。红框在不同方法中位置完全一致。玩具马 2026 沿用上轮区域，部分案例手动选取部件作展示，其他案例取新增深度覆盖最大连通区的中心。这些标注不参与推理或统计。

## 实现

- 全局引导沿用上轮的六视图相对深度对齐、共同体素重建及原图前景约束。要求至少五个视图的轮廓支持，可能删除少数视角才能看见的有效结构。
- 输入保留沿原图每条前景射线在估深先验附近取 33 个深度候选，利用六个生成视角的轮廓距离、自由空间冲突和偏离先验的代价选点。平滑后重投影为补充深度，在互相可见处更新深度。原图相机和透明前景由数据渲染流程提供。
- 相邻支持是与输入保留并列的另一种三维补全假设。它保留全局核心，另外接纳至少三个视角、或两个视角加输入支持的体素。必须有一对相邻视角、一份相近的预测深度，且自由空间反对票至多一票。去掉小型孤立投影后生成引导图。只调整输入深度和采样条件，没有训练网络。

## 指标

扫描目标深度和网格只用于离线评测及参考渲染。visible_recall 通过扫描深度找到原图和目标机位共同可见的参考像素，再检查这些位置是否被生成前景覆盖。precision 是生成前景与参考重叠占生成前景的比例。两者都不验证像素属于哪个部件。co_diff 表示扫描参考的共见点在生成图中一侧为前景另一侧为背景的比例，受姿态和分割误差影响。loo 是其余五个轮廓的视觉外壳回投影到留出机位的 IoU。CD 和 F 沿用既有相机对齐和鲁棒尺度归一化。

rgb_rate 和 mask_rate 分别按灰底和 rembg 掩膜统计缺乏共同三维支持的前景比例。种子 42 的六个新增物体在无引导时，灰底无支持率均为 0。该检查没有检出明确冲突，不能把这六个物体都算作已确认的跨视图矛盾。

新增区域相关的 added、added_gt、added_tp、added_fp 始终以输入保留组相对全局组的同一片补充区域为参照，供跨组检查。不能用它们代替相邻支持组自身的新增面积。

## 复核

在 experiments/reconstruction-1 中运行。汇总脚本只读本地评分，图库使用仓库内已排版的图片。

```bash
python3 code/parts_summary.py
node code/parts_gallery.cjs results/parts-v2/figures
```

完整推理需要上轮环境、预训练权重、旧物体输入与全局深度缓存。脚本会复用已有阶段。服务器输出目录为 $LAB/results/pilot-v1/report/parts-v2。

```bash
source code/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
P="$LAB/envs/geometry/bin/python"
Z="$LAB/envs/zero/bin/python"
"$P" code/parts_cases.py assets
"$Z" code/parts_cases.py gen
"$P" code/parts_cases.py mesh A
"$P" code/parts_base.py first
"$P" code/parts_base.py setup
"$Z" code/parts_base.py gen
"$P" code/parts_cases.py mesh repairG
"$P" code/parts_run.py fit
"$Z" code/parts_run.py sample
"$P" code/parts_cases.py mesh keepRays
"$P" code/parts_eval.py
"$P" code/parts_export.py
"$P" code/parts_joint.py fit
"$Z" code/parts_joint.py gen
"$P" code/parts_joint.py mesh
"$P" code/parts_joint_export.py image
"$P" code/parts_joint_export.py final
```

在安装中文字体、Node.js 及 rsvg-convert 的环境中，向 parts_figures.cjs、parts_plate.cjs 传入服务器报告目录，可从原始拼图排版。数据为 [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3)，© Google LLC，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图中包含渲染、缩放、拼版和局部标注。
