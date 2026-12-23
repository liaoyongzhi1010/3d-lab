# 单图生成六视图的统一三维深度引导实验

2026-12-23 · RTX A6000 · Google Scanned Objects · 4 个物体 × 3 个种子

**第四版在 12 对中都提高了留一轮廓 IoU，但未稳定修复局部部件。** 相对无引导，网格 F@0.02 提高 8 次，严格的无支持像素率降低 6 次，两者同时改善 3 次。对比独立深度，同时改善 5 次。只看这四个已用过的物体，这个方法值得继续验证。暂时不能外推到新物体。

[杯口放大](figures/mouth4.png) · [龟车拖环放大](figures/turtle4.png) · [逐次分数](four-scores.csv) · [均值](means.csv) · [配对变化](paired.csv) · [轮廓逐视图检查](audit.csv) · [第三版融合幅度](corrections.csv)

## 四组主对照

| 条件 | 留一轮廓 IoU ↑ | 共见点前景分歧 ↓ | 双侧覆盖 ↑ | 真实轮廓 IoU ↑ | CD ↓ | F@0.02 ↑ | 无支持像素率 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 无引导 | .8207 | 24.89% | 57.70% | .5734 | .0602 | .2998 | .0791% |
| perview1 各视图独立估深 | .8186 | 25.00% | 57.40% | .5719 | .0583 | .3152 | .0761% |
| fused4 统一三维及输入轮廓 | .8488 | 22.18% | 62.90% | .5961 | .0556 | .3238 | .0493% |
| C 真实深度诊断 | .8165 | 8.97% | 90.42% | .9351 | .0186 | .7141 | .8331% |

独立深度与第四版使用相同的首轮图、相对深度、第二轮步数和种子。第四版还读取已知相机下输入图的透明前景，因而这组对照不能单独归因于三维融合。C 额外使用真实目标几何。图中的第五行是扫描模型参考渲染。C 的网格明显更好，但轮廓自洽指标偏低，表明这些分数受到分割、细结构和轮廓近似影响。

| 物体及种子 42 的完整对照 | 无引导 F | 独立深度 F | 第四版 F | 第四版 F 超过无引导次数 |
|---|---:|---:|---:|---:|
| [0 杯子](figures/acase-0-42-mesh.png) | .3281 | .3571 | .4014 | 2/3 |
| [1 螺旋桨飞机](figures/acase-1-42-mesh.png) | .2489 | .2866 | .2775 | 3/3 |
| [2 玩具龟车](figures/acase-2-42-mesh.png) | .3690 | .3585 | .3676 | 2/3 |
| [3 卧室模型](figures/acase-3-42-mesh.png) | .2534 | .2586 | .2485 | 1/3 |

表中 F 为每个物体的三次均值。第四版相对独立深度，12 对的留一 IoU 均提高、共见分歧均减少，网格 F 提高 7 次，颜色差降低 5 次。飞机在三个种子的 F 均超过 A，平均值仍低于独立深度。杯子和龟车的局部失败见下图。悬空碎片是可疑错误，单张截图无法证实它在三维中无解。真值不符、长短粗细差异、正常遮挡不单独计作跨视图矛盾。

![龟车的拖环在种子 42 仍出现多余碎片](figures/turtle4.png)
![杯口在第四版有被填平的现象](figures/mouth4.png)

## 方法与迭代

每个物体固定同一张输入，种子 42、123、2026。Zero123++ v1.1 每轮 36 步，启用深度时 ControlNet 强度 0.5。FreeSplatter 重建，48 个融合视角。复用 pilot-v1 中 A、B、C 的 36 次结果，核对输入和输出哈希、配置及评分。新增 60 次生成及重建。总计 96 行包括四组主对照的 48 行、前三版的 36 行和单图高斯 B 的 12 行。所有模型冻结。

- 从 A 的六张图用 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) 独立估相对深度，按前景的 1% 和 99% 分位归一化。perview1 直接进行第二次扩散。融合组同样需要第二次扩散，不能将与单次扩散的差异全部归因于该方法。
- 第一版在 192³ 网格保留至少五视图支持的体素，利用轮廓估计尺度和平移，按深度投票裁除表面前方空间。第二版只投影通过多视图检查的表面点。二者在杯口出现填平或尖顶。
- 第三版在统一坐标系反投影，逐来源做深度缓冲，排除深度冲突，用 Tukey 权重更新原深度。保留原掩膜，平均归一化绝对改动 0.00393，严格判据下较 A 同时改善 2/12。
- 第四版用输入原图掩膜约束三维体素，重新投影轮廓。边缘采用共同表面，内部逐渐提高第三版预测的权重，上限 0.75。它依赖输入相机和透明前景。没有读取测试目标深度。
- B 是既有的单张输入预测高斯再投影的对照。其留一 IoU 为 .8500，共见点分歧为 18.95%，F 为 .2592。第四版仍未在所有一致性指标上超过 B。

| 统一三维版本 | 留一 IoU ↑ | 共见点分歧 ↓ | F ↑ | 比 A 同时降低无支持像素率并提高 F |
|---|---:|---:|---:|---:|
| ① 体素 | .8565 | 21.48% | .3026 | 3/12 |
| ② 表面 | .8361 | 21.92% | .3083 | 5/12 |
| ③ 遮挡检查 | .8175 | 25.00% | .3095 | 2/12 |
| ④ 输入轮廓 | .8488 | 22.18% | .3238 | 3/12 |

在看过同一批样本后修改融合方法。四版是探索性迭代，不能当作四次独立验证。第四版平均 F 最高，第二版严格联合改善次数最多。之后应单独消融输入前景和融合，冻结方案后在新物体上做可见部件的对应检查。

## 评测口径

每个物体内先对三个种子等权，四个物体再等权。12 对不等于 12 个独立物体。paired.csv 中正值均代表改善，按未四舍五入的值严格比较。无支持率相同不算改善。

- loo 用其余五张轮廓重建视觉外壳，投影到留出视角并计算 IoU，取六个视角平均。过度平滑可能提高分数。
- reject 为 192³ 体素网格中其余五视图均需支持的检查。各视图掩膜允许 3 像素膨胀，回投影有 1 像素容差。逐视图计算无支持前景比例再平均。扫描参考为 0。另列 6 像素容差和灰底阈值分割的敏感性。6 像素时 A 和第四版均接近零，结果对阈值敏感。该检查无法判断颜色、语义及所有拓扑矛盾。
- co_diff 在扫描模型深度确定的 30 个有向视角对中，只保留同一表面点两侧都可见的位置，深度容差 0.01。按点汇总两侧前景标签不同的比例。covered 是同时为前景的比例，防止两侧都缺失被误判成功。rgb_l1 在八组方法共同覆盖的点上算归一化颜色差。以上均受真实形状和生成位姿偏差影响。
- true_iou 对照真实轮廓，CD 和 F@0.02 按既有相机对齐与尺度归一化协议计算。真实网格用于离线评测和参考渲染，真实目标深度仅 C 用于引导。

## 复查和复现

按[实验环境说明](../../README.md)准备原 pilot-v1 对照，保留原始 A、B、C 生成目录和 fusion48。以下命令在 experiments/reconstruction-1 执行。模型权重锁定在 four_weights.sh 中。

```bash
source code/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
P="$LAB/envs/geometry/bin/python"
Z="$LAB/envs/zero/bin/python"
bash code/four_weights.sh
"$P" code/four_way.py estimate
"$P" code/four_way.py fuse
"$P" code/four_way.py surface
for suffix in '' 2; do
  "$Z" code/four_way.py generate"$suffix"
  "$P" code/four_way.py mesh"$suffix"
done
for stage in refine anchor; do
  "$P" code/four_"$stage".py prepare
  "$Z" code/four_"$stage".py generate
  "$P" code/four_"$stage".py mesh
done
for ver in v1 v2 v3 v4; do
  "$P" code/four_views.py views "$ver"
  "$P" code/four_views.py mesh "$ver"
done
"$P" code/four_eval.py
"$P" code/four_audit.py
```

原始结果在 $LAB/results/pilot-v1/report/four-way。仓库包含其三份 CSV 和 96 张视图或网格拼图，前缀空、s、r、a 对应第 1 至 4 版，v 表示六视图，m 表示网格，数字依次为物体编号和种子。使用 Python 3、Node.js、rsvg-convert 及中文字体，可从仓库直接生成离线可切换对照图库。

```bash
python3 code/four_stats.py
preview="$(mktemp -d)"
cp results/four-way/figures/*.jpg results/four-way/four-scores.csv "$preview/"
node code/four_figures.cjs "$preview"
node code/four_detail.cjs "$preview"
node code/four_turtle.cjs "$preview"
node code/four_gallery.cjs "$preview"
echo "$preview/gallery.html"
```

数据来源为 [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3)，© Google LLC，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图表包含重渲染、缩放、拼版及局部标注。
