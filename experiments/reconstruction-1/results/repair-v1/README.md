# Zero123++ 跨视图冲突修复 · 四个物体的案例实验

**在这四个物体上，全局三维引导改善了多数几何指标。逐步局部修复保留了更多未选中区域的原貌，但没有稳定恢复部件。** 种子 2026 的玩具马出现了一个反例。全局引导删除了本应保留的腿，跨视图轮廓冲突数却降到了零。

[12 次逐例对比](cases.csv) · [分组结果](summary.csv) · [36 条生成和网格评分](scores.csv) · [筛选记录](screen.csv)

## 典型案例

固定同一物体、输入图和种子。图中从上到下是无引导、全局深度引导、局部修复和扫描参考。红框来自无引导组。所有图都使用相同的相机列，最后两列是同一位置放大与网格渲染。第三行左侧白色表示更强的更新权重。

| 物体 | 选样图 | 复测图一 | 复测图二 | 重点检查 |
|---|---|---|---|---|
| 兔子车 | [42](figures/case-0-42-mesh.png) | [123](figures/case-0-123-mesh.png) | [2026](figures/case-0-2026-mesh.png) | 头顶的两只耳朵能否分开 |
| 粉笔盒 | [42](figures/case-1-42-mesh.png) | [123](figures/case-1-123-mesh.png) | [2026](figures/case-1-2026-mesh.png) | 盒体的棱角、顶面及提手 |
| 木偶家庭 | [42](figures/case-2-42-mesh.png) | [123](figures/case-2-123-mesh.png) | [2026](figures/case-2-2026-mesh.png) | 多个木偶之间的遮挡和鞋子 |
| 玩具马 | [42](figures/case-3-42-mesh.png) | [123](figures/case-3-123-mesh.png) | [2026](figures/case-3-2026-mesh.png) | 四肢在多个视角中的存在性 |

![玩具马种子 2026](figures/case-3-2026-mesh.png)

## 小样本复测

A6000 上运行 Zero123++ v1.1，每轮 36 步，深度 ControlNet 强度 0.5，FreeSplatter 以 48 个视角融合网格。未训练网络。新增 12 个物体的种子 42 基线，与 34 个已有物体的基线合并，排除前四版使用的四个物体。以两种灰底分割均检出的最大连续冲突区面积排序，仅对前四名做三组重建对比。筛选时不看目标深度、真值网格或修复结果。

下表只统计未用于筛选的种子 123 和 2026，同一批物体共 8 对。它们是种子复测，不是新物体泛化测试。

| 条件 | 留一轮廓 IoU ↑ | 共见点前景分歧 ↓ | 真值轮廓 IoU ↑ | CD ↓ | F@0.02 ↑ | F 提高 | 两种无支持率下降且 F 提高 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A 无引导 | .8215 | 33.73% | .5233 | .0687 | .2384 | — | — |
| repairG 全局三维引导 | .8524 | 25.28% | .5781 | .0623 | .2501 | 6/8 | 3/8 |
| repairL 局部修复 | .8283 | 33.41% | .5256 | .0674 | .2350 | 4/8 | 1/8 |

- 全局组在这 8 对中均提高了留一轮廓 IoU，降低了共见分歧。局部组在权重为零区域的平均 RGB 绝对改动为 0.00038，全局组为 0.01216，像素归一化至 0–1。该结果包含背景，无法证明语义正确。
- 玩具马种子 2026，灰底分割对应的无支持像素数由 411 降至 0，F 从 0.1956 升至 0.2485，但 V1 红框中的腿也消失。指标的联合改善仍可能来自删掉有效结构。
- 兔子车种子 2026，灰底分割与前景掩膜在基线上分别检出 0 和 4554 个无支持像素。灰底、阴影、分割或姿态偏差都能影响检测。无引导没有复现明显冲突的种子仍保留在统计中。联合指标不是人工判定的修复成功率。

## 三个模块

1. 从基线六视图用 Depth Anything V2 Small 预测相对深度，沿用[前四版](../four-way/README.md)的尺度对齐、遮挡检查和输入前景约束，得到共享三维表面及重投影深度。使用已知输入相机和透明前景。
2. 在 224³ 体素网格上核对其他五个视角能否共同解释某个前景像素。灰底阈值 12 和 20 均报告冲突时赋高置信度。结合更小投影容差及预测表面偏差构造局部权重。
3. 用同一深度条件和同一种子生成全局组。局部组在每个去噪步按权重融合当前潜变量和相同步的无引导轨迹。缓存基线复跑的平均像素误差需小于 1/255。额外轨迹回放有算力成本。

## 如何解读指标

评测在 256³ 网格上用灰底阈值 15 和独立的 rembg 前景掩膜分别核查三维支持，允许 3 像素轮廓膨胀和 1 像素回投影容差。reject、alpha 为两种无支持像素数，reject_rate、alpha_rate 分别按该组前景数归一化。joint 是两种冲突区域重叠的像素数。summary.csv 的 joint_wins 另指相对基线同时降低两种无支持率并提高 F 的配对数量。这是事后诊断，不等同于部件正确率。

loo 由其他五张图的视觉外壳投影计算。co_diff 用扫描参考的共见点，统计两张生成图的前景标签分歧。covered 为双方均覆盖的比例。后两项依赖参考形状，受到生成位姿偏差影响。iou、cd、fscore 分别检查真实轮廓与重建几何。单图与真值的差异、长短粗细、正常遮挡均不单独认定为跨视图矛盾。

## 研究依据与下一步

[InstantMesh，第 3 节和局限性](https://arxiv.org/pdf/2404.07191)使用 Zero123++，指出多视图不一致会影响最终三维，并提到灰底分割问题。[3D-Adapter](https://arxiv.org/html/2410.18974v1)将三维表示重渲染后反馈到去噪过程。其 Zero123++ 实验用训练过的模块，另有基于逐实例三维优化和现成 ControlNet 的免训练路线。[MIRROR，ICML 2025](https://proceedings.mlr.press/v267/xing25b.html)提出跟踪跨视图对应点、纠正特征的免训练方法。[论文中的图像条件基线](https://openreview.net/pdf?id=zQS9YryNHs)是 SyncDreamer、MVD-Fusion 和 VideoMV。它为技术可行性提供参考，不能当成 Zero123++ 六视图上的直接实验。[MVGBench](https://arxiv.org/html/2507.00006v1)讨论一致性与质量的权衡，其主评测排除了固定少视图的 Zero123++。

共享三维反馈已有先例。值得进一步验证的是冻结模型后，在出现冲突时区分“少数视图多画了”和“多数视图漏画了”。用原图证据及遮挡关系比较两种假设，在同一三维区域的所有可见视图同步修复，证据不足则保留基线。这一改进尚未实测。

## 复核

在 experiments/reconstruction-1 下运行以下命令，仅使用已保存的结果。图库生成器需要 Node.js。

```bash
python3 code/repair_stats.py
node code/repair_gallery.cjs results/repair-v1/figures
```

在已有 [pilot-v1 环境](../../README.md)、前四版预训练权重和相同 34 个缓存基线的服务器上，可依次重跑以下步骤。保留已完成的中间结果，脚本会跳过已有阶段。

```bash
source code/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
P="$LAB/envs/geometry/bin/python"
Z="$LAB/envs/zero/bin/python"
"$P" code/repair_pool.py assets
"$Z" code/repair_pool.py baseline
"$P" code/repair_screen.py
"$Z" code/repair_trace.py
"$P" code/repair_cases.py mesh A
"$P" code/repair_geometry.py
"$Z" code/repair_sample.py
"$P" code/repair_cases.py mesh repairG repairL
"$P" code/repair_export.py
"$P" code/repair_eval.py
```

原始对照图、红框位置与评分在 $LAB/results/pilot-v1/report/repair-v1。可在装有中文字体和 rsvg-convert 的环境用 repair_figures.cjs 对该目录排版。数据为 [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3)，© Google LLC，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。展示图做了渲染、缩放、并排比较和红框标注。
