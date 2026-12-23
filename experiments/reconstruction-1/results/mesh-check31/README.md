# 3.1　哪些多视图错误会影响重建网格？

**判断时分开看两个问题。** 生成视图在给定相机和遮挡条件下能否对应同一套三维结构？重建出的结构和参考物体（GT）相比，部件数量、孔洞和连接关系是否正确？例如六张图都支持四腿，可以彼此一致，同时偏离原来的三脚凳。

## 在同一个物体上改变局部结构

![同一三脚凳的五组受控输入与网格](figures/controlled.png)

在 S10 的参考模型上绕竖轴旋转复制一条腿。保留相机、颜色、光照和全部原有几何，只在表中指定的视角使用四腿模型的渲染图。程序核对了未干预渲染与原参考的六张 RGB 逐像素相同。[查看五组完整输入，按表中顺序排列](raw/stress-input.jpg)。

| 显示第四条腿的视角 | 自下而上相对高度 20%、30%、40%、50% 的有效轮廓数 | F@0.02 相对三腿 GT | 观察 |
| --- | --- | ---: | --- |
| 无 | 3 / 3 / 3 / 3 | 0.5280 | 三条支撑 |
| V4 | 3 / 3 / 3 / 3 | 0.5204 | 未形成完整第四条腿 |
| V2、V4、V6 | 3 / 3 / 4 / 4 | 0.6358 | 多出的短腿在下方截面消失 |
| V1、V3、V5 | 4 / 4 / 4 / 4 | 0.5100 | 四个高度均出现第四个轮廓 |
| 全部六张 | 4 / 4 / 4 / 4 | 0.4896 | 一致的四腿输入，偏离三腿参考 |

第三行整体 F-score 上升，局部却多出残缺支撑。分数和结构检查应并列报告。受控结果说明部分视角的冲突能破坏这件物体的重建，效果取决于出现冲突的视角。这里使用人为构造的图像，不计入生成模型的自然失败案例。

## 真实模型输出与 GT 六视图对照

![三脚凳无引导生成与网格截面](figures/stool.png)

对同一 S10 改变 Zero123++ 的采样种子，42 和 2718 得到四条支撑，123、314 和 2026 得到三条。三条只表示数量匹配。单靠网格多出一条腿，无法断言生成视图彼此矛盾。

![三个支撑数量错误案例](figures/supports.png)

种子 42 下，S10、S36、S11 的支撑数分别由 3、3、5 变为 4、4、6。以 GT 渲染六张 RGB 送入相同重建流程，数量分别为 3、3、5。这一对照同时改变多种图像属性，不能单独确定原因，也不代表深度引导修复了问题。

![扫描物体的部件缺失、孔洞封闭与错误连接](figures/objects.png)

- G72 形状板由四组变成两组。参考图重建也存在底板破损。
- G61 环形底座中心区域的 11,277 条平行射线在原始网格和参考图重建中全部通过，在无引导重建中全部受阻。参考图重建仍有整体形变。
- G71 木槌与底座在无引导网格中连成一体。参考图重建得到两个连通分量。G10 玩具马一并保留在原始数据中。

## 范围与核查

这是针对性挑选的七个物体，含三个程序生成模型和四个扫描物体。11 次无引导生成、7 次参考图对照和 4 次额外干预共有 22 个不同的网格。表中 clean 复用了 S10 的参考图重建。案例用于分析现象，无法估计普遍发生率或修复率。

- 单图基线用 Zero123++ v1.1 无深度引导生成六图，36 步。重建统一用 FreeSplatter-O-2DGS、固定种子 42、半精度和 48 视角融合提取网格。已有结果只在输入摘要和配置匹配时复用。
- 沿用相机估计旋转，表面采样 50,000 点，以各轴 1% 和 99% 分位数做居中和最长边归一化，不做 ICP。CD 取双向平均最近邻距离的均值。截面统计设有最小轮廓阈值，断裂或粘连会影响计数，需结合网格多角度判读。
- [逐项结果和网格摘要](results.csv) · [输入与输出核查](raw/identity.csv) · [射线及连通分量](raw/checks.json) · [未标注对照图与数值](raw/) · [上一步的输入筛查](../zero-screen/pool.csv)
- 扫描模型来自 Google 的 [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3/objects)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用，图中进行了重渲染、拼版与标注。具体对象名见各 JSON。

### 对应论文实例

- [AR-1-to-3，ICCV 2025，图 5、7](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_AR-1-to-3_Single_Image_to_Consistent_3D_Object_via_Next-View_Prediction_ICCV_2025_paper.pdf#page=6) 分别展示 Zero123++ 对长椅的视图冲突和不同重建方法多出桌柜的问题。作者把额外柜体与对称先验联系起来，这个解释仍是推测。
- [Carve3D，CVPR 2024，图 1](https://openaccess.thecvf.com/content/CVPR2024/papers/Xie_Carve3D_Improving_Multi-view_Reconstruction_Consistency_for_Diffusion_Models_with_RL_CVPR_2024_paper.pdf#page=2) 并排展示生成视图和重建伪影。[补充图 7](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Xie_Carve3D_Improving_Multi-view_CVPR_2024_supplemental.pdf#page=4) 只改变狮子右前爪所在的一幅视图，检查 NeRF 对应局部的损坏。
- [MVGBench，ICCV 2025，图 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Xie_MVGBench_a_Comprehensive_Benchmark_for_Multi-view_Generation_Models_ICCV_2025_paper.pdf#page=2) 用校车说明逐张对 GT 的相似度与视图之间的一致性可以给出不同排序。

### 复查步骤

在已有实验环境的 chapter3 目录执行。依赖原始资产、无引导六图缓存、相机和预训练权重，仓库只保存分析材料。重建运行于 RTX A6000。

```sh
source env.sh
P=$LAB/envs/geometry/bin/python
D=$LAB/results/pilot-v1/report/mesh-check31
"$P" mesh31.py
"$P" mesh31_inspect.py
"$P" mesh31_stress.py
"$P" mesh31_check.py S10 S36 S11 G72 G61 G71 G10
"$P" mesh31_verify.py
"$P" mesh31_view.py "$D"
```

在本结果目录可用 Node.js 和 rsvg-convert 重新排版四张对照图。

```sh
node ../../code/mesh31_figures.cjs raw figures
```
