# 3.1 同一部件在不同视角中的结构冲突

先看中间两个生成视角，最后对照右侧真实视角。白色数字按每张图从左到右手工标注，便于计数。没有使用 GT 或深度条件生成基线六图。三组均固定 Zero123++ v1.1，种子 42，36 步。比较的是同一次生成的不同视角。

## W116　靠背少了一根立柱

![W116](figures/W116-compare.png)

V1 能辨认四根红柱，V5 只有三根。真实模型对应两图都有四根。无引导网格中只剩三根，用 GT 六图重建得到四根。[原始输入](raw/W116-42/input.png) · [原始六图](raw/W116-42/A.png) · [GT 对照](figures/W116-six.png) · [网格](figures/W116.png)

## W118　靠背间隙大面积封闭

![W118](figures/W118-compare.png)

V2 可见五根，V5 只有四根。两处 GT 可见六根。无引导网格的多根立柱粘连，已经很难逐根分辨。[原始输入](raw/W118-42/input.png) · [原始六图](raw/W118-42/A.png) · [GT 对照](figures/W118-six.png) · [网格](figures/W118.png)

## G17　实心挂片被重建成环

![G17](figures/G17-compare.png)

摇铃 V5 的橙色挂片出现空隙，V6 看起来连续。无引导网格出现通孔。斜视时可能遮挡孔洞，归入局部异常候选。[原始输入](raw/G17-42/input.png) · [原始六图](raw/G17-42/A.png) · [GT 对照](figures/G17-six.png) · [网格](figures/G17.png)

## 范围与重放

- 两把椅子是从 44 个合成输入中挑选的同类案例。G17 是此前筛查的 76 件 [GSO 物体](../zero-screen/pool.csv)之一。案例展示不代表失败率。单图存在遮挡，计数依据为两个可辨认视角及其 GT。两次重建都用 FreeSplatter-O-2DGS、48 视角融合。F-score@0.02 为整体表面指标。[测量记录](cases.csv)
- GT 六图来自真实模型，相当于替换整组输入。它提供诊断对照，不能作为改进方法的结果，也未隔离单个视角的因果贡献。另见[三脚凳干预实验](../mesh-check31/README.md)。
- 在 A6000 的 chapter3 环境下，加载 env.sh 后用 geometry 环境执行 `visible31.py assets`，zero 环境执行 `visible31.py 42`，geometry 环境执行 `visible31_eval.py W116 W118 G17`。G17 依赖已有扫描资产和基线缓存。可在本目录用 `node ../../code/visible31_figures.cjs raw figures boxes.json` 重绘，依赖 rsvg-convert 和中文字体。
- W116、W118 为程序化合成。G17 来自 Google [Google Scanned Objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3/objects) 的 BUNNY_RATTLE，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。图中包含渲染、裁切和标注。
