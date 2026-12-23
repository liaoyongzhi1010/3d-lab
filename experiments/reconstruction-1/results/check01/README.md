# 3.1　Zero123++ 的六视图是否能描述同一件物体

本目录是第一步的待核对记录。用浏览器打开 [index.html](index.html)，先看 [红框图](图表/01-主例.png) 和 [编号图](图表/00-局部对照.png)，再核对单张原图。实验仅有原版 Zero123++ v1.1 的无深度引导组。尚未比较 3DGS、固定深度或自适应引导，也没有据此推断重建结果。

## 怎么判断

同一行恰好对应一次生成。核对同一排部件时，先找固定边界，例如横梁或齿座的两端，再沿边界数清可分开的部件。忽略沿排列方向看过去的视图、重叠的脚、被物体本身挡住的把手和纯宽度变化。只要存在一种合理的遮挡解释，就不把它列入主例。这里采用人工观察，没有几何可见性真值。框与编号只用于复核，不表示跨视角的部件匹配关系。

|样本|可比位置|观察|MEt3R ↓|判断|
|---|---|---|---:|---|
|[X080](图表/X080-zoom.png) / W116|靠背立柱|V1 有 4 根，V5 有 3 根|0.3946|优先检查|
|[N24](图表/N24-zoom.png)|同排叉齿|V1、V5 有 5 根，V2、V4 有 4 根|0.1879|优先检查|
|[X082](图表/X082-zoom.png) / W118|靠背上横梁下方|V2 有 5 根，V5 有 4 根|0.3968|优先检查|
|[X106](图表/X106-zoom.png) / W98|球头柱|V1 有 6 根，V5 有 7 根|0.4207|补充|
|[N18](图表/N18-zoom.png)|长椅立柱|V1 有 7 根，V5 有 6 根|0.3602|补充|
|[X214](图表/X214.png)|玩具马后腿|V1、V4 的腿向下延伸，V2、V5 侧面在相应区域出现大片背景|0.3098|姿态和肢体对应仍待确认|
|[X012](图表/X012.png)|圆凳|输入可见 3 条，V2 和 V4 都有 4 条|0.3584|输入保真疑点，排除|
|[X062](图表/X062.png)|圆凳|V4 两条前腿下方都露出了后腿末端|0.4335|遮挡，排除|

五个计数案例来自合成输入，便于检查规则排列的部件。两把红色椅子是此前已知的例子。玩具马属于存档 thin 集合的 Breyer_Horse_Of_The_Year_2015。以上是有目的地筛选的诊断样本，无法据此估计自然图像失败率或算法修复率。既有狮子示例不属于这里的实验输出。杯把转到背面也可正常消失，本轮未列为主例。

## 统计口径

- 新增 N01 至 N48 共 48 次生成，含不同输入角度与种子，不代表 48 个独立物体。N01 至 N36 涵盖六种合成物体，N37 至 N48 进一步改变三脚凳的输入方位和种子。保留全部 48 组，含生成正确、共同错误、遮挡和难以确认的情况。并未将未入选的样本自动标为负例。
- 另从存档中取出六组 X 样本，单独列示。共 54 组、324 个相邻视图对。每次生成有 6 对，按 V1→V2、V2→V3、V3→V4、V4→V5、V5→V6、V6→V1 的顺序评估。人工选择的两个可比视角有时不相邻。整组分数与红框计数的范围不同。
- [MEt3R](https://github.com/mohammadasim98/MEt3R) 使用估计的几何对应，把两图的特征放到可比较的区域，再度量它们在重叠区域中的差异。分数越低通常表示对应区域越相容。这里用全部未画框的 RGB，缩至 256²，MASt3R、DINO16、FeatUp、余弦距离，记录重叠掩码占整图的比例。先对每组六对等权平均，再对 48 组新增样本等权平均，得到 **0.3172**，组分数中位数 **0.3389**。未混入 X 样本。重叠区域、背景和部件大小会影响分数。用该指标作辅助观察，不设阈值筛掉失配。
- N24 的 V1→V2 得分为 0.1566，V4→V5 为 0.1279，两对都存在叉齿计数不同。相反，X062 的组均值较高，常规遮挡仍能解释腿数变化。后续同一物体同一随机种子的不同方法应使用同一对照位置。消除数量冲突与恢复正确数量须分别核对。此阶段未做 GT 对齐，未计算 LPIPS。

## 核对文件

- [review.csv](review.csv) 记录八组人工判断、种子和复跑误差。[cases.csv](cases.csv) 记录全部 54 组的来源、种子、步数、哈希和均值。[pairs.csv](pairs.csv) 记录逐对分数与估计重叠比例。
- `cases/ID` 内的 input.png 为原始物体输入，reference.png 是实际传给管线的 RGBA 输入。views.png 是未标注原始输出，宽 640、高 960。V1 至 V6 按从左到右、从上到下排列，每张 320²。已对照原始拼图逐像素核验 324 张切片。
- `code/annotations.json` 是人工标注。box 按视图号记录单图内 [左, 上, 宽, 高] 像素，marks 是编号中心坐标。复跑及评分直接读原始数据，不读这些标注。
- `复跑/ID` 保留 8 组同种子复跑结果和环境记录。N18、N24、X214、X012、X062 逐像素相同。X080、X082、X106 的 RGB 通道平均绝对差为 0.03938、0.03306、0.03541，最大通道差为 14、5、10，像素取值范围为 0 至 255。原始图和复跑图分别保存，不能保证在任意硬件上逐位一致。
- 在目录内运行 `python3 -B code/verify.py`，可离线检查哈希与汇总。使用 `python3 -B code/tables.py` 重建表格和入口，使用 `node code/figures.cjs cases 图表` 重新排图。后者使用 Node、rsvg-convert 和中文字体，字体随平台变化。重排请在副本进行。

## 在实验机复跑

模型、权重和环境沿用 A6000 机器的 /home/3d-lab。下例从本目录执行，结果写入新建的独立目录。仅复跑一组时，把 cases/* 换成 cases/N24。运行时直接使用归档的 reference.png，确保预处理与当时一致。

```bash
set -eu
BUNDLE=$PWD
source /home/3d-lab/chapter3/env.sh
cd "$BUNDLE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$LAB/envs/metrics41:$LAB/repos/met3r:$LAB/repos/FeatUp:$LAB/envs/depth35:$LAB/repos/ml-sharp/src:${PYTHONPATH:-}"
Z=$LAB/envs/zero/bin/python
P=$LAB/envs/geometry/bin/python
OUTPUT=$(mktemp -d "$LAB/results/pilot-v1/report/check01-audit.XXXXXX")
(cd "$LAB/checkpoints" && sha256sum -c "$BUNDLE/code/weights.sha256")
"$Z" code/check01_replay.py --out "$OUTPUT/replay" cases/*
"$P" code/check01_score.py --out "$OUTPUT/scores" cases/*
```

若直接用服务器上本次的原始数据，脚本放在 /home/3d-lab/chapter3，数据放在 /home/3d-lab/results/pilot-v1/report/check01 下的 new/N24 或 old/X080 等子目录。check01_input.py 和 check01_stool.py 记录合成输入设计。独立重建输入时将 LAB 临时指向空工作目录，用几何环境运行前者以及后者的 --prepare 选项，避免改动归档。推理仍用 check01_replay.py 和归档的 record.json。

**环境**　NVIDIA RTX A6000，Python 3.10.12，CUDA 12.1，PyTorch 2.4.0，diffusers 0.20.2，transformers 4.29.2，NumPy 1.26.4，Pillow 11.3.0，accelerate 0.25.0，safetensors 0.8.0。合成输入用 Open3D 0.18.0 和 trimesh 5.2.5。模型采用 FP16，EulerAncestralDiscreteScheduler，trailing，36 步，未加载深度 ControlNet。权重未打包。

|来源|固定版本|
|---|---|
|sudo-ai/zero123plus-v1.1|36df7de980afd15f80b2e1a4e9a920d7020e2654|
|sudo-ai/zero123plus-pipeline|983e66d28a3637ddd8e3e2fd8165cdff32230872|
|MEt3R|ee0e1752898559e1a3e85e2e151d3edeb9b55f73|
|FeatUp|6b5a6c0e91f75e69194807128dcbc39c3084a30d|
|DINO|7c446df5b9f45747937fb0d72314eb9f7b66930a|
|naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric|06e7259f34c3060f322df5cb0c7b9094f57e41fc|
