# 复核与复跑

在本目录打开 [index.html](index.html) 可离线阅读六节实验报告并切换 32 个样本与种子组合。下载 GitHub 仓库后在本地打开 HTML。所有面板均从 raw 目录的原始视图排版，红框和编号只作标注。

## 结果可追溯性

- samples.json 保存诊断、补充、复测及预先标记的冲突子集。tables/hashes.csv 保存输入、条件与输出哈希。manifest.sha256 对应服务器的 1,057 个原始文件。按既有 .gitignore，30 个 NPZ 仅存于本机和 A6000。GitHub 中的 PNG、JSON、汇总表和代码可独立完成统计复核。
- raw 下的 source.json 提供种子与参考图哈希，raw.png 为实际送入控制网络的六格 RGBA 深度图，confidence.png 为便于预览的量化显示。maps 下的 JSON 是完整精度的 6 × 40 × 40 置信度。每个视角的投影置信度先按 8 × 8 像素做平均再保存。
- A、F、T、P、GT、W 的含义见主文。Z 仅在 H05 关闭调幅以检查控制路径，输出与 F 哈希相同。cached-check.txt 记录独立复跑 H05 四组的 SHA-256。H05 成功逐字节复现不意味着其他设备、版本或所有种子都能逐字节复现。
- 图像评分使用同一个评估脚本重算。score_*.json 内的 views 每行表示当前视角及它与后一相邻视角的配对，V6 接 V1。err0、err1、err3 为三档容差的无支持率，err1_relaxed 只要求其他五张中的四张支持。delta.csv 的箭头由前组指向后组，差值始终为后减前。
- 检查顺序建议为图 3-1 编号、图 3-2 红框、图 3-5 配对变化和原始六格图。查看同一视角下的 TGS 深度、GT、错误对照 W 和生成图，不用平均数替代部件判读。

## 本地复算

使用 Python 3.9 以上版本、Node.js、librsvg 的 rsvg-convert 及中文字体。以下命令从结果目录运行。

```sh
python3 code/stats.py
node code/images.cjs
node code/charts.cjs
python3 code/reader.py
```

code/stats.py 校验 169 组六视图、逐视角分数、种子和哈希，复算各组均值及配对自助法分位区间。code/images.cjs 生成红框图和手工编号坐标，code/charts.cjs 生成流程图、配对图和错位对照。论文手稿不参与这些步骤。

## A6000 复跑

当前实验位于 /home/3d-lab/results/pilot-v1/report/chapter47。现有环境由 /home/3d-lab/chapter3/env.sh 提供。不会联网下载或训练，所有输出写入新建的临时实验目录。

```sh
bash reproduce.sh H05 X082
bash replay.sh
```

第一条直接使用深度条件与完整精度的权重图，默认仅 H05。通过 code/upstream 中的相机与预处理脚本加载现有 zero 环境和预训练权重，四组结果生成后才与原结果比较哈希。第二条运行整批投影、生成、相机错位和评分，依赖服务器上的 check01、final42、paired43 与 contour46 归档、GSO 资产及现有 Python 模块。运行成本高，重新预测三维高斯时可能存在数值差异。

依赖包括 TGS 的 model_lvis_rel.ckpt、DINOv2-base、Zero123++ v1.1、controlnet-zp11-depth-v1、gsplat、Open3D、MASt3R、DINO16、FeatUp、MEt3R 及 LPIPS AlexNet。仓库不含权重。早期方法可分别查阅相邻的 final42、paired43、reliability44 和 contour46 批次。
