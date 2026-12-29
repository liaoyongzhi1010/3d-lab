# 第三章实验复核与复现

本目录围绕单图共享三维先验、六视图生成和最终高斯重建整理。正文见 [图文版](README.md)。样本用于开发和诊断，未留出独立测试集。三个种子共享同一份前端几何，不能将它们作为独立的物体。

## 资料索引

| 需要检查的内容 | 来源 |
| --- | --- |
| 无引导 A 与固定深度引导 F | [六视图逐对](reference/rgb-pairs.csv) · [新机位逐对](reference/geo-pairs.csv) · [六视图区间](reference/rgb-stats.csv) · [新机位区间](reference/geo-stats.csv) |
| 同一物体在不同种子下的表现 | [78 对数据](stability/pairs.csv) · [逐物体](stability/objects.csv) · [统计定义](stability/notes.md) |
| 红框、局部判读与成功和失败样例 | [六视图和重建图](examples84.md) · [多种子](parts84.md) · [观察记录](parts84.csv) |
| 背面暗斑 | [五件玩偶的观察框](reference/regions.json) · [原始比例](reference/areas.csv)。dark60 以百分数记，至少 1.0 为阳性 |
| 完整三种前端几何配置 | [共同输入与首个种子](plan.json) · [各机位](depth-views.csv) · [配对统计](front-depth-stats.csv) · [摘要](depth-audit.csv) |
| 引导强度、机位对齐 | [控制变量](ablation/notes.md) · [配对统计](ablation/paired.csv) |
| 固定 F 图像的后端替换 | [三种后端](reference/backend-summary.csv) · [原始得分](reference/backend-pairs.csv) · [推理设置](../inspect80/protocol.md) |

## 固定项和因果边界

A 使用 Zero123++ v1.1，F 在相同参考图、种子及六个目标机位上加入预测深度。六幅 320 × 320 视图按行组成 640 × 960 画布。Zero123++ 与其匹配的 Depth ControlNet 在 FP16 下用 Euler ancestral 的 trailing 时间步间距，36 步，CFG 4，控制系数 0.75。生成图前景根据原评价程序提取。重建使用 U²-Net 分割、白底和 GeoLRM，按外部六视图与固定机位推理，关闭内部生成。新机位的前景按渲染透明度大于 127 判定。旋转位置编码与可变形注意力使用该实验已有 PyTorch 适配。没有对官方 CUDA 扩展做数值等价测试。

MEt3R 以相邻有向对 V1→V2 到 V6→V1 的六项平均计分，256 分辨率。LPIPS 使用 AlexNet 0.1，真值和预测按对应机位计算。另报轮廓交并比与新机位 PSNR。六机位等权，三个种子先在同一物体内平均，再按物体成簇重采样 20,000 次。区间为配对差的百分位区间。既有实验使用 inspect83 的归档统计，前端补充对照用固定随机数种子 8412。结果按 ID 等权，近似造型仍可能相关。未做多重比较校正。单种子前端对照与同一批数据上的多种子主实验分别解释。

SI 为多类别 Splatter Image，TR 为 TRELLIS-image-large 的高斯解码器，F 使用灰度 TGS。所有前端从同一 RGBA 输入出发，各自沿用其预处理。SI 需要裁剪与相机标定。TR 使用源图轮廓和外观寻找旋转、尺度及偏移，未使用目标机位的真值。前端配置差异也包含配准难度。TGS 使用已有几何，保存于同一服务器。各分支共用六个目标相机与 0.5 透明度阈值，先算相机 Z 的可见性加权平均，再将每个视角单独做前景最小最大归一化。三者的灰度图是控制图，禁止按灰度跨视角直接计算公制误差。

depth-views.csv 的 mae_shared 仅在真值和三个模型共同覆盖的像素上比较相机 Z。mae_overlap 分别在单方法与真值的交集上计算。hit05 为交集内绝对误差不超过 0.05 的像素数除以前景并集大小，属辅助量，0.05 是归一化场景单位。该表使用归一化前的浮点深度数据。深度真值按原始文件 SHA-256 验证，未馈入生成器。

## 复查与运行

纯统计与插图可从本目录重建，需 Python 3、NumPy、Pillow 和支持中文的字体。build84.py 在当前目录输出 Markdown、带图片的离线 HTML 与飞书 XML。Git 仓库仅存图表、数据和脚本，离线 HTML 和 78 组无损浏览图库在 Mac 第三章第 41 组目录。单页阅读版所用图片已嵌入，图库另需同级 gallery 目录。

```bash
python3 -B aggregate84.py depth
python3 -B boards84.py
python3 -B build84.py
```

在留有旧实验目录的机器上执行 aggregate84.py freeze 以重新检查原始 A/F 文件和 GeoLRM 六机位的 SHA-256。归档别名见同级 inspect65、inspect69、inspect70、inspect75、inspect77、inspect80 和 inspect83。只取 A 与 F，旧分支的其他结果不计入。gallery84.py 生成 78 组本地无损图库。ablation84.py 读取旧档 final42、contour46、chapter47，核对机位交换、原图和种子。stability84.py、parts84.py、examples84.py 分别复核物体级波动、局部判读与完整六视图。

GPU 复现依赖 A6000 上已有目录 /home/3d-lab/results/pilot-v1/report/inspect84、同级实验存档与 /home/3d-lab/chapter3 代码和已安装权重。仅有 Git 仓库无法独立推理。geometry 保存本轮使用的四个几何适配脚本副本。运行前核对同级 inspect75/env.sh、inspect77/env.sh、inspect72/pilot.lock 及各脚本依赖。保留同一把锁与低优先级执行，不并发抢占 GPU。脚本会跳过已完成样本，如需完整重跑应另建同级输出目录并保留原始记录。

```bash
bash front84.sh si tre
bash run84.sh
bash flat84.sh
```

front84.sh 从输入构造两套新的预测深度。run84.sh 首先对 X082-42 的 F 重放，与原图逐像素核对，然后按 queue.txt 生成 52 套 SI 和 TR 六视图并评分，提取 U²-Net 掩码、运行 GeoLRM，最后评价 6 个新机位。flat84.sh 按 flat-plan.json 运行 9 件物体的平坦深度对照，仅评生成结果，X214 使用 2026。取回结果时必须保留 runs、scored、geo 等相对路径，复核脚本无需载入 PLY。depth84.py 在服务器既有的几何 Python 环境独立运行，依赖浮点深度与真值归档。

