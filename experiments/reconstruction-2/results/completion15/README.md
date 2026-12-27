# 栏杆与窗格的三维补全

沿用 [wide15 开发场景](../wide15-v1/README.md)及[上轮 T2](../structure15/README.md)。名单、相机、初始高斯、首帧监督和 120 步更新序列固定。书架、开放式厨房、客厅门洞全部保留，每景 3 个真实留出机位。三景均曾用于方法开发，不能从中估计独立测试集的泛化收益。

## 输入与对照

只用第 0 帧的一张真实照片。第一路是原来的 Flash3D 轨迹粗渲染条件视频。第二路把同一张图的前表面点云投影到相同相机，再作为 ViewCrafter 条件。每种条件各缓存一次，种子 123，扩散 50 步，25 帧，512 × 320，批量 1。复用了厨房已有点云条件视频。双路方法比原单段视频多一次推理，不增加真实 RGB 输入。拟合及结构检测代码只读取首帧、模型输出和相机。实拍参照图只在离线评分和拼图时读取。

| 记号 | 输入与优化方式 |
| --- | --- |
| A | 原始 Flash3D |
| B | 仅第一路，整帧等权 |
| PC | 仅第二路，整帧等权 |
| Pair | 同一机位的两路视频损失各占一半，整帧等权 |
| T2 | 上轮单视频增密与分频监督 |

## 开发记录

每次比较生成轨迹最后 6 帧的三维渲染与同机位验证图，三景共 18 帧。生成机位参与过视频监督，分开报告。PSNR、SSIM、LPIPS 均先在景内平均，再按三景等权。分区几何来自原始首层深度，在所有方法间固定。LPIPS 分区取空间图掩码均值，邻域可能跨过边界。

1. [沿视线放置](stage1_macro.csv)。对末帧深度在 65 个比例上检查首帧遮挡和视锥，选择最接近视频估深且通过检查的位置。两路视频在近处画面一致时加入前景点。仅凭一条平行边匹配的 Line 在厨房补出竖框，也引入了虚构绿植，在书架右侧还引入了不应有的窗户。新显露区 PSNR 只有 13.442 dB。
2. [成对边线核对](stage2_macro.csv)。要求两条近竖直长边同向、宽度与端点相近，同时在首帧可见的初始渲染里找到重复结构。比较方向、长度、亮暗对比和局部相关性。该步骤按轨迹自动执行，没有针对场景编号设置分支。
3. [复用可见纹理](stage3_macro.csv)。在点云视频中量出重复边线之间的位移，把同机位初始渲染里可见的邻格纹理平移到对应位置作为监督和高斯初始化。厨房的植物残影减少，但过大的取样范围会复制窗台下的物体。
4. [限制取样范围](stage4_macro.csv)。根据成对线段端点收窄转移区域。近景候选可向相机方向前移到初始渲染深度的 90%，此步通过真实首帧全图损失约束泄漏，不保证移动后每个点仍被遮挡。另比较了高频保留比例和视频结构损失。上述改动均发生在更新高斯之前或期间，留出结果来自优化后高斯的直接渲染。

[两路等权消融](matched_macro.csv)用于核对多用一段视频本身的作用。可见纹理迁移会引入重复图案先验，栏杆的姿态也可能沿用生成视频的误差。红框沿用原始分区的最大新显露面积窗口，未根据实拍误差选择。

## 固定方案的留出复核

第 4 轮中，Depth 在生成轨迹末段的全图 PSNR 最高，LPIPS 最低，原图 PSNR 为 38.13 dB。相比第 3 轮的 Copy，窗台重复物体减少。查看本轮留出结果前固定 Depth，仅额外导出 PC、Pair 作为对照。最终版本在预测近景位置综合两路生成视频的一致性，减弱与新增点竞争且投影放大明显的旧高斯。重复窗格采用第 4 轮的窄区域纹理转移。其他区域由第一路视频相对初始渲染的高频变化和衰减后的低频变化构造监督。首帧仍做全图监督，所有高斯共同优化，生成项系数为 0.5。与 B 相比同时改变了条件、增密和监督目标，本轮无法单独判断各项贡献。

每景 3 个留出机位，不在视频生成或拟合帧序中。A、B 逐景重新评分，三指标与上批记录差异均在 0.00002 以内。见[汇总](held_macro.csv)、[逐景](held_scenes.csv)、[逐帧](held_views.csv)、[配对差值和胜场](paired.csv)及[固定红框误差](crop.csv)。红框为 160 × 120 像素，其内可混有可见区和边界，与新显露掩码的统计范围不同。

| 组别 | 全图 PSNR ↑ | SSIM ↑ | LPIPS ↓ | 可见区 PSNR ↑ | SSIM ↑ | LPIPS ↓ | 新显露区 PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 17.490 | 0.64910 | 0.32690 | 18.558 | 0.67650 | 0.29132 | 14.797 | 0.57519 | 0.54482 |
| B | 17.515 | 0.66295 | 0.29801 | 18.888 | 0.68674 | 0.25644 | 14.284 | 0.59224 | 0.53016 |
| PC | 17.586 | 0.65110 | 0.31027 | 18.977 | 0.67875 | 0.26430 | 14.197 | 0.54516 | 0.56234 |
| Pair | 17.576 | 0.66201 | 0.30051 | 18.957 | 0.68618 | 0.25802 | 14.303 | 0.58409 | 0.53631 |
| T2 | 17.671 | 0.66456 | 0.29964 | 18.832 | 0.68922 | 0.26235 | 14.785 | 0.58701 | 0.50854 |
| Depth | 17.646 | 0.66306 | 0.29514 | 18.855 | 0.68958 | 0.26253 | 14.597 | 0.56924 | 0.45253 |

全图相对 B 的变化为 +0.131 dB、+0.00010、−0.00287，其中 SSIM 仅一景改善，整体接近持平。相较上轮 T2，全图 PSNR 和 SSIM 略低，LPIPS 较好。Depth 的原视角结果为 38.127 dB、0.99158、0.01012，原图 LPIPS 弱于 A 的 0.00880 和 B 的 0.00315。新显露区的 LPIPS 三景均好于 A 和 B，但 PSNR 三景均低于 A，平均 SSIM 也低于两组基线。当前证据支持部分结构外观的改善，几何位置仍有误差。

| 场景 | 全图 PSNR A / B / Depth | 新显露区 LPIPS A / B / Depth | 观察 |
| --- | --- | --- | --- |
| 窗框与书架 | 18.006 / 17.748 / 18.029 | 0.4047 / 0.4092 / 0.3993 | 近处竖杆部分显现，扶手高度及斜率仍错，背景透出。 |
| 开放式厨房 | 18.977 / 19.802 / 19.587 | 0.5756 / 0.5655 / 0.3526 | 左侧窗格出现，位置偏右，窗台附近有残影。贡献了大部分新显露区感知距离的下降。 |
| 客厅门洞 | 15.486 / 14.996 / 15.324 | 0.6542 / 0.6158 / 0.6056 | 天花板条纹仍在，灯具没有可靠恢复。 |

[开销](cost.csv)按阶段记录。第二路视频用时 86.2 至 91.6 秒，峰值分配显存 11,448 MiB。Depth 三景依次增加 29,679、14,930、37,223 个高斯，优化和保存平均 5.44 秒，最大峰值分配显存 535.5 MiB。分阶段统计不含全部预处理与排队时间。三景名单固定，均仅作开发复核，暂不扩充正式测试集。

## 复核

在 A6000 的第四章目录运行。依赖前两次留存的 wide15-v1 初值、原始视频、几何掩码、T2 及第 24 个运动机位的预测深度。训练阶段和留出图评分严格分离。四轮拟合程序版本依次为 5591e47、adb3355、b9dfdd7、d3d9b5b。最终版本兼容早期模式。

```bash
set -e
source env.sh
P=code/ch4/code
export LC_ALL=C OMP_NUM_THREADS=3
for n in 0 2 1; do
  flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python "$P/extend_points.py" points "$n"
  flock tmp/gpu.lock envs/video/bin/python "$P/extend_points.py" video "$n"
done
CUDA_VISIBLE_DEVICES="" python "$P/extend_rays.py"
CUDA_VISIBLE_DEVICES="" python "$P/extend_fit.py" prep
CUDA_VISIBLE_DEVICES="" python "$P/extend_lines.py"
CUDA_VISIBLE_DEVICES="" python "$P/extend_period.py"
flock tmp/gpu.lock python "$P/extend_equal.py"
flock tmp/gpu.lock python "$P/extend_eval.py" score matched A B PC Pair
flock tmp/gpu.lock python "$P/extend_fit.py" Ray Line Fuse
flock tmp/gpu.lock python "$P/extend_eval.py" score stage1 A B T2 Ray Line Fuse
flock tmp/gpu.lock python "$P/extend_fit.py" Repeat Solid Sculpt Retain
flock tmp/gpu.lock python "$P/extend_eval.py" score stage2 A B Repeat Solid Sculpt Retain
flock tmp/gpu.lock python "$P/extend_fit.py" Copy Crisp Front Blend
flock tmp/gpu.lock python "$P/extend_eval.py" score stage3 A B Copy Crisp Front Blend
flock tmp/gpu.lock python "$P/extend_fit.py" Core Sharp Shade Depth
flock tmp/gpu.lock python "$P/extend_eval.py" score stage4 A B Core Sharp Shade Depth
final=Depth
flock tmp/gpu.lock python "$P/extend_fit.py" export PC Pair "$final"
flock tmp/gpu.lock python "$P/extend_eval.py" score held A B PC Pair T2 "$final"
CUDA_VISIBLE_DEVICES="" python "$P/extend_report.py" "$final"
CUDA_VISIBLE_DEVICES="" python "$P/extend_views.py"
```
