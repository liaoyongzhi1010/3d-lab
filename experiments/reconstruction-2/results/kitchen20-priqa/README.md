# 厨房 19.87° 单帧监督筛选诊断

![质量图与几何分区](summary.png)

复用 kitchen20-v1 场景 21e794f71e31becb 的未遮挡视频，种子 123。相机从帧 0 到 70 有旋转和平移。这里只诊断固定机位的监督，不产生新的优化结果。此场景已经用于方法开发，不列入盲测。

[PR-IQA](https://github.com/Kakaomacao/PR-IQA) 分别将 Flash3D、ViewCrafter 的第 70 帧与真实首帧配对。使用官方 FeatureMetric、VGGT、DINOv2、LoftUp 和 PyTorch3D。两次独立估计几何，参考覆盖率分别为 71.24% 和 77.31%。不对单图做 min-max，直接用原始输出从 256×256 双线性插值回 512×320。跨图分差为探索性指标，未经校准。固定选择 V ≥ median(V) 且 V > A，先写入掩码和散列，再用同机位实拍离线核验。几何分区仅用于报告，来自既有原图前表面重投影。未覆盖区包含投影误差，称作新显露候选区。

[分区表](regions.csv) 中 coverage 分母为该区像素数，video_win 为所选像素中视频 RGB 平均绝对误差严格小于渲染的比例，平局单列。gain 为渲染误差减去视频误差，单位为 0–255 灰度级。matched 表示全图仅取视频最高分的相同像素数，不保证分区内等面积。high 和 better 分别只应用前一条件和后一条件。两处红框独立于几何分区。

- 全图规则选中 33,853 个像素，视频胜率 87.33%。仅取等量视频高分像素时为 92.18%，两个红框均无入选像素。
- 新显露候选区内部仅选中 879 / 48,313 个像素。入选部分的渲染和视频 MAE 分别为 51.89 和 35.36，整个区域分别为 42.07 和 56.78。
- [排序统计](rank.csv) 中两个分数与各自负 MAE 的全图 Spearman 相关为 0.001 和 0.472，分差与 gain 的相关为 0.229。AUROC 用分差预测视频是否更优，去掉误差平局。像素有空间相关，单帧结果不能外推到其他场景。
- 红框中时钟和椅背缺失。分数偏高也可能只是平滑区域。单独依赖分差无法保证几何正确或为大面积缺失提供足够监督。

## 复核

从专用实验根目录运行。使用第四章 flash 环境的 PyTorch 2.2.2+cu121、Python 3.10 和 xFormers 0.0.25.post1，PyTorch3D 0.7.8 单独解包。环境变量由 env.sh 设置。数据按原始实验目录放置，具体输入散列在 score.py。绘图使用 Noto Sans SC 可变字体。模型和实拍图不随代码分发。

```bash
source env.sh
P=code/ch4/code/priqa
mkdir -p envs/priqa cache/priqa
for dep in priqa loftup vggt dino; do bash "$P/sources.sh" "$dep"; done
for dep in priqa vggt dino; do bash "$P/fetch.sh" "$dep"; done
bash "$P/renderer.sh"
bash "$P/run.sh" partial score
python "$P/diagnose.py"
curl -fsSL 'https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/NotoSansSC%5Bwght%5D.ttf' -o cache/priqa/sc.ttf
python "$P/panels.py"
```

[partial.json](partial.json) 和 [score.json](score.json) 分别记录两阶段进程内耗时、PyTorch 分配和保留的峰值显存。两阶段串行执行，每次只处理一个目标和首帧组成的图像对。
