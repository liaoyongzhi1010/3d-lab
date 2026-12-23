# 第三章实验复核说明

打开 [图册](index.html)，按左右键切换图像。优先核对 [原始可见冲突](case_review.csv)、[实拍配对](real_pairs.csv) 和 [六组消融](summary.csv)。图册中的红框与局部裁剪来自指定机位，模型不读取这些标注。

## 统计口径

- 合成主实验仅用 W112 至 W123 的种子 42。repeat 用 W116 和 W118 的种子 42、123、2026，其中两组与主实验共用。共 16 个不同条件、6 种方法、96 次联合生成记录。A、B、C、D、G、E 的定义见 [表 3-4](README.md)。provenance.csv 提供输入及输出校验值。
- controls.csv 中有 12 组完整真值输入和 54 组人为缺柱输入。views.csv 对 162 组各列六个机位。novel.csv 对 162 组各列三机位和三个不透明度阈值。sensitivity.csv 进一步列出两把椅子的九种阈值组合。主设置为不透明度 0.5 和连通区域 90 像素。
- conflict 用共见真值表面上的前景分歧。unsupported 用生成轮廓的射线无支持率。数值均为比例。ycb.csv 的 err1 与 unsupported 定义相同。ycb_views.csv 包含 18 件实拍物体的 432 个视角。相同物体的两个种子为重复测量。
- paired.csv 为后者减去前者。joint 要求共见分歧降低、前景 SSIM 不降、新机位 IoU 上升。direct_joint 把第一项换成无支持率降低。仅主表对 12 件物体有放回重采样 5000 次，随机种子 4016。生成阶段的种子与统计重采样的种子分开。
- 早期 TGS 对照、GSO 船鞋均作图示，未加入新汇总。实拍组仅比较 A 与 B。不能将 YCB 轮廓改善次数解释为部件修复次数。

## 在既有 A6000 环境重跑

实验依赖服务器已准备的 visible31 输入、标称相机、real37 实拍图及 TGS 深度、预训练模型和两个 Python 环境。部分原始六图和两把椅子的固定深度与交换分支从旧结果中按哈希复用。仓库不包含权重、原始扫描或中间张量。以下顺序用于复核现有工作区。部分脚本会重写本轮派生数据，独立复现实验请使用工作区副本。

```bash
cd /home/3d-lab/chapter3
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$LAB/envs/depth35:$LAB/repos/ml-sharp/src:$PYTHONPATH"
P="$LAB/envs/geometry/bin/python"
Z="$LAB/envs/zero/bin/python"
"$P" story40_run.py prepare
"$Z" story40_run.py A
"$Z" story40_run.py BG
"$P" story40_calibrate.py
"$Z" story40_run.py CD
"$P" story40_truth.py
"$P" story40_recon.py
"$P" story40_measure.py
"$P" story40_extra.py mix
"$P" story40_extra.py geometry
"$Z" story40_extra.py full
"$P" story40_extra.py decode
"$P" story40_extra.py tables
"$Z" real37_generate.py B 42,123 arch brick chain clamp drill hammer handle lock mug peg plane pot rotor shears spatula spray wing wrench
"$P" story40_real.py
```

geometry 记录重复拟合的数值漂移。E 复用 G 的原始高斯投影表和 D 的深度条件。它没有重新计算校正后高斯的对应关系。控制变量核查在 story40_stats.py 中进行。

## 本地汇总与制图

从服务器 results/pilot-v1/report/story40 取回 W112 至 W123 下的 PNG、JSON 及根目录 CSV 到 experiment-preview/story40。实拍图另用 experiment-preview/real37/raw。前期例图依赖 den39/raw 与 tgs36/raw。需要 Python 3、Node.js、rsvg-convert 和中文字体。将 ycb.csv 和 ycb_views.csv 放到结果目录后从仓库根目录执行以下步骤。

```bash
C=experiments/reconstruction-1/code
R=experiments/reconstruction-1/results/story40
S=experiment-preview/story40
python3 "$C/story40_stats.py" "$S" "$R"
node "$C/story40_figures.cjs"
node "$C/story40_cases.cjs"
python3 "$C/story40_plots.py" "$R"
python3 "$C/story40_guide.py" "$R" "$S" 1bbadbe0a709c93a2fa404031648e85b6f9e2f21
```

最后一条命令生成本地 Markdown、HTML、实拍配对表和各节 XML，未调用飞书写入接口。
