# 复核说明

本目录为第四章 20° 结构专项实验。数据是 RealEstate10K，场景按首帧及初始渲染中可观察的结构困难选择。六个新场景用于专项验证，不能估计数据集上的平均收益。早先看过结果的十个场景只用于诊断。晚些筛出的七个书架、柜面与楼梯候选只做了初始化，未纳入这六景。

## 数据边界

- [choices.json](choices.json) 固定六景、相机、取景框及未覆盖占比。[aux.json](aux.json) 是同六景约 18° 的第二留出机位。[lock.json](lock.json) 指定主方法 Joint、19 组及关键脚本摘要，生成和拟合不读取留出 RGB。六景所有检查点生成后，用保存的场景重渲染约 20°，要求逐通道最大误差 ≤1/255，再核对 18° 与 20° 的图像摘要，才解码实拍作评价。
- 每景只输入一张真实 RGB，使用已知相机参数和数据集首帧关联的稀疏三维点标定平移尺度。这里有外部相机与尺度信息。源图宽 568、高 320，中心宽 512。Flash3D 用扩宽输入和填充初始化，保留同一张照片的左右各 28 列。W 是该公共初始化。生成和评价输出均为 320×512。所有组的初始相机、裁剪和坐标系相同。
- 首帧彩色点云沿已知运动插值投影，首帧用真实 RGB。ViewCrafter_25_512 生成一段 25 帧视频，种子 123，50 次 DDIM，首帧独立保留，后 24 帧用于伪监督。目标相机位于 23、24 号合成机位之间，0 号为首帧。图中视频列取 24 号，所有同机位重建列均来自三维渲染。
- 不公开原始视频、照片、权重及场景文件。照片和伪帧仅在用户指定空间展示。服务器保留逐步轨迹、参数和缓存。provenance.csv 是输入条件、渲染参照及缓存的摘要。

## 实验组和消融

1. W 为 Flash3D 初值。Uniform 在真实首帧全图监督下对 24 帧等权优化五遍，120 步。Equal144 同样重新启动优化器，再用 24 帧各优化一步，控制更新次数。使用 0.8 L1 + 0.2 (1−SSIM)，原图项系数 1，生成项 0.5，学习率见 [opt.json](../../configs/opt.json)。优化整场景的位置、旋转、尺度、不透明度和颜色，每步把位置向本阶段初值拉回 7%。冻结网络和相机。
2. Joint 从 Uniform 出发。利用首帧向末帧投影的孔洞和孔洞附近低投影密度区域确定补点范围。对每条候选射线在原局部深度的一定范围内选取首帧不可见的位置。用当前渲染的平滑结果作为底色，补入可见区中位数校色后末帧的 0.7 倍高频和每通道限幅 0.05 的低频差。补点后再优化整个场景 24 步，伪监督只覆盖末帧的选定区域，真实首帧仍全图监督。整个方案不使用实拍留出图选择像素。
3. NoInsert 保留同样的局部末帧监督，去掉补点。Simple 补点后不做 24 步优化。Deblur 对弱支持处部分旧点衰减后再补点和优化。Clean 使用校色视频直接赋色并衰减部分旧点，未做末尾 24 步，和 Joint 之间同时改变多个因素。Ray 为保守对照，其他组是探索性结果。任何按本表重新选择的参数均需再用独立数据验证。

## 统计口径

- main 为约 20°，secondary 为约 18°。outer 为留出相机，source 为输入相机。full 为全图，visible 为首帧中心裁剪可重投影的内部，unseen 为中心和宽图均未覆盖且避开边界的内部，original 只要求中心裁剪未覆盖，edge 为中心投影边界。由估计深度和 z-buffer 得到的掩码是几何近似。可见和未覆盖内部没有覆盖所有像素。
- 每景先算指标，六景等权平均。局部 SSIM 与空间 AlexNet LPIPS 都在整图推理后按掩码平均，存在邻域影响。全图使用全图指标。paired 是主方法减对照，按景重采样 10,000 次的百分位区间仅供小样本描述。wins 里的 all_three 只比较 W、Uniform。时间表为各阶段中位秒数和组内最高分配显存，合并变体的耗时不能当作单个方法耗时。
- prior 表在光流近似对齐后共同有效范围内比较。Video 用 23、24 号帧间光流近似半步对齐并校色，Raw 是近邻帧。误差包含相机漂移和配准残差。edge 表采用 1、2、4 像素容差，默认 2 像素。availability 统计初始缺失的实拍边缘中有多少可在视频附近找到。recovery 限定于这部分可匹配边缘。unmatched_transfer 统计视频有、实拍与 W 均无匹配边缘的像素中，渲染出现邻近边缘的比例。二者分母不同。
- specificity 补充诊断只在远离 W 边缘的未覆盖内部。matched 是缺失实拍边缘位置落入候选边缘邻域的比例，area 是该邻域覆盖整个分析区域的比例，excess 是两者之差。precision 从候选边缘反查实拍邻域。least_stable 和 most_stable 依据视频相邻帧稳定性在每景候选边缘上分四等份，分别统计最低、最高一组的匹配比例。候选边缘不足四个像素或无缺失边缘时无法分四组，专项表内 n 另列有效景数，主表保留全部六景。该分析只检验空间接近，不能证明语义或几何正确。

- bias 为离线颜色与对齐诊断。raw 代表原始近邻视频帧，flow 只做半步运动补偿，colour 只减去与可见区域投影的逐通道中位差，both 两步都做。校色参数来自首帧投影，实拍只用于最终计分。与 Joint 拟合时以宽图初始化渲染为色彩参照的实现有所区别。

## 运行顺序

以下命令依赖第四章服务器的 env.sh、Flash3D 和 ViewCrafter 环境、RealEstate10K 元数据和旧项目缓存。命令描述原始执行顺序，用于复核。清单为只写一次，复核现有结果时直接读表。重新筛选的编号受已有历史清单影响，须按 choices.json 核对场景 ID。需要独立空白实验目录复现，避免覆盖已锁定记录。

```bash
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
cpu(){ CUDA_VISIBLE_DEVICES="" python -u "$@"; }
gpu(){ flock tmp/gpu.lock python -u "$@"; }
sed 's/quiet=quiet+1 if free>=25500 and util<85 else 0/quiet=quiet+1 if free>=21000 else 0/' "$P/final_video.py" > tmp/sweep_engine.py
cpu $P/detail20_fetch.py 11 35
cpu $P/detail20_new.py
cpu $P/detail20_cohort.py setup 30 32 78 08 13 25 38 41 60 69 06 12 29 51 54 79
gpu $P/detail20_cohort.py init
cpu $P/detail20_fetch.py 35 60
cpu $P/detail20_more.py
cpu $P/detail20_run.py add 29 2 23 19 27 28
gpu $P/detail20_run.py init
cpu $P/detail20_run.py freeze 102,white_stairs,0,85 123,stairs_kitchen,352,75 38,shelf_kitchen,352,54 30,wood_stairs,20,46 78,pantry,18,65 13,window_kitchen,352,44
bash $P/detail20_train.sh
cpu $P/detail20_ref.py select
gpu $P/detail20_lift.py pilot
cpu $P/detail20_score.py pilot
gpu $P/detail20_anchor.py pilot
cpu $P/detail20_anchor.py score
cpu $P/detail20_prior.py pilot
cpu $P/detail20_edges.py pilot
cpu $P/detail20_specificity.py pilot
bash $P/detail20_final.sh
cpu $P/detail20_edges.py main
cpu $P/detail20_specificity.py main
cpu $P/detail20_gallery.py
cpu $P/detail20_sequence.py
cpu $P/detail20_bias.py pilot
cpu $P/detail20_bias.py main
```

