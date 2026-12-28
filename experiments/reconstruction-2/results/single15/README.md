# 单图重建中的生成误差和新显露区补全

本目录记录 RealEstate10K 的单视频实验。全程仅对单个场景的高斯做测试时优化，不更新网络。每个场景有一张真实输入、已知相机和首帧可见的稀疏标定点。平移尺度需要这些标定点。预训练模型的来源与哈希见 [upstream.json](../../configs/upstream.json)，学习率见 [opt.json](../../configs/opt.json)。权重、生成视频、原始照片、逐步高斯与私有路径不随仓库公开。


## 独立测试结果

10 景、30 个留出机位，全部进入统计。指标为新显露内部的场景等权平均，PSNR 和 SSIM 越高越好，LPIPS 越低越好。边缘 F1 是 2 像素容差的辅助诊断。

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 边缘 F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| Flash3D A | 14.595 | 0.6286 | 0.6032 | 0.1061 |
| 视频等权 B | 15.095 | 0.6150 | 0.5920 | 0.1386 |
| 固定分区 C | 15.047 | 0.6103 | 0.5988 | 0.1298 |
| 门控 D | 14.706 | 0.6250 | 0.5996 | 0.1027 |
| 关键帧 K | 13.622 | 0.5441 | 0.5866 | 0.2568 |
| 监督图初始化 T | 14.681 | 0.6214 | 0.5837 | 0.0979 |

- [主表与七项消融](held_test_macro.csv)及[配对差值](held_test_paired.csv)显示，D 相对 A 的新显露区 PSNR 增加 0.111 dB，但相对 B 下降 0.389 dB。主比较的九项 [Holm 校正值](robustness.csv) 均大于 0.05。与只用颜色参考相比，D 在 9/10 景提高 PSNR，平均提高 0.194 dB。移除水平颜色外推后，新显露区三项均值反而均好于 D。
- [一次增密](held_capacity_macro.csv)使门控组的 LPIPS 降至 0.5850，PSNR 与 SSIM 一并下降。[关键帧颜色对照](held_key_macro.csv)与[直接目标初始化](held_target_macro.csv)展示清晰度和误差的取舍。T 相对 A 在 9/10 景取得更低 LPIPS，SSIM 却在 10/10 景下降。
- [相同初始化](held_matched_macro.csv)下 K 相对 SameB 的新显露区三项差值为 +0.843 dB、+0.0391、−0.0087，胜场分别为 8、10、7。[LPIPS 的配对区间](held_matched_paired.csv)跨过零。该结果支持门控可改善相同关键帧初始化之后的更新。完整方案未同时超过两项原始基线。
- [边缘诊断](edge_all.csv)显示 K 的召回率提高，但精确率从 A 的 0.499 降至 0.302。从 K 的相同初值做等权更新可得到 0.301 的 F1，高于 K 的 0.257。轮廓增多主要与初始化有关。[多容差复核](tolerance_macro.csv)是探索性分析，不能代替三项主指标。
- [生成终点的实拍复核](origin_macro.csv)显示，生成视频中 68.6% 的新显露区边缘在 2 像素内无实拍匹配。K 在同机位保留了视频中实拍支持而 A 未覆盖的 48.6% 边缘，也与视频未匹配边缘中的 52.3% 重合。T 分别为 1.6% 和 3.8%。该机位参与生成与优化，只用于追踪误差。边缘重合不能证明物体身份正确。
- [逐景分区汇总](comparisons.csv)、[图册索引（测试）](album_test.csv)、[图册索引（开发）](album_dev.csv)、[相机](cameras.csv)、[输入核验](input_audit.csv)、[耗时与显存](cost_summary.csv)和[复算核验](validated.csv)可交叉核查。图册按编号 01 至 10 为独立测试，11 至 17 为开发，18 至 20 为补充开发，主图固定使用最后一个留出视角，另两处留出角度也保留。图中绿色仅表示对应方法，不能据此判定成功。

## 为什么补全与实拍会不同

单张照片无法确定门洞后方究竟是走廊、卧室还是窗帘。同一段视频里多帧一致，可能只是各帧都用了同一错误解释。需要在生成机位和从未监督的留出机位分别检查。下列论文给出的证据各有范围。

- [Scene Splatter，算法 2 及表 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Scene_Splatter_Momentum_3D_Scene_Generation_from_Single_Image_with_CVPR_2025_paper.pdf#page=5) 利用渲染尺度判断重建质量，融合两类扩散结果，再逐段更新高斯。表 1 按相机运动范围区分容易与困难。本文等权优化只借用了单段监督设置，未复现原作的完整动量生成。
- [UAR-Scenes，图 1](https://openaccess.thecvf.com/content/ICCV2025/papers/Bose_Uncertainty-Aware_Diffusion-Guided_Refinement_of_3D_Scenes_ICCV_2025_paper.pdf#page=1) 用红绿框突出新显露区域的合理补全。该方法结合语义不确定性、风格对齐和增密。[表 1 与表 2](https://openaccess.thecvf.com/content/ICCV2025/papers/Bose_Uncertainty-Aware_Diffusion-Guided_Refinement_of_3D_Scenes_ICCV_2025_paper.pdf#page=7) 按视角跨度及内插、外推比较。它们没有把新显露区域的逐像素准确性作为唯一目标。
- [SynSin，表 1](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wiles_SynSin_End-to-End_View_Synthesis_From_a_Single_Image_CVPR_2020_paper.pdf#page=6) 在 Matterport3D 上用真实深度评估可见和不可见部分。此处 RE10K 的掩码来自首帧估深，所以也提供全图结果和边界结果。
- [GeNVS](https://arxiv.org/abs/2304.02602) 显式建模单图条件下多个可行的场景解释。[GenWarp](https://arxiv.org/abs/2405.17251) 结合跨视角注意力与自注意力，让生成模型学习何处继承输入、何处需要补全。
- [HAD](https://siyuhuang.github.io/papers/CVPR-2026-HAD%20Hallucination-Aware%20Diffusion%20Priors%20for%203D%20Reconstruction.pdf#page=2) 向稀疏多视图重建引入逐像素幻觉估计和多次条件采样。本文只有一张真实图和一段缓存视频，缺乏那些条件下的独立观测。不能把邻帧一致当作真实性证明。

## 划分与冻结

1. 七个先前看过的室内场景用于开发。按视角运动范围及首帧筛选，排除开发视频来源和早期分片中的同源视频。从 [39 个候选](pool.json) 里预选 [16 个室内场景与相机](scenes.json)。依序做深度重投影，要求每个留出机位的新显露内部占比至少 8%。前 13 个候选里有 [3 个不满足几何条件](coverage.json)，取 [前 10 个合格场景](chosen.txt) 后停止。所有 10 个场景都进入主表。名单与几何覆盖在提交 bf48f5b 中冻结。
2. 25 个机位包括真实首帧与 24 个运动机位。终点之前最后 3 个没有参与生成的机位作为真实留出，测试的是轨迹内插值。每景只生成一段 ViewCrafter 视频，使用首帧 RGB 和首层深度投影的点云条件。宽高 512 × 320，批量 1，逐帧自编码，50 步 DDIM，种子 123。主测试所有检查点和输入核查通过后才解码留出照片，评分脚本与拟合脚本分离。
3. D 的上限依据 [七景开发集](held_dev_macro.csv) 选择，冻结于 [lock.json](lock.json)。新显露区的 PSNR 和 SSIM 均不低于 A 的候选中，选 LPIPS 最小者，结果为 0.60。开发集末六个生成机位的实拍只用于 [离线分位诊断](sanity_macro.csv)。另有 [三景既有轨迹复核](held_extra_macro.csv)，这十个展示用开发场景均排除在独立测试以外。
4. 所有追加实验在十景测试实拍解码前分别锁定 [常规增密](capacity_lock.json)、[关键帧赋色](key_lock.json)、[相同初值的监督对照](matched_lock.json) 和 [直接目标初始化](target_lock.json)。它们是针对模糊现象的补充分析，不能替代原协议中 D 的主对比。禁止根据测试指标逐景挑选变体。每个场景的三个机位先平均，场景间等权。
5. 主表分区采用三角形深度重投影与深度缓冲。深度突变阈值 6%，再膨胀一个像素。空间 LPIPS 与 SSIM 的感受野会跨区。按场景配对的 10,000 次自助法只表示这批片段的波动。另报告符号翻转检验、九项 Holm 校正和轮流剔除单景后的均值范围。所有测试都只有一个生成种子，未测跨种子方差。

## 方法

- A 为未优化的 Flash3D。B 把同一段视频的 24 张运动帧整图等权作为目标。C 对可见内部与新显露内部分别用 0.08 与 0.60 的固定混合比例。D 用原图重投影、邻帧双向光流和参考颜色限制每个像素的比例。D 的监督图为 R + w(V − R)，边界保留 A。R 包含水平边缘颜色的平滑外推。这里先混合颜色再计算 L1 与 SSIM，不等价于对损失图乘权重。
- 主实验的 [代码](../../code/single_fit.py) 对 442,368 个高斯整体更新 120 步，逐步监督首帧及一个运动机位，移动机位项乘 0.5。每次 Adam 更新后，位置向初始值回移偏差的 7%。NoSrc、NoNei 分别关闭可见区、新显露区的核对。NoFlow、NoColor 将后者继续拆开。NoBase 更换混合起点但保留冻结分数。Prior 与 Self 分别只拟合颜色参考或初始渲染，不让视频像素影响目标。光流用 RGB 数组按 BGR 灰度系数转换。另按标准 RGB 重算 [开发集目标差异](gray_scenes.csv)，主测未改口径。
- Dense 只在末帧深度上做一次插点，所有组初始化颜色一致。K 系列在末帧新显露区的一张近似平面上插点，剔除可能遮住原图的点。KBase 用初始渲染颜色，KVideo 用原视频，KBand 减去全部低频色差，KHalf 即图册中的 K，减去一半。KTarget 即 T，直接用 D 的监督图赋色。所有组最终评价都来自优化高斯的直接渲染，图册不把视频粘到渲染结果上。SameB 和 SameC 从相同 K 初始条件开始，只改变后续监督。

## 复核步骤

实验依赖第四章独立环境。源码目录为 code/ch4/code，配置目录为 code/ch4/configs。准备可信来源的 RealEstate10K 分片 test0.torch 至 test10.torch、test.pickle.gz、pcl.test.tar 以及模型和依赖。env.sh 指定第四章根目录 R、缓存和 Python 环境。地标、输入和权重的读取路径见 prepare.py、facade_data.py、initialize.py。图中文字使用 cache/priqa/sc.ttf。主实验以外的早期补充开发轨迹可复用 wide15-v1 与 frontpoints-dev15-v1 缓存。

在**干净的独立实验目录**中操作。下列命令按阶段拆开，避免读入未锁定的实拍。已有锁、结果和视频时不重新抽样。需要重算分区时，用 g++ -O3 -std=c++17 -shared -fPIC code/ch4/code/zmesh.cpp -o cache/zmesh.so 编译。开发集准备过程见 [facade15](../facade15/README.md)。早期的 frontpoints-validation/pool.json 由 frontpoints_pool.py 构造。测试的 39 个候选来自 facade_pool.py。

```bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
Q=results/single15/reports
mkdir -p "$Q"
cpu() { CUDA_VISIBLE_DEVICES="" python "$@"; }

# 已具备七景的初始高斯、掩码与单视频缓存
bash "$P/single_dev.sh"
INDICES=0,1,3,4,5,7,8 cpu "$P/facade_eval.py" ref held
cpu "$P/single_score.py" dev 0,1,3,4,5,7,8 dev D_12 D_32 D_60 Prior_32 B_32
cpu "$P/single_sanity.py"
cpu "$P/single_gray_check.py"
bash "$P/final_prepare.sh"
cpu "$P/single_figures.py" audit
cpu "$P/single_freeze.py"
cpu "$P/single_capacity.py" lock
bash "$P/single_key_dev.sh"
bash "$P/final_video.sh"
# 可用 single_ready.sh 接续未完成的序列，只改变调度门槛
# 先启动补充对照的等待脚本，创建锁后再启动主测试
bash "$P/single_capacity.sh" & cap=$!
bash "$P/single_key_test.sh" & key=$!
bash "$P/single_matched.sh" & match=$!
bash "$P/single_target.sh" & target=$!
until test -s "$Q/key_lock.json" && test -s "$Q/matched_lock.json" && test -s "$Q/target_lock.json";do sleep 5;done
bash "$P/single_test.sh"
wait "$cap" "$key" "$match" "$target"
cpu "$P/single_figures.py" sheets
cpu "$P/single_diagnostics.py"
cpu "$P/single_edge_complete.py"
cpu "$P/single_origin.py"
cpu "$P/single_tolerance.py"
cpu "$P/single_bundle.py"
# 另需已有三景补充开发集及其留出照片
cpu "$P/single_gallery_extra.py" prepare
flock tmp/gpu.lock python "$P/single_gallery_extra.py" fit
cpu "$P/single_gallery_score.py"
cpu "$P/single_album.py" dev
cpu "$P/single_album.py" test
```

每个拟合进程使用同一把 GPU 文件锁。每景只加载一个高显存模型。前四段视频的峰值分配约为 11,448 MiB，等待资源时两次中止的是尚未加载模型的第五段等待任务。第 5 至 10 段采用 single_ready.sh，要求连续三次检查空闲显存达到 21,000 MiB。视频模型、输入校验和采样参数均与前四段相同。成本表不含排队时间，显存为单进程峰值分配，未计入他人使用量。

用仓库中的表和对应版本脚本也可以直接运行 `python3 code/single_bundle.py results/single15` 复核聚合、样本数、掩码面积、重复基线行和配对差异。该脚本只使用标准库。运行时建议在副本中生成复核表。
