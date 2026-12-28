# 已知相机下的 20° 单图监督实验

## 先确认评测口径

本目录是 [15° 视频的外推诊断](../review20)和[宽首帧实验](../widthpad)之后的一项独立补充。目标相机在新合成轨迹之内。模型已知相机运动，每景输入同一张首帧，只有第一帧稀疏点用于对齐尺度。测量帧的 RGB 不进入生成、校色、插点和场景优化。

- [原七景开发清单](dev20.json)中四景具有约 20° 机位，用于选择方法。文件名前缀 training 指这四景在冻结后的复算，未训练神经网络。dev 单独出现时是候选诊断。
- 原九景复核沿用原来的 20° 相机，包含转场问题。已知房间不能当成全新测试。文件名前缀为 review。
- [结构组登记](structure.json)记录从 22 个新候选中按首帧内容选出的九景。宽图投影后未覆盖内部达到 5% 的六景全部纳入。结构组为针对性挑战集，不能代表随机室内场景。[另一个角度](sf18.json)列出同一六景在约 18° 的额外相机。
- [选择记录](decision.json)保存程序摘要、原有基线和实际选用的配置。先在开发集试验多种方案后固定，开发领先不属于独立验证。[视觉对照](visual.json)单独固定，保留原方法。新增来源筛选只解码原图，查看过第 04 景生成视频末帧。先渲染新增组 14 路结果再解码实拍。视觉对照用预先固定的实现另行复算。

## 方法与对照

相对旋转向量、相机中心及内参插值比例依次为 j/23.5，j 为 0 至 24。每景按全宽首帧彩色前表面条件运行一次 ViewCrafter_25_512，种子 123，50 步 DDIM，启用逐帧自编码。优化使用相同的 24 个运动机位与真实宽首帧，Adam 120 步，位置回移率 0.07，图像损失为 0.8 MAE 与 0.2 的 1−SSIM。辅助图像损失系数 0.5。所有组在同一 512×320 相机下评价，掩码固定。增密额外引入高斯，等容量颜色消融锁定增点位置与数量。实现和论文之间的区别见 [Scene Splatter](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Scene_Splatter_Momentum_3D_Scene_Generation_from_Single_Image_with_CVPR_2025_paper.pdf) 和 [UAR-Scenes](https://openaccess.thecvf.com/content/ICCV2025/papers/Bose_Uncertainty-Aware_Diffusion-Guided_Refinement_of_3D_Scenes_ICCV_2025_paper.pdf)。

| 代码 | 定义 |
|---|---|
| W | 同一宽首帧的 Flash3D，491,520 个高斯 |
| Uniform | 同一生成视频逐帧整图等权优化，自行实现 |
| Zone | 可见内区估计逐通道中位偏移并校色，未覆盖内部采用生成图，其余保持 W |
| Blend | Zone 与 W 各占一半，颜色先混合，再计算损失 |
| Key | 在末帧未覆盖区先放入视频颜色的高斯，再按 Zone 联合优化 |
| Ours | 对 Blend 拟合后的场景一次补点，底色取平滑渲染与首帧行均色，细节取门控视频残差 |
| NoPrior / NoDetail | 分别去掉底色中的首帧行均色和新增点的高频残差。两组都保留 Blend 的视频优化 |
| Fixed | 逐像素乘积替换为未覆盖区均值 |
| NoFlow / NoAgree / NoSize | 分别把光流、颜色一致性和尺度需求单项替换为对应区域均值 |
| Copy / Paste | 等容量写入优化后渲染或校色视频 |
| Direction / Shape / Rail | 补充对照。局部方向筛选、增强更宽频带、检测到双扇矩形结构时启用对称延伸，否则沿用 Shape |

Ours 使用位于末帧的近似深度平面。新点必须落在首帧外或估计的前表面后。底色为 84% 平滑渲染与 16% 平滑的首帧行均色。细节为 0.75 倍视频高频残差乘以光流稳定性、与粗渲染的颜色一致性和尺度需求。尺度需求取透射率与相对可见区第 90 百分位的尺度超额中较大者，截断至 [0,1]。尺度通过三轴最大尺度乘等效焦距除以深度得到近似屏幕半径，省略各向异性方向。高斯平滑标准差为 2 像素。具体公式以 [代码](../../code/key20_color.py) 为准。新点直接写进三维表示，不对评价图像作后处理。

## 可复核性

数据和模型留在独立实验目录。运行前需已有 widthpad 和前置数据。脚本使用同一把 GPU 锁。以下按依赖顺序列出，实际运行时 CPU 任务可与 GPU 串行队列并行。声明的相机与锁文件独占创建，已完成的实验请勿重新运行登记和抽样步骤。

```bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C WIDTH_PROTOCOL=padded
P=code/ch4/code
D=results/key20
cpu() { CUDA_VISIBLE_DEVICES="" python -u "$@"; }
gpu() { flock tmp/gpu.lock python -u "$@"; }
cpu "$P/key20_data.py" select
for s in dev test; do gpu "$P/key20_data.py" "$s"; done
gpu "$P/key20_fit.py"
cpu "$P/key20_score.py"
bash "$P/key20_video.sh" dev test
bash "$P/key20_sweep.sh" dev test
cpu "$P/key20_pool.py"
cpu "$P/key20_cohort.py" setup
gpu "$P/key20_cohort.py" init
bash "$P/key20_fresh.sh"
cpu "$P/key20_ref.py"
for s in dev test; do cpu "$P/key20_trust.py" "$s"; done
gpu "$P/key20_guard.py" render
cpu "$P/key20_guard.py" score
cpu "$P/key20_weighted.py" flow
for mode in weighted size polish color; do
    gpu "$P/key20_${mode}.py" dev
    cpu "$P/key20_${mode}.py" score
done
cpu "$P/key20_final.py" freeze
for mode in edges sparse; do
    gpu "$P/key20_${mode}.py" dev
    cpu "$P/key20_${mode}.py" score
done
cpu "$P/key20_visual.py" freeze
bash "$P/key20_final.sh"
bash "$P/key20_visual.sh"
cpu "$P/key20_verify.py"
# 以下为事后归因对照
for mode in post ray; do
    gpu "$P/key20_${mode}.py" run
    cpu "$P/key20_${mode}.py" score
done
cpu "$P/key20_review.py"
cpu "$P/key20_audit.py"
```

每个宏平均先场景内平均，再按场景等权。paired 文件按场景作差重采样一万次。区域 LPIPS 来自空间图，感受野跨界。轮廓指标按双向两像素容差计算，不能判断物体类别是否与实拍相同。可信度分位诊断先以半步光流将视频近似对齐，三维指标始终在真实相机矩阵下计算。表格中的 outer 表示原 20° 机位在旧轨迹之外，沿用历史代码命名。针对这里的 25 帧新轨迹，它在两个末端生成视角之间。

## 观察结果与适用范围

主方案在[已知九景](review_macro.csv)的未覆盖内部三项均值领先，在[新增六景](structure_macro.csv)的 PSNR、SSIM 低于视频等权。下表取后者约 20° 未覆盖内部。相邻角度和整图另见 [18° 复核](check18_macro.csv)、[原图](structure_source_macro.csv)和各组的 views 文件。所有行对应相同的六个场景。

| 方法 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| W | 14.716 | 0.5458 | 0.6409 |
| Uniform | 15.022 | 0.5587 | 0.6291 |
| Ours，预先固定 | 14.777 | 0.5543 | 0.6176 |
| EqualLocal，事后诊断 | 15.047 | 0.5629 | 0.6156 |

[补充对照](post_structure_macro.csv)中的 EqualPlus 在等权场景上应用原规则，EqualBase 额外去掉视频残差，EqualLocal 则从 EqualPlus 去掉首帧同行颜色，PlainPlus 在初始场景上直接补点。[射线布点](ray_structure_macro.csv)在等权场景上同时改变候选范围、深度和尺度，依次比较局部细节、增强视频和直接写入视频。它们均使用相同缓存，查看主结果后才设计。没有用补充结果替换原先的冻结方案。

[配对区间](supplement_paired.csv)中 EqualLocal 相对等权提升 0.0250 dB，95% 场景重采样区间为 [−0.0207, 0.0688]。相对等权的 SSIM 和 LPIPS 各赢六景，[逐景三项同时胜两基线](supplement_wins.csv)为 2/6。已知九景 PSNR 仍低于等权。单景的段落、图像与表格各有侧重，此处不能推断模型已恢复真实物体。[计时统计](time_summary.csv)不含排队与离线计分。[文献和误差诊断](evidence.md)说明生成监督的限制。


服务器的 `results/single15/review/cameras.json` 与仓库的 [review20/cameras.json](../review20/cameras.json) 对应同一份相机登记，文件摘要已核对。
