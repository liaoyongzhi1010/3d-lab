# 终点以外约 20° 的真实机位与分频监督审查

十景内插和九景外推均未出现同时在新显露内部三项均值超过 Flash3D、视频等权的完整方案。保留 D 为原主对照，T 为一次增密的简化方案，分频 F 仅作为消融。对比组的全部结果见 [内插](held_recheck_macro.csv) 与 [外推](held_outer_macro.csv)。

| 新显露内部，外推 9 景 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 边缘 F1 ↑ |
| --- | ---: | ---: | ---: | ---: |
| A Flash3D | 13.998 | 0.6460 | 0.6557 | 0.0836 |
| B 视频等权 | 14.776 | 0.6404 | 0.6468 | 0.0957 |
| D 分区门控 | 14.300 | 0.6442 | 0.6523 | 0.0836 |
| K 关键帧 | 13.487 | 0.5819 | 0.6310 | 0.2041 |
| T 监督图 | 14.169 | 0.6371 | 0.6302 | 0.0809 |
| F 分频 | 14.065 | 0.6176 | 0.6521 | 0.0828 |

[同九景配对](same_nine.csv)中 T 的外推 LPIPS 分别在 8 景、6 景优于 A、B。T 的 SSIM 仅在 1 景优于 A。K 的[未匹配边缘](edge_macro.csv)为每景 1,234 个像素，A 约为 199 个。全频率混合的 LPIPS 可低至 0.6260，但 PSNR 与 SSIM 也下降。光流修正的[配对结果](held_gray_paired.csv)显示新显露区变化约为 +0.00033 dB、−0.000010 和 −0.000185。小幅变动不足以解释主要差异。

原片逐帧检查发现第 09 景长桌餐厅的 104 帧已含转场叠影。保留原机位。事后[逐一去掉一景](outer_leave_one_out.csv)发现，去掉 09 后 A、B、T 的 LPIPS 分别为 0.6529、0.6480、0.6390，三者排序不变。F 此时为 0.6616，原先相对 A 的微小优势消失。仅凭单个视频种子和这些场景不能证明对其他房间的稳定优势。

## 实验设置

这是 [单视频实验](../single15) 之后追加的诊断。沿用七个开发场景和已经看过结果的十个原测试场景，故将后者称为复核集。每景保留同一个首帧、同一段点云条件 ViewCrafter 视频和 24 个运动帧。使用首帧稀疏标定点确定尺度。所有估计均来自高斯直接渲染。

- **原机位** 复核十景各三个轨迹内插机位，无结果排除。所有内插表都先对每景求均值。
- **外推** 预先限定原轨迹终点之后、与 20° 相差不超过 0.5° 的真实机位。按角度差最小选择，每景至多一张，见 [相机清单](cameras.json)。第 07 景蓝墙卧室的记录到监督终点为止，保留在内插表中。外推共九景，实际范围 19.87° 至 20.17°。相机先于外推图像解码冻结，所有组完成三维渲染后才解码这些实拍。它们属于已知场景的新机位。
- **分频** 沿用 K 的末帧插点和位置。逐帧用可见内部 RGB 偏移中位数校正生成图，单通道偏移不超过 0.12。新显露区使用平滑 A 与平滑视频的混合并酌情补回细节，其他区域保持 A。使用冻结的目标图计算 L1 与局部 SSIM，随机遍历运动帧五次，共 120 步。OnlyA 是平滑 A，Raw 是平滑 A 和校正视频各一半，Low 是两个低频分量各一半。Detail 从 Low 加回 0.25 倍置信度加权的视频高频，Strong 则把低频视频占比提高到 0.75。平滑标准差均为 5 像素。三种新增开发方案的选择规则与分数见 [锁定配置](lock.json) 及 [评估代码](../../code/freq_review.py)。各组名的 _50 是同一实验批次后缀。
- **灰度修正** 原 D 使用 BGR 灰度系数处理 RGB 数组。在 RGB_60 组中，向光流函数传入约定的 BGR 数组，单独重算新显露区邻帧置信度，冻结原色差项和优化设置，重复十景拟合。分频实验也使用正确的通道顺序。原始缓存未覆盖。
- **统计** [外推逐景](held_outer_scenes.csv) 和 [内插逐景](held_recheck_scenes.csv) 分别配套逐机位、宏平均与场景配对表。LPIPS 分区数值基于空间特征图，边缘按两像素容差统计，无预测边缘时精确率记零。相机、掩码、权重和逐步优化设定沿用原单视频实验。配对区间为按场景重采样的一万次探索性自助区间。结果无法证明单图推断能确认遮挡区域的真实物体身份。

## 复核方法

先按上游单视频实验生成预注册清单、优化模型、掩码和缓存。在第四章独立目录运行，保留旧版本的 D 和 K 等模型。所有 GPU 命令共用同一把锁。摄像机与方法锁使用独占创建。已完成实验仅需运行最后一条审计命令。

```bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
cpu() { CUDA_VISIBLE_DEVICES="" python -u "$@"; }
cpu "$P/freq_review.py" select
cpu "$P/freq_fit.py" maps dev
flock tmp/gpu.lock python -u "$P/freq_fit.py" fit dev Low Detail Strong
echo DONE >logs/freq_dev.log
cpu "$P/freq_fit.py" maps test
echo DONE >logs/freq_maps.log
bash "$P/freq_review.sh"
cpu "$P/freq_gray.py" maps
flock tmp/gpu.lock python -u "$P/freq_gray.py" fit
cpu "$P/freq_gray.py" score
cpu "$P/freq_panels.py"
cpu "$P/freq_reference.py"
cpu "$P/freq_sensitivity.py" results/single15/review
cpu "$P/freq_angle.py" results/single15/review
bash "$P/freq_verify.sh"
# 仅凭发布的表格复核时，从 experiments/reconstruction-2 执行
python3 code/freq_audit.py results/review20
```
