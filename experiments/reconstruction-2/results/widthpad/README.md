# 用真实首帧边缘核对生成视频

## 结论与适用范围

七景开发集上 Mix 的仍未覆盖区域均值为 16.013 dB、0.6048 SSIM 和 0.5528 LPIPS，三项均值均优于同输入的两项基线。逐景复核中没有一个开发场景在三项上同时优于两项基线。该均值优势未在十景复核和额外机位稳定延续。观察到的是有限的外观改善，未证实能恢复完全遮挡物体的真实身份。

| 仍未覆盖区域 | 宽图 Flash3D | 宽图视频等权 | 分区混合 Mix |
| --- | --- | --- | --- |
| 内插十景 | 14.271 / 0.6145 / 0.5608 | 15.195 / 0.6060 / 0.5704 | 14.973 / 0.6125 / 0.5666 |
| 约 18° 九景 | 13.563 / 0.6324 / 0.6282 | 14.497 / 0.6312 / 0.6372 | 14.219 / 0.6351 / 0.6297 |
| 约 20° 九景 | 13.728 / 0.6360 / 0.6284 | 14.683 / 0.6354 / 0.6325 | 14.358 / 0.6378 / 0.6284 |

按 PSNR / SSIM / LPIPS 顺序展示。每个场景先平均，场景之间等权。[配对差值与胜场](paired.csv)以 Mix 减去各参照，按场景重采样一万次。20° 的 PSNR 相对宽图 Flash3D 提高 0.630 dB，区间 [0.078, 1.451]，相对宽图等权下降 0.326 dB，区间 [−0.844, 0.131]。探索性区间未作多重校正。第 09 景第 104 帧实拍有原片转场，所有主表保留。另附[逐景剔除敏感性分析](width_sensitivity.csv)。

## 输入与方法

- 使用[原单视频实验](../single15)中已验证的视频和相机。输入为第 0 帧和相机信息，尺度沿用原首帧稀疏点标定。原视频由中心裁剪首帧和沿轨迹的点云条件生成，各方法共用，未让扩展区域重新参与视频生成。
- 宽图组从同一张 640×360 首帧取 568×320，中心 512 列严格校验，左右各补 28 列。左右复制 4 列，再四周补黑 32 像素。输入网络的画布为 640×384。以原首帧深度比中位数统一尺度。[仅保留四列黑边](narrow_macro.csv)的开发实验首次出现灰洞，完整留边复核替代该实现。
- original 是原新显露内部。support 是侧带可覆盖的部分，unseen 是扩展首帧后仍未覆盖的内部，ambiguous 是划分不稳的剩余部分。前表面中心用原深度，侧带用扩展深度。空掩码不计分，场景数逐行列出。[面积组成](composition.csv)能核查每景差异。LPIPS 分区结果有感受野跨界影响。
- 以 W 表示宽图初始化的粗渲染，以 A 表示中心裁剪版粗渲染。视频减去可见内部相对 W 的颜色偏移中位数，逐通道偏移最多 0.15。用侧带支持区域的校正视频与 W 的平均绝对差 e 得到帧权重 0.6 / (1 + (e / 0.13)²)。若侧带少于 300 像素，优先使用未覆盖区附近 35 像素内的可见区域，仍不足时用全部可见内部。e 是代理指标，受估深误差影响。
- Mix 只在 unseen 内以此比例将 (W + A) / 2 向校正视频混合，其余保持 W。每步以真实宽首帧和一个运动机位的 L1 与局部 SSIM 更新整个 3DGS，120 步，数量固定为 491,520。Equal 用相同宽图初值和原视频整图等权优化。选型在[开发结果](dev_macro.csv)后锁定，见 [padlock](padlock.json)。
- [十景复核](test_macro.csv)包含 30 个内插位和 9 个约 20° 外推位。已知房间的[额外约 18° 机位](blind18_macro.csv)在锁定方法后按角度选择，排除上次检查过的帧及其相对位置 −8、−4、+2，先渲染再解码实拍。[九个机位及缺失一景的记录](unseen18.json)保留。第 04 景在转回时达到最接近 18° 的位置，故角度并不表示时间或平移距离相同。
- NoVideo、NoProbe、OneCrop 分别用参考图本身、固定 0.30 比例、仅 W 作为参考。另有[侧带直接布点](side_test_macro.csv)和[视锥外颜色修正](tone_test_macro.csv)两类机制对照。后者在增加的 18° 结果已见之后进行，不能称其为盲测。完整颜色修正仅改变水平视野外的常数颜色，不移动高斯。开发集选择 0.25 上限，约 20° 的 Mix PSNR 改善而 LPIPS 变差，故仅作消融。
- 文件名以 test 开头表示原来的十个场景，本次属于复核。原始 RGB、模型、相机缓存之外的大文件和鉴权材料不进入仓库。对照图和实拍按本地研究资料保管。

## 复核命令

在具备单视频实验与 [20° 相机复核](../review20)缓存的第四章独立工作目录运行。锁文件独占创建。仅复核发布表格可直接运行最后两个脚本，将报告目录参数指向本目录。

```bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C WIDTH_PROTOCOL=padded
P=code/ch4/code
Q=results/widthpad/reports
cpu() { CUDA_VISIBLE_DEVICES="" python -u "$@"; }
gpu() { flock tmp/gpu.lock python -u "$@"; }
for s in dev test; do
    cpu "$P/width_source.py" prepare "$s"
    gpu "$P/width_source.py" init "$s"
    cpu "$P/width_masks.py" "$s"
    gpu "$P/width_strip.py" render "$s"
    cpu "$P/width_strip.py" score "$s"
done
gpu "$P/width_model.py" fit dev
cpu "$P/width_model.py" eval dev
cpu "$P/width_model.py" lock
cpu "$P/width_blind.py" select
gpu "$P/width_model.py" fit test
cpu "$P/width_model.py" eval test
gpu "$P/width_blind.py" render
cpu "$P/width_blind.py" ref
cpu "$P/width_blind.py" score
for s in dev test blind; do cpu "$P/width_plates.py" "$s"; done
gpu "$P/width_tone.py" dev
gpu "$P/width_tone_score.py" dev
cpu "$P/width_tone_score.py" select
gpu "$P/width_tone.py" test
gpu "$P/width_tone_score.py" test
cpu "$P/width_audit.py" "$Q"
cpu "$P/width_verify.py" "$Q"
```
