# 视频监督的独立贡献

沿用[固定协议](../region500-v1/README.md)和[名单](../../configs/pilot.json)。本轮为重复使用同一测试集的探索性复核。每组均从相同的 Flash3D 高斯出发，固定高斯数量、学习率、120 步迭代和 B 的帧序，每步均拟合真实首帧。原视角和 36 个真实留出视角分别统计，先视角后场景。新显露区去掉空掩码，剩下 10 景的 29 个视角。未删去失败场景。

|组别|辅助目标|留出 PSNR ↑|SSIM ↑|LPIPS ↓|可见 PSNR ↑|新显露 PSNR ↑|
|---|---|---:|---:|---:|---:|---:|
|A|初始场景，未优化|24.257|0.8638|0.1012|25.756|21.222|
|S|无，仅首帧|24.312|0.8603|0.0960|25.868|21.083|
|T|冻结的初始渲染|24.322|0.8600|0.0981|25.869|21.116|
|L|视频块均值|24.136|0.8516|0.1080|25.920|18.843|
|R|初始渲染加受限视频残差|24.332|0.8593|0.0993|25.881|20.868|

T、L、R 使用 8 × 8 平均池化后的 MSE，系数 0.5。R 对视频和初始渲染的块均值之差逐通道减空间中位数，得到 d，以 exp(−mean(abs(d))/0.08) 衰减后加回初始渲染。S、T 没有视频监督。脚本均核验缓存，T 共用预加载路径，读取视频但残差不进入损失。S、T 用于隔离首帧拟合和初始多视角约束的影响。

R 相对 A 的全图 PSNR 提高 0.075 dB，8/12 景提升，场景配对 95% 重采样区间 [0.005, 0.153]。SSIM 下降，LPIPS 平均降低 0.00188，区间跨零。新显露区 PSNR 下降 0.354 dB。R 相对 S 和 T 的全图增益仅为 0.021 和 0.010 dB，区间均跨零。现有数据未证实视频的独立收益。详见[均值](test/macro.csv)、[配对差值](test/paired.csv)、[按帧号比较](test/frame_offset.csv)和[开销](test/timing.csv)。配对区间采用 10000 次场景有放回抽样，仅供描述。

[验证](validation/macro.csv)仅使用 3 景生成轨迹对应的 72 张实拍评分。[冻结几何和不透明度](color-validation/macro.csv)后仅更新颜色及球谐系数，此项只在验证集检查。实拍参照图均由离线评分器加载。

## 复核命令

在第四章服务器目录运行。需有本章环境、初始化、视频、B 帧序、区域掩码及 region500-v1 的已有结果。优化按 GPU 锁串行，离线评分使用 CPU。已完成的优化会跳过，摘要脚本还会核对 A、B、D 与前次报告的逐机位一致性。

```bash
source env.sh
P=code/ch4/code
flock tmp/gpu.lock python "$P/source_control.py" dev S L T R
CUDA_VISIBLE_DEVICES="" python "$P/source_control_metrics.py" validation S L T R
bash "$P/source_control.sh"
CUDA_VISIBLE_DEVICES="" python "$P/source_control_summary.py"
bash "$P/color_control.sh"
```
