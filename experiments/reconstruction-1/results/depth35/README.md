# 从单图三维高斯得到六张深度，能否改善 Zero123++ 的部件一致性？

[同色阶总览](figures/compare.png) · [每个模型一份六视角条件](figures/W118-pack.png) · [单目融合对照](figures/fusion.png) · [三脚凳红框](figures/T10-detail.png) · [四柱椅背红框](figures/W116-detail.png) · [下载后离线查看](index.html)

> 图册更正　区分文件名大小写的服务器上，旧版 gt.png 为深度，GT.png 为彩色。在默认不区分大小写的 Mac 上二者会冲突。现统一用 GTdepth.png 和 GT.png，重新导出灰度对照、红框图和拼图参考列。所有浮点指标和模型输出均未变化。

## 六个机位和一个参数

[Zero123++ 官方示例与相机顺序](https://github.com/SUDO-AI-3D/zero123plus)把一份深度条件传入 `depth_image`。本实验使用 v1.1 和 [Depth ControlNet 权重](https://huggingface.co/sudo-ai/controlnet-zp11-depth-v1)。同一组高斯从六个相机分别渲染 320 × 320 的轴向期望深度。六张图按行拼为宽 640、高 960 的 RGBA 图。控制网络加载时将透明区域合成为灰色。

|拼图行|左列（方位角，仰角）|右列（方位角，仰角）|
|---|---|---|
|上|V1（30°，+30°）|V2（90°，−20°）|
|中|V3（150°，+30°）|V4（210°，−20°）|
|下|V5（270°，+30°）|V6（330°，−20°）|

方位角相对于输入，仰角相对于水平面。实验使用原合成相机的半径 2.0 和视场角 47.1°。和 v1.2 的机位设置分开。按上一轮实现，每张图分别在前景内最小到最大值线性编码为近黑远白。本轮统一不裁去两端分位数。彩色对照图用同一套 1.4 至 2.6 场景单位的色阶，专供观察。评分始终使用原始浮点值。

对 8 个物体、每例 9 套含参考和旧尺度诊断的条件完成 72 份拼图、432 张分图校验。重新生成的 24 组在第一步用前向钩子比对预处理结果，实际收到的张量为 [3, 960, 640]，3 是通道数。验证全部分块与单独 PNG 逐像素一致，张量内六块互不相同，并记录每组 36 次调用。拼图完整不能保证其几何正确。

![三脚凳与六柱椅背的六个目标机位](figures/compare.png)

## 深度对照

沿用上轮 8 个特意选取的重复部件合成物体，含 3 个凳子、4 个椅背、1 组球头立柱。所有方法使用同一张透明背景输入及已知输入相机。推理和配准未使用 GT 或部件数量标签。目标视图和深度真值只在评测时读取。每个物体先平均 6 个机位，然后对 8 个物体等权平均。

|方法|投影 IoU ↑|深度 MAE ↓|前景召回 ↑|深度命中率 ↑|孔洞数 MAE ↓|
|---|---:|---:|---:|---:|---:|
|Splatter Image 校准|0.6382|0.0875|0.7219|0.3260|1.1458|
|SI + DA|0.6217|0.0930|0.7170|0.3122|1.2708|
|SHARP 前景提取|0.3932|0.1840|0.7172|0.1145|1.9583|
|TriplaneGaussian（TGS）|**0.8067**|**0.0505**|**0.8900**|**0.5504**|0.7500|
|TGS + DA|0.7527|0.0676|0.8690|0.4461|0.9792|
|TRELLIS 配准|0.6422|0.0955|0.7818|0.3008|**0.4792**|
|TRELLIS + DA|0.6680|0.0915|0.8590|0.3169|0.9375|

前景阈值为累积不透明度大于 0.5。深度 MAE 在预测和真实前景的交集上按相机 Z 计算，单位为场景单位，无 GT 拟合。深度命中率的分母为前景并集，分子为交集内深度绝对误差小于 0.05 的像素数。另存的 z_med 仅作偏移诊断。孔洞指投影轮廓内不接触边界且面积至少 40 像素的四连通背景区域，受遮挡和假孔洞影响，不能当成腿数。

- TGS 的投影 IoU 在 6/8 例超过校准 SI，深度误差在 5/8 例更低。四把椅子的平均 IoU 从 0.5332 到 0.8332，三个凳子从 0.7907 到 0.7766。旧半径 1.8 的 SI 仅用于排查尺度，不计入排名。
- T10 上 TGS 的三条腿容易辨认，但深度轮廓 IoU 为 0.7180，低于校准 SI 的 0.7624。W118 的 V5 上 TGS 只留下 2 个有效孔，TRELLIS 有 6 个，GT 为 5 个。全局轮廓和结构细节需要分开看。对照[同机位的生成图](figures/W118-rgb.png)，TGS 虽在深度中封住了缝隙，彩色图的 V5 仍能看到分开的柱子，不能把深度阈值后的孔数直接当作生成图的柱数。
- 单目融合降低了 TGS 和 SI 的平均深度质量。TRELLIS 融合后 IoU 有所上升，但孔洞数误差也增大。单图可见面补点可能填住本该镂空的位置。

[逐视角与校验码](views.csv) · [逐物体](cases.csv) · [分组汇总](summary.csv)

## 进入 Depth ControlNet 后的彩色六视图

沿用缓存的无引导 A42，并逐文件核对散列与上一轮原始评分。重新生成 SI 校准、TGS、TRELLIS 三组。三组均使用 v1.1、相同参考图、种子 42、36 步和固定引导强度 0.5。选入这三种方法用于比较物体级深度，SHARP 和单目融合只做了深度评估。无训练，无网格提取。

|条件|共见分歧 ↓|双侧覆盖 ↑|轮廓 IoU ↑|部件色域 IoU ↑|前景 PSNR ↑|前景 SSIM ↑|四项同升|
|---|---:|---:|---:|---:|---:|---:|---:|
|无深度|20.83%|72.05%|0.5506|0.3710|13.97|0.5811|基准|
|SI 校准|21.53%|66.90%|0.6014|0.4122|14.82|0.6159|3/8|
|TGS|**14.17%**|**83.56%**|**0.7471**|**0.5609**|**17.35**|**0.6621**|**6/8**|
|TRELLIS|21.02%|72.59%|0.6269|0.4351|14.56|0.5897|1/8|

共见分歧是用真实相机和 GT 深度反投影取得可共见的点对后，两端生成图前景判断不同的比例。两端都命中前景的比例为双侧覆盖。位置偏差、前景阈值与相机不匹配都会影响它。这个指标无法直接识别多一条腿、少一根柱子，也无法区分两个机位都漏掉某个部件。部件色域 IoU 针对凳腿的蓝色和立柱的红色，换材质后需调整。四项同升要求相对无引导共见分歧降低，同时轮廓 IoU、前景 PSNR、前景 SSIM 均上升。

- **T10 三脚凳**　V2、V4 的额外支撑减少，部分腿尖发白。共见分歧从 17.0% 增至 23.6%，说明腿的位置或轮廓仍然偏移。
- **W116 四柱椅背**　分歧从 32.3% 降至 12.0%，V5 中间两柱仍过于靠近。W101 七柱椅背从 13.0% 升至 16.4%。
- **下一步选择**　TGS 值得优先作为深度基线。仍需单独核验薄杆、孔洞及其连接，尤其是六柱椅背。8 个合成物体、单种子和已知相机只支持诊断结论，不能据此声称已稳定解决跨视图冲突。

[逐例生成结果](rgb.csv) · [生成汇总](rgb_summary.csv)

|物体|六张灰度深度|统一色阶|完整条件排列|生成结果|
|---|---|---|---|---|
|T10 三脚凳|[灰度](figures/T10.png)|[色阶](figures/T10-fixed.png)|[拼图](figures/T10-pack.png)|[彩色](figures/T10-rgb.png)|
|T11 五脚凳|[灰度](figures/T11.png)|[色阶](figures/T11-fixed.png)|[拼图](figures/T11-pack.png)|[彩色](figures/T11-rgb.png)|
|T12 四脚凳|[灰度](figures/T12.png)|[色阶](figures/T12-fixed.png)|[拼图](figures/T12-pack.png)|[彩色](figures/T12-rgb.png)|
|W116 四柱椅背|[灰度](figures/W116.png)|[色阶](figures/W116-fixed.png)|[拼图](figures/W116-pack.png)|[彩色](figures/W116-rgb.png)|
|W117 五柱椅背|[灰度](figures/W117.png)|[色阶](figures/W117-fixed.png)|[拼图](figures/W117-pack.png)|[彩色](figures/W117-rgb.png)|
|W118 六柱椅背|[灰度](figures/W118.png)|[色阶](figures/W118-fixed.png)|[拼图](figures/W118-pack.png)|[彩色](figures/W118-rgb.png)|
|W101 七柱椅背|[灰度](figures/W101.png)|[色阶](figures/W101-fixed.png)|[拼图](figures/W101-pack.png)|[彩色](figures/W101-rgb.png)|
|W98 球头立柱|[灰度](figures/W98.png)|[色阶](figures/W98-fixed.png)|[拼图](figures/W98-pack.png)|[彩色](figures/W98-rgb.png)|

## 模型与复现条件

- [Splatter Image](https://github.com/szymanowiczs/splatter-image) 采用上一轮的单图投影校准，反解裁剪和焦距，对输入轮廓外的高斯降低不透明度。
- [TriplaneGaussian](https://github.com/VAST-AI-Research/TriplaneGaussian) 是直接从单图预测物体高斯的对照。使用[官方预训练权重](https://huggingface.co/VAST-AI/TriplaneGaussian)和 DINOv2-base。按训练镜头中央裁剪并缩放到 252 × 252，保留官方高斯解码，统一用 gsplat 渲染。它与 SI 属同一时期，本轮选择它是因为任务和相机接口合适。
- [TRELLIS](https://github.com/microsoft/TRELLIS) 使用 [image-large 权重](https://huggingface.co/microsoft/TRELLIS-image-large)和高斯解码器。按种子 42 生成物体后，仅用输入前景和颜色搜索两个旋转角、统一尺度和两轴平移。单图朝向歧义和配准开销都会影响结果。
- [SHARP](https://github.com/apple/ml-sharp) 侧重[附近视角的新视图合成](https://arxiv.org/abs/2512.10685)。先按输入轮廓筛前景，再将可见深度分位范围的中点缩放到相机深度 2。全周物体测试同时受前景提取、尺度和背面缺失影响。
- DA 使用 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) 预测源视角相对逆深度。在源图高不透明度区域用迭代加权回归对齐至高斯逆深度，限制轴向残差至 ±0.135，沿源视线按可见度和 0.72 系数修正高斯中心和尺度，在前景低不透明度处采样小高斯补点，再渲染六次。这是本实验实现的测试时融合。[DepthSplat](https://github.com/cvg/depthsplat) 使用多视图信息，[Prior Depth Anything](https://arxiv.org/abs/2505.10565) 探索深度先验融合，[DiffSplat](https://github.com/chenguolin/DiffSplat) 探索生成式高斯，三者仅作调研参考。

### 软件和数据

实验服务器为 RTX A6000。沿用 [上一轮](../depth34/README.md) 的 8 例原图、参考图、SI 高斯、无引导 A42 缓存、相机及仅供评测的真值。几何环境 Python 3.10、PyTorch 2.4、CUDA 12.1、gsplat 1.5.3，扩展依赖位于独立目录，包含 PyTorch3D 0.7.8、torch-scatter 2.1.2、PointNet++、spconv-cu120 2.3.6。扩散使用原有独立 zero 环境。代码基于已有实验环境，权重、三维场和数值档案不随 Git 仓库分发。

|代码|版本或权重|
|---|---|
|TriplaneGaussian e6a4939|模型版本 096247f52595824ab0fa32b3beedcf686d889453，DINOv2-base f9e44c8|
|SHARP aed6527|sharp_2572gikvuh.pt，SHA256 94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d|
|TRELLIS 193e050|模型版本 25e0d31ffbebe4b5a97464dd851910efc3002d96，DINOv2 7764ea0|

在工作目录放置本目录对应的 [实验脚本](../../code)，确保上一轮缓存、权重与上述依赖已就位。TRELLIS 脚本仅在隔离副本中跳过未使用的解码器导入。

```bash
cd /home/3d-lab/chapter3
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$LAB/envs/depth35:$LAB/repos/ml-sharp/src:$PYTHONPATH"
P="$LAB/envs/geometry/bin/python"
"$P" depth35_sharp.py
"$P" depth35_tgs.py
"$P" depth35_tre.py
"$P" depth35_align.py
for model in si tgs tre
do
    "$P" depth35_mono.py "$model"
done
"$P" depth35_eval.py tre treda
"$P" depth35_export.py
PYTHONPATH="" "$LAB/envs/zero/bin/python" depth35_control.py
"$P" depth35_rgb.py
```

将服务器 results/pilot-v1/report/depth35 中各物体的 PNG、JSON、tiles、两份 RGB 表复制到本地 experiment-preview/depth35/raw。离线数值档案另存每个物体的 7 份预测 NPZ 和来自 depth34 的 truth.npz、si/geometry.npz，后两者在本地分别命名为 gt.npz、raw.npz。执行下列命令生成表和图，绘图依赖 Node 与 librsvg 的 rsvg-convert。

```bash
D=experiments/reconstruction-1
cp experiment-preview/depth35/raw/rgb*.csv "$D/results/depth35/"
python3 "$D/code/depth35_tables.py"
node "$D/code/depth35_figures.cjs"
```
