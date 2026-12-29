# 第三章 3DGS 重建器对照实验

## 固定输入

沿用第 34 组的 26 件物体和 78 个物体与种子组合，包括 17 件合成物体和 9 件 GSO 扫描物体。每件使用 42、123、2026 三个种子，X174 第一组沿用 2718。扫描物体的输入与真值来自扫描资产渲染。当前开发集用于选择后端，不能视为独立的泛化验证集。

F 组从同一输入图与掩码出发，由 TGS 预测初始三维高斯，渲染相对深度，通过权重 0.75 的 Depth ControlNet 引导 Zero123++ v1.1 联合去噪 36 步。直接读取归档的 3 行 × 2 列 RGB 与 U²-Net 掩码，核对原始摘要，按相同顺序恢复六张 320 × 320 图像。所有分支共用先缩放至 512 × 512 再合成白底的处理。未重新抽样，无训练，不筛除任何物体或种子。推理不使用真值图、真值深度或真值掩码。

六张生成图的相对方位角为 30°、90°、150°、210°、270°、330°，仰角交替为 30° 和 −20°。新机位按方位角和仰角依次为 (90°, 0°)、(270°, 0°)、(115°, 12°)、(190°, 15°)、(305°, 0°)、(40°, 0°)，半径 2，视场角 47.1°。V 和 N 的同号机位角度不同。

## 重建设置

- FreeSplatter-O 复用第 34 组推理和新视角渲染。由图像自估相机，与生成器机位做相似变换配准。原生渲染器，按 1/255 过滤低不透明度高斯。
- [GeoLRM](https://github.com/alibaba-yuanjing-aigclab/GeoLRM/tree/da3f30fb6a52f1833f55bf422726e66670ce935f) 使用[预训练权重](https://huggingface.co/LinShan/GeoLRM/tree/9a52827600f2c7e4ae36bac47e6c7edfcae9d8d3)和原版 FP32 推理配置。跳过内部 Zero123++ v1.2，按外部 v1.1 机位转换到 OpenGL 相机坐标，训练空间半径 1.5 的换算同步作用于新机位。输入 448 × 448，最多 8192 个锚点，每个锚点产生 32 个高斯。不透明度门槛 1/255。旋转位置编码和可变形注意力用 PyTorch 实现，未与原生 CUDA 扩展做逐数值比对。保留官方 FP32 自注意力分支。核对加载 920 项模型参数。
- [SplatAnything / InfiniSplat v3](https://github.com/zju3dv/InfiniSplat/tree/8e8c2f33b7b2e01a77d47e73a8900bb9c86a9488/InfiniSplat_v3) 使用[两份公开权重](https://huggingface.co/ritianyu/SplatAnything/tree/cea57139b63da978424b5faca31e06573261215e)，采用 pose 模式、504 × 504 输入和按帧解码。启用输入位姿与相机射线，不提供深度条件。复用前景掩码排除背景，在原有过滤接口输入 0 和 −1。保持官方的间距归一化、体素大小 0.002、尺度 99.8 分位过滤、不透明度门槛 0.05。检查导出相机与给定相机间的尺度转换。加载 GeometryWorldMirror 的 1402 项与 GaussianWorldMirror 的 1334 项参数。
- 两个新后端均导出标准 3DGS PLY，以 gsplat 渲染。新机位只在重建之后使用。未通过真值裁切、调节相机或优化渲染。配准策略、分辨率和默认过滤存在差异，所以这里比较整套重建配置，无法把收益单独归因于网络。

## 统计与核验

原图分辨率 320 × 320，灰底渲染，沿用第 34 组的真值和 AlexNet LPIPS 0.1。前景取 8 位透明度大于 127 的像素，报告 IoU，同时在 views.csv 保留阈值 64 和 191 结果。PSNR 计算整幅图像，union_psnr 只取真值与预测的前景并集，该区域会随模型变化。每组先平均六个机位，按物体平均三种子。以物体为单位做 20000 次有放回配对重采样，取 2.5% 和 97.5% 分位数。每次将同一物体的三种子保留在一起。统计只反映这批物体，不覆盖模型选择引入的偏差。

额外按 FreeSplatter-O 经配准相对名义机位的平均角残差中位数将 78 组平分，观察相机偏差较小时的结果。这一事后分析只用于解释差异，角残差并非相机真值误差。环视的 72 个方向仅供观察，采用本地 CPU 高斯投影和透明度合成。生成环视前核验各模型文件的 SHA-256 并以 N1 官方评分图检查渲染一致性。红框和放大裁切只用于图表，评分均来自未标记的原始渲染。

## 复算

服务器使用第 34 组与第 35 组已有环境及原始文件。项目路径为 /home/3d-lab/results/pilot-v1/report/inspect80。先在无结果的独立目录准备源码和权重，再按顺序执行。脚本沿用第三章的显存保护和锁，每个样本保存完成记录，可断点继续。

```bash
for part in geosrc geo inf splat world; do bash fetch80.sh "$part"; done
bash run80.sh check
bash run80.sh geo
bash run80.sh splat
bash run80.sh score
source ../inspect77/env.sh
CUDA_VISIBLE_DEVICES="" "$P" -B audit80.py
```

已归档结果在本地复算时使用 NumPy、Pillow 和 Python。Mac 的第 37 组从第 34 组读取旧结果和原图。GitHub 目录结构下省略前两条环境变量。原始 PLY 文件与预训练权重不入 Git，12 份入选 PLY 在 Mac 的 models 目录。重新生成环视还需要支持 C++17 的编译器和第 34 组 F-poses.npz。

```bash
export CH3_BASELINE="$PWD/../34-固定深度全流程与跨类别验证"
export CH3_ARCHIVE="$CH3_BASELINE/replay/inspect69/archive"
python3 -B analyze80.py
python3 -B chart80.py
python3 -B focus80.py
python3 -B gallery80.py --strict
python3 -B turn80.py X210-42 N04-42 H05-42 X212-42
```

扫描资产来自 [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。已进行归一化、渲染、六视图生成和重建。
