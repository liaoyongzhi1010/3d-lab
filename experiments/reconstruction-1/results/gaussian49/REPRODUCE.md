# 数据与复核

## 快速核对

在本地 09 目录或 Git 仓库的 gaussian49 中打开 index.html，选择物体、开关深度行、红框和原始尺寸。输入、A、F、GT 使用既有 07 目录或相邻 chapter47 的文件。原始图均为无标注版本，图版不参与计算。各模型标识在本次实验中独立定义。

- samples.json 保存名单，限 dev、scans 和 synth，共 26 件。conflict 是其中的 9 件，repeat 不参加。seed 和文件摘要在各物体的 JSON 中。
- outputs 下的 O、R 为三维校正，G、U 为四例控制分支小试验。*_d.png 为六张深度按相机顺序拼接，*_d.json 记录原场、强度、前后冲突率及输入轮廓 IoU。score_*.json 为逐视角评分。gate_values.json 为两种局部权重，形状 6×1×40×40，按行展平。
- GitHub 保存代码、条件与生成 PNG、控制权重表、评分、图版及 CSV。原始 fields/*.npz、稀疏不透明度替换表 *_opacity.npz 和 risk.npz 按仓库惯例仅保留在本机和服务器。稀疏表的 index 对应 fields 下原始高斯顺序，opacity 是替换后的绝对值。归档中不包含预训练网络权重。
- 统计代码需要 Python 3.9+。红框诊断需 Pillow。重排图版需 Node、rsvg-convert 和中文字体。以下命令在当前结果目录运行。Mac 的 09 目录需将后两条命令的 ../chapter47 换为 ../07-第三章实验总览与补充验证。

```bash
python3 stats.py --pilot
python3 gallery.py
node preview.cjs ../chapter47/raw
python3 inspect_rois.py ../chapter47
```

stats.py 校验 RGB、参考图、深度、GT、种子、分数摘要和均值，若存在本地字段也检查其 SHA-256。views.csv 共 672 行，112 组六图。MEt3R 使用 MASt3R、DINO16、FeatUp、余弦距离、256 像素，LPIPS 使用 AlexNet v0.1、320 像素。overlap 是匹配重叠区域比例。err1 和 RGB iou 依赖自动前景分割，在灰色背景上可能失效。不得与 geometry.csv 的真实深度轮廓指标混用。

## 在原 A6000 上重跑

使用 /home/3d-lab/results/pilot-v1/report/conflict49，以及相邻 chapter47 的 plan.sh、raw、code 和其中指向的旧缓存。需要 /home/3d-lab/chapter3 原运行环境、几何和扩散两个 Python 环境，预训练模型及指标权重均已在本机离线加载。脚本从预存 TGS 高斯开始。新环境需先按 chapter47 还原依赖和输入缓存。每次复跑使用新 OUT 以保护归档。

```bash
cd /home/3d-lab/results/pilot-v1/report/conflict49
export OUT="$(mktemp -d "$PWD/verify.XXXXXX")"
bash replay.sh
bash pilot.sh
source env49.sh
"$P" audit.py $cases
```

audit.py 以 52 个稀疏替换表分别复原 O、R，加上 26 个原始场，重新渲染 78 组六图并核对 alpha 一致、灰度最大误差不超过 1 级。随后与对齐的 GT 做几何评价。运行时读 GT 的代码单独执行，推理不读取 GT。浮点并行累加可能带来尾数变化，固定种子不能保证跨硬件逐字节一致。
