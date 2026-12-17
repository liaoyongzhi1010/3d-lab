# 第三章 · 单视图物体重建

比较 A（原图）与 B（同一原图和预测深度）。C 用真实网格深度作诊断。三组共用 Zero123++ v1.1 和 FreeSplatter-O-2DGS，不训练模型。验证组另测错位一排、强度 0.25 和 1.0、全局归一化。所有批次固定种子 42、123、2026。

## 环境和输入

在 Ubuntu 22.04、Python 3.10、CUDA Toolkit 12.2、RTX A6000 上从本目录执行。部署根目录由 code/env.sh 指定。重建和生成分别使用独立的 Python 环境，源码版本见 code/base.sh，权重版本见 code/weights.py，依赖锁定在 configs。安装时需要 git、curl、C++ 编译工具和 Python 开发头文件。

```bash
bash code/base.sh
source code/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
"$LAB/envs/geometry/bin/python" code/test_geometry.py
bash code/run_pair.sh
python3 code/gso.py
cmp "$LAB/datasets/gso/split.csv" data/split.csv
"$LAB/envs/geometry/bin/python" code/render_gso.py
"$LAB/envs/geometry/bin/python" code/predict_batch.py
"$LAB/envs/geometry/bin/python" code/calibrate.py
```

run_pair.sh 是单例检查，默认使用茶壶和 120 个融合视角。批量实验统一用 48 个融合视角，分批渲染后以 512 像素分辨率融合。预测阶段使用单张图像，真实网格只用于构造输入与评测参照、验证集相机校准及 C 组诊断。每个结果子目录保留配置、输入哈希、六视图、相机、掩膜和网格。比较耗时前要剔除热身和并发争用。

## 数据与许可

数据取自 [Google Scanned Objects 逐物体镜像](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3)，版权归 Google LLC，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。以原始 OBJ 和纹理渲染近水平输入和六个目标视角，物体按包围盒中心归零、最长边缩放至 1.05。预留两个杯子分列两组，其余物体用固定种子抽取。data/split.csv 固定 6 个验证物体与 18 个评测物体，并记录 OBJ 及纹理的 SHA-256。

模型、示例及渲染扩展依各自仓库许可用于学术研究。参见 [Splatter Image](https://github.com/szymanowiczs/splatter-image)、[Zero123++](https://github.com/SUDO-AI-3D/zero123plus)、[FreeSplatter](https://github.com/TencentARC/FreeSplatter) 和 [gsplat](https://github.com/nerfstudio-project/gsplat)。仅同步代码、配置、数据清单和评测记录，原始数据及权重留在服务器。

## 批处理与配对规则

完成上述准备后，用 `bash code/start.sh` 一次运行验证、固定参数、独立评测和汇总。此命令会使用单张 GPU，运行前先检查是否已存在同一批次任务。输出位于 `$LAB/results/pilot-v1`。仅将匹配的输入、代码、配置与种子放在同一实验目录。修复失败样本时，先归档对应的 fusion48/error.txt 和不完整结果，再以相同配置重跑。出现缺失时汇总脚本会中止。

* 在验证集上比较初始高斯投影与真实轮廓的六视图平均 IoU。半径 1.8、2.0、2.2 分别为 0.615659、0.607220、0.566766。由此将预测深度相机半径固定为 1.8。真实目标相机和 C 组参照半径固定为 2。保留从半径 2 开始的原始几何结果，选用的引导图在各物体的 r18 目录。
* A 无引导，B 逐图深度、强度 0.5，C 使用 GT 深度、强度 0.5。shift 将 B 循环移动一排，weak、strong 分别只改强度为 0.25、1.0，shared 仅改为六图共用深度范围。验证组共 6 × 3 × 7 = 126 次。三个种子先按物体平均，在 B、weak、strong、shared 中按验证组平均 F-score 选优。独立评测保留 A/B/C，并在优选项不同于 B 时额外复核优选项。不得以评测组结果重新调参。
* 各组共用 U²-Net 分割，掩膜阈值为 127/255。FreeSplatter 在批量模式用 FP16 自动混合精度作前向预测，以第一个视图的预测点估焦。剔除低于光栅化器贡献下限 1/255 的不透明度。每个样本用 48 个 Fibonacci 球面视角渲染并作 TSDF 融合。仅统计 fusion48 目录下的结果，单例诊断和调试产物不计入。
* 以边长 1.8、分辨率 192³ 的固定体素网格，逐视角用其余五张轮廓求交再投影，计算留一 IoU。真实轮廓 IoU 直接使用相同编号的掩膜。深度图、生成轮廓、真实轮廓均不做逐视角重新对齐。
* 在各网格表面按面积采样 50,000 点，采样种子 1712。用六个估计相机和目标旋转之间的最小二乘正旋转对齐方向。以各轴第 1、99 百分位的中点为中心，最长百分位跨度归一至 1，保留全部采样点。CD 为两向非平方最近邻欧氏距离均值的算术平均，F-score 为距离小于 0.02 的精确率和召回率的调和平均。评估的是归一化形状，不衡量绝对尺寸。
* 报告逐物体均值和配对差，CD 越小越好。以物体为重采样单元，固定种子 1712 做 10,000 次非参数 bootstrap。耗时包含并行负载和首次模型加载，不能用于比较单任务延迟。正式汇总只读取配对完整的数值记录。

## 结果与补充实验

[数据汇总](results/pilot-v1/README.md) · [同物体、同种子图例](results/pilot-v1/examples.md)

在看到龟车被压窄的现象后，按类别补充 6 个车辆玩具模型，包含巴士、消防车、双车套装与积木拖车，名单固定在 data/vehicles.csv。该组与原先 24 个物体不重叠。复用已有相机与生成参数，不训练，A、B、weak 三组各做 3 个种子。车辆结果单列。主实验准备好后，从本目录运行 `bash code/vehicles.sh`。生成和网格日志在 $LAB/logs/vehicles-*.log。

另设探索性选择规则，用无引导生成图与单图预测深度各自在 90° 和 270° 的前景掩膜计算宽高比，各取前景坐标第 1 到 99 百分位间的跨度。仅当两个视角的预测深度宽高比均大于无引导结果的 1.5 倍时选择弱引导，其余保留 A。阈值为初步设定，选取过程不读取真实网格、标签或评分。这个规则是在观察原评测组失败模式后提出的，因此不能把原组结果视为对该规则的独立验证。先完成两个批次，再运行以下命令导出决策。

```bash
source code/env.sh
"$LAB/envs/geometry/bin/python" code/select_guidance.py validation evaluation vehicles
```

## 离线核对和浏览

仓库内的结果表可直接用 Python 标准库核对。运行以下命令检查 396 条记录、物体分组、相同种子的完整配对、F 分数、各指标均值、耗时中位数、选择规则与改善计数，并生成一份可在浏览器中直接打开的离线对照页。页面包含四个示例的全部三个种子，图例按观察结果选取。重新跑推理后需先把服务器 `$LAB/results/pilot-v1/report/` 下同名 CSV 和 selection.json 同步到此处的 results/pilot-v1，案例文件名见 [图例末尾的命令](results/pilot-v1/examples.md)。

```bash
python3 code/audit.py
python3 code/viewer.py /tmp/gso-pairs.html
```

case-deltas.csv 的差值按“当前方法减去 A”计算，CD 负值表示改善，其他指标正值表示改善。three_improve 要求 CD、F 和真实轮廓 IoU 同时改善。case-counts.csv 的 F_all_three_seeds 只统计三个种子的 F 均严格超过 A 的物体数。门控结果从已存在的两组输出中选择，不计入 396 次实际重建。
