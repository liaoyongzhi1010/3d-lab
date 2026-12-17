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
