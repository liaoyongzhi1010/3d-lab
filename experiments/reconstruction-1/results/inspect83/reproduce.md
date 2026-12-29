# 如何复核这些结果

打开 [六视图图册](report.html) 或 [3DGS 六个新视角](novel/index.html)。两份图册支持离线浏览，图片可打开原尺寸。最初小试的 [四组对照](index.html) 和 [不带保护的 S](final/index.html) 分开存放。第 40 组本地 examples 目录另有 H05-123 的 A、F、C 三个 3DGS PLY。已核对 SHA-256，权重和 PLY 不上传版本库。

## 只复跑生成后的处理

从本目录执行以下命令。需要 Python、NumPy、Pillow 和 OpenCV，原实现为 OpenCV 4.10.0。无需外部权重、GPU 或真值。replay-inputs 只含清单、掩码和指向本目录 compare 下 A/F 原图的相对链接，请保留相对路径。

```bash
python3 -B replay83.py H05-123
python3 -B replay83.py
```

脚本在临时目录中从归档的 A、F、TGS 投影、U²-Net 掩码重做 H/M/S/C，并比较 RGB 和修改掩码的全部像素。已在使用原输入目录的服务器上核验 312/312。跨平台浮点和图像库实现可能导致像素级差异。

## 回放推理和计分

A6000 上的工作目录是 /home/3d-lab/results/pilot-v1/report/inspect83。本次使用按章隔离的旧环境、已缓存的预训练权重、第三章资源检查和排队锁。深度与几何源见 inspect65 及 inspect75/geo75.py，前端数据归档在 inspect69/archive。预训练模型只在服务器上运行。脚本依赖相邻实验目录和原模型环境。下列全流程命令用于复查已有机器，运行新实验应单独准备输出目录。默认会复用已验证记录。

```bash
bash go83.sh H05-123-F H05-123-E H05-123-D H05-123-B H05-123-O H01-42-B H01-42-O H19-42-B H19-42-O H05-42-B H05-42-O
bash scores83.sh H05-123-E H05-123-D H05-123-B H05-123-O H01-42-B H01-42-O H19-42-B H19-42-O H05-42-B H05-42-O
bash rungeo83.sh H05-123-B H05-123-O H01-42-B H01-42-O H19-42-B H19-42-O H05-42-B H05-42-O
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/3d-lab/envs/geometry/bin/python -B surface83.py SHM
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/3d-lab/envs/geometry/bin/python -B veto83.py
bash full83.sh
bash baserun83.sh
```

C 的输出是 F 或 S 的图像文件，cqueue83.txt 为空表示不需要新增评分任务。A 的 meta 中 depth 只记录配对 F 的深度摘要，used_depth 为 false。A 与 S 均在本轮取回 GeoLRM 新机位渲染结果。图册使用的原 F 新机位在上轮 inspect80/geo，已核验输入、渲染和适配器摘要。

在含 inspect69/archive、inspect77、inspect80 的结果目录下执行统计，重做图版需要设置 CJK_FONT 或使用 macOS 默认中文字体。在复现环境中先核验 S 版，再重建 C 版图册。novel83.py 若检测到本地 PLY 则一并校验。

```bash
python3 -B assess83.py --silent
python3 -B analyze83.py
python3 -B geomosaic83.py --strict
python3 -B contact83.py
python3 -B novel83.py
```

