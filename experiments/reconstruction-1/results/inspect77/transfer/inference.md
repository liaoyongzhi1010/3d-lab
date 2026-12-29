# 外部 GSO 样本的单图推理

在第三章服务器的 `/home/3d-lab/results/pilot-v1/report/inspect77/transfer` 下运行。每个样本放在 `bases/Q01/` 等目录，包含 `input.png` 和 `reference.png`。前者为 640 × 640 RGBA 单图，透明通道为输入视角前景。后者为该输入的彩色参考图。推理不读取目标视角、真值深度、真值掩码、评分或历史生成结果作为条件。

运行整批可用 `bash infer77.sh`，只跑指定目录可用 `bash infer77.sh Q01 Q02`。脚本调用 `chapter47/plan.sh` 提供的 geometry 和 zero 环境，复用 `inspect72/pilot.lock`、`inspect72/launch.py` 与 `inspect72/guard.py`，按深度、A、F 顺序执行。GPU 出现新任务时由原有守护程序中断第三章本次子进程并重试。每个阶段按样本写入完成标记，重新运行同一条命令会校验并跳过完整结果。请通过上述入口运行推理，保留共享锁与让出机制。

| 阶段 | 保持不变的设置 | 完成标记 |
| --- | --- | --- |
| TGS | 调用 `real37_geometry.predict`，输入三通道亮度与前景掩码，种子 42，原始高斯不做校正 | `bases/Q01/raw.json` |
| A | `inspect75.warm.preload(False)`，只传彩色参考图，种子 42，36 步 | `runs/Q01-42/A.json` |
| F | `inspect75.warm.preload(True)`，同一参考图、种子和步数，加入六视角深度，ControlNet 固定权重 0.75 | `runs/Q01-42/F.json` |

TGS 阶段沿用 `chapter47/code/stage.py` 的 `predict` 和 `project`。六个相机共享同一个 `gs_raw.npz` 高斯场。相机 Z 深度及透明度保存在 `raw.npz`，以透明度大于 0.5 确定前景，逐视角按前景最小值和最大值归一化，生成 `raw.png`。投影函数附带输出的置信度、权重和源视角透明度预览仅供检查，均不参与 A/F 引导。两组使用 Zero123++ v1.1，Euler ancestral 调度器采用 trailing 时间步。六视图按行排列为 3 行 2 列，每张 320 × 320。

可在当前目录用 `python3 -B infer77.py check` 离线复核整批，或附加样本 ID。该命令只校验完成标记、配置和文件 SHA-256，不加载 GPU 模型。每个 JSON 在产物写完后才原子替换。中断产生的无标记文件会在重试时重算。已有标记与脚本、输入或核心产物不匹配时停止，避免混入其他版本。A 的 `depth` 为 null，F 的 `depth` 为 `raw.png` 的 SHA-256。两组的 `rgb` 和 `reference` 分别记录生成图与彩色参考图的 SHA-256。

每个物体每组只运行一个固定种子。这批结果用于检验同一流程在新物体上的表现，不能据此评估跨种子稳定性。真值评估与生成分别执行。

## 前端六视图评分

在已生成全部 A/F 结果、`GT.png` 和 `gt-mask.png` 后，运行 `bash front77.sh`。默认检查六个 Q 目录，共用第三章 `pilot.lock` 和 `inspect72/guard.py`。单独验证时可用 `bash front77.sh Q01 Q02`，子集汇总写入 `front/subsets/Q01-Q02/`，完整汇总保留在 `front/`。已有全部记录时可用 `python3 -B front77.py --summary-only` 在 CPU 复查并重建汇总。

评分沿用 `inspect75/score75.py` 配置。MEt3R 计算六对相邻生成视图，包含 V6→V1，以每对的第一张图编号。LPIPS 比较生成图和同机位真值 RGB。IoU 将 `real37_eval.mask` 从生成图估计的轮廓与目标掩码比较。前两项越低越好，IoU 越高越好。重叠率用于诊断 MEt3R 可比性。err1 和 err3 衡量前景射线在其余五视图的轮廓支持情况，允许 1 或 3 像素膨胀。所有差值均按 F 减 A 计算。

| 文件 | 用途 |
| --- | --- |
| `front/scored/Q01-42-A/metrics.json` 等 | 逐视角原始分数与单物体组均值 |
| 同目录 `metadata.json` | 评分参数、硬件、源码与输入哈希、分数哈希，也是断点完成标记 |
| `front/views.csv` | 六物体、两组、每组六行，共 72 行 |
| `front/pairs.csv` | 每个物体一行，对比 A 和 F，both_lower 表示 MEt3R 与 LPIPS 同时降低 |
| `front/summary.csv` | 先在物体内平均六次观测，再等权平均六个物体，另列 F 相较 A 的下降、持平、上升个数 |
| `front/manifest.json` | 物体清单、评分配置、原始分数、元数据和汇总表的 SHA-256 |
