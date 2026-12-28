# 复核与复现

## 归档和版本

主实验使用第 21 组的原始输入、深度和已核验的配对输出，将其与本轮的三维高斯新视角图、相机和模型散列连接。只比较 A 与 F。请先运行 `python3 -B verify.py`。校验不需要 CUDA 或网络。绘图用到 Node.js、rsvg-convert 和中文字体。PDF 使用 Tectonic、宋体和冬青黑体。重绘时请用副本，保留原始校验表。

- 服务器的目录为 `/home/3d-lab/results/pilot-v1/report/inspect63`。同级 `inspect61` 内有 `data/<id>/input.png`、参考图、TGS 浮点深度与掩码、控制图以及 `runs/<id>-<seed>`。已有六视图的上游流程见 [第 21 组复现记录](../inspect61/REPRODUCE.md)，单图几何由其中 expand.py 的 depth 阶段或先前同一输入的冻结几何缓存提供。评价只读目标真值。
- 生成用 `envs/zero`，重建用 `envs/geometry`，均为服务器已有的独立环境。检查 [FreeSplatter 官方权重表](https://github.com/TencentARC/FreeSplatter) 和 [权重摘要](engine.sha256)。三维对象模型用 `freesplatter-object.safetensors`。高斯中心、1 阶球谐系数、不透明度、三个尺度和四元数共 23 个参数。阈值为 1/255。没有网格提取。
- 服务器中所有 PLY 均保存在 `fields/<id>-<seed>/<arm>.ply`。本地 models 子目录仅取回玩具马 A、F 及工具 F。GitHub 保留散列、相机、掩码和渲染。模型本身留在服务器与本地。
- [汇总](summary.py) 完全从逐输入配对表恢复均值，重采样种子 6301，以物体为单位做一万次抽样。分组均值对每一对等权，每件输入均有 3 个种子。实物组 LPIPS 只计扫描。MEt3R 对六对相邻机位取平均。重建新机位未配对真实几何。
- [生成图读取器](index.html) 为静态 HTML。双击打开，可从输入或种子定位样本。红框和说明与原图分开保存。主文图在 paired，其他探索对照在 figures。三维高斯渲染在 fields，单行六张由左到右，机位见对应 JSON。

## 从冻结条件生成

在第三章环境中按下列示例重放，必要时将文件解压至同级目录。启动前确认有可用的显卡空档。guard.py 和 launch.py 默认在有其他计算任务时等待。脚本不会停止其他用户作业。新结果写入 checks/replay。没有额外预览生成步骤。GPU 或库版本变化可能造成结果差异。

```bash
cd /home/3d-lab/results/pilot-v1/report/inspect63
root63="$PWD"
source ../inspect61/setup.sh
cd "$root63"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
python3 launch.py "$Z" reproduce.py X215-123 A
python3 launch.py "$Z" reproduce.py X215-123 F
```

重建在一个新的工作副本执行。保持与 inspect61 的相对位置。仅运行两组时保持默认设置，历史局部试验结果不参与主表。prepare.py 在 CPU 上提取前景，pilot.py 用相同六台名义相机配准两次估计的位姿。重建导出文件和摘要是断点记录，清洁复测请使用没有 fields 的新副本。

```bash
source env.sh
CUDA_VISIBLE_DEVICES="" "$P" -B prepare.py
python3 launch.py "$P" pilot.py
```

在本地工作区以 inspect63 为当前目录，可重算统计、重绘六视图并生成阅读器。独立章节的图已随源码存放，文件不依赖 TeXPage 或原论文项目。

```bash
python3 -B summary.py
python3 -B collect.py
node main.cjs
node paired.cjs
node fields.cjs
node chart.cjs
python3 -B gallery.py
cd manuscript
tectonic chapter3.tex
```

另有 [探索记录](diagnostics.md)。local.py 在 CPU 上核对之前 42 组空间权重，slots.py 和 audit.py 为事后定位分析。可见性分析依赖服务器已有的相机和缓存，包含 35 个附加输入。原始记录见 visibility.csv 和 interior.csv，离线重算用 evidence.py 与 margin.py。它们不改变生成图像。

## 追加的跨类别样例

[additional.json](additional.json) 从已有结果提取逐视角分数，以 A、F、GT 的文件散列、种子、控制强度和步数核对来源。用 `python3 -B extended.py` 复算，每个标识的来源在 [additional_inputs.csv](additional_inputs.csv)。[additional.cjs](additional.cjs) 由归档 inspect62/cases 读取原图、两种输出和真值生成 18 页图册。原始对应目录在服务器同级 inspect62 与本地第三章第 22 子目录。该图册只列共享深度主消融，不包含其他几何重渲染试验。
