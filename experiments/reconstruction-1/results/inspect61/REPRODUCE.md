# 复核和复现

## 在本地看结果

打开 [index.html](index.html)，选择物体和种子，点击 V1 至 V6 查看该机位原始局部。页首大图保留所有机位。图像坐标和说明见 [labels.json](labels.json)。[paper](paper/) 保存论文插图的自包含 SVG 和部分双倍分辨率 PNG。原图与深度在 data/物体编号，联合采样原始输出和控制张量在 runs/物体编号-种子，配对真值在 truth/物体编号。举臂玩偶是单独的补充材料，放在 supplement。

- [第一批清单](plan.json) 和 [扩展清单](more.json) 决定输入与种子。每个样例从同一行的 640 × 960 原始图按行切成 3 × 2 个 320 × 320 视图。文件散列见 [hashes.csv](tables/hashes.csv)。
- [pairs.csv](tables/pairs.csv) 每行一整组四种方法。详见 [views.csv](tables/views.csv)。其中 v 表示 MEt3R 的起点，终点为下一视角，6 接 1。LPIPS 对照同编号 GT。空值表示无真值。[objects.csv](tables/objects.csv) 先平均各输入三个种子。实拍的 stable_KF 仅检查 MEt3R。
- [activation.csv](tables/activation.csv) 记录候选像素数、缩放矩阵均值、K 减弱控制的潜空间单元比例 affected、J/K 不同单元数和 F/K 图像是否相同。R 取自上轮已冻结的方向性判据 [angle.py](angle.py)。先看三个相对方向的候选面积几何平均值，最大值不低于 64 且极差与最大最小值之和的比大于 0.5 时用 K，其余用 F。只回放同输入同种子已生成的对应路径，不额外采样。该附加分析不参与四组主结果。
- [paired.csv](tables/paired.csv) 中差值是方法减对照。wins、ties、losses 按成组的物体和种子计，every 为每次都胜出的输入数。[joint.csv](tables/joint.csv) 只对有 GT 的输入计算两个指标同时改善。[sensitivity.csv](tables/sensitivity.csv) 给出去掉任意一个输入后的均值差范围。below 代表数值下降，重叠比例需单独解读。
- [counts.csv](tables/counts.csv) 中 primary 为 1 表示主阈值。球头检查红色顶部轮廓局部极小值，颜色阈值为 80 及上下浮动 10。椅背在 V2 第 130 行和 V5 第 140 行取红绿通道差大于 90 的连续段。工具第 120 行按背景均方根色差大于 10 提取连续段。两者行号各上下移动 4 像素，均要求至少 5 个连续像素。颜色阈值只用于读图。自动截线会误读短柱、阴影、与横杆粘连的齿身和偏移出截线的部件。原图优先。
- [development42.csv](tables/development42.csv) 复用 inspect59/contrast/routes.csv，取 origin 为 old26 或 seed 为 42 的行，保留 A/F/K 和三个指标。它与本轮定向复测有重复，分别统计。H17 由 [gesture.py](gesture.py) 从 inspect59 核对原始输出与评分散列后单列。

### 离线校验

核验脚本只依赖 Python 3 标准库。先校验，再在副本上重建统计和插图。重绘需要 Node.js、rsvg-convert 和中文字体，字体或渲染器不同可能改变文件摘要。

```sh
python3 -B verify.py
python3 -B tables.py
python3 -B diagnostics.py
python3 -B gesture.py
node counts.cjs
node compare.cjs
node gaps.cjs
node plates.cjs
node detail.cjs
node showcase.cjs
node pipeline.cjs
node flow.cjs
node results.cjs
python3 -B gallery.py
```

## A6000 上的复现

项目位于 /home/3d-lab，实验目录为 results/pilot-v1/report/inspect61。只在已配置的第三章环境执行。固定 TGS 浮点深度、编码条件、原始输入和参考图均已保存。模型权重和 CUDA 环境需沿用项目安装。由 [engine.sha256](engine.sha256) 锁定的十个共享脚本也保存在仓库相邻的 chapter47 及其 code/upstream 下，chapter47 为第三章既有实验编号。运行依赖项目原有目录结构，不是可直接在空白电脑执行的安装包。

|用途|环境|重要版本|
|---|---|---|
|预测几何和评价|envs/geometry|Python 3.10.12、torch 2.4.0、diffusers 0.31.0、transformers 4.46.1、gsplat 1.5.3、lpips 0.1.4|
|生成六视图|envs/zero|Python 3.10.12、torch 2.4.0、diffusers 0.20.2、transformers 4.29.2、accelerate 0.25.0|

下面第一组命令只在 CPU 复算空隙和控制强度，不需要显示器或真值图。最后一条针对三个示例，从归档的输入和冻结深度开始，重新生成预览、两种控制矩阵、四组输出及评分。按样例传参，默认只复测 X106-42。该脚本在实验目录旁新建独立 run61- 目录，不覆盖旧结果。不同运行时或浮点算子可能引起输出差异，以实际打印的 match 或 DIFF 为准。

```sh
cd /home/3d-lab/results/pilot-v1/report/inspect61
sha256sum -c engine.sha256
source setup.sh
CUDA_VISIBLE_DEVICES="" "$P" -B gatecheck.py
CUDA_VISIBLE_DEVICES="" "$P" -B gap_audit.py
CUDA_VISIBLE_DEVICES="" "$P" -B ablate_source.py
bash replay.sh X106-42 X082-42 N24-42
```

- [stage.py](stage.py) 核对 real37 和 real38 的已归档实物输入及深度。[expand.py](expand.py) 从原始实验库装入四个新增扫描和三个合成对象。depth 阶段对新增扫描执行冻结 TGS，truth 阶段另行准备真值，不将真值输入采样。三件合成的几何缓存来自 inspect57。旧 A/F/K 图有同一条件且散列可核对时沿用，新增种子按缺口生成。[variants.py](variants.py) 实现两种掩码。[extra.py](extra.py) 负责逐臂采样和复用记录。[evaluate.py](evaluate.py) 使用同一套评价器。
- 受控生成调用 Zero123++ v1.1、controlnet-zp11-depth-v1、半精度和 Euler Ancestral 调度器，timestep_spacing 为 trailing，36 步。J 与 K 权重文件完全相同时复用同种子 K 图及得分，文件中记录 reuse。未把相等的输出当成胜出。X082、N24 的 123 和 2026 沿用既有 K 输出，已有控制矩阵哈希，旧日志没有逐步 hook 轨迹。记录中 trace_K 为 0 表示缺失轨迹，不能视为逐步审计通过。
- [guard.py](guard.py) 检查占用和剩余显存。[launch.py](launch.py) 与 [warm.py](warm.py) 负责 CPU 预加载和空闲时续跑。新作业出现时只终止本实验自己的采样子进程，已落盘的完整结果可恢复。CUDA 显存上限比例为 0.255，检测间隔内可能短暂重叠。重放默认等待空闲 GPU。历史排队脚本仅记录当次执行过程，复现请走 replay.sh。
- 外部数据按原数据集许可使用。图示中 YCB 为实拍抠图，GSO 为实物扫描的渲染，另有程序生成的合成诊断物体。数据来源及原始输入哈希见各 data 子目录的 source.json，完整资产不随包分发。

## 局部诊断

[gatecheck.log](gatecheck.log) 的 42 行记录对应 CPU 复算的 84 个控制图。runs 中的 gate.npz 和 J-gate.npz 存储各视角进入潜空间前的二值候选 gaps 和平滑后的门控值 gate。[gap_audit.py](gap_audit.py) 在实际标注的 10 个输入上计算误填区域命中比例，所用真值掩码在 truth 各子目录的 masks.npz。用真值前景分别膨胀 0、2、4 像素得到三个口径，保留 [逐视角数据](tables/gap_views.csv) 和 [分组结果](tables/gap_summary.csv)。全前景统计量按各配对运行重复计入同一份 TGS 深度，各物体均为三个种子。

[ablate_source.py](ablate_source.py) 在相同候选上比较三维投影到源图外与逐像素投票。在 640 像素输入上向外容忍 4 像素，对其他 320 像素目标视图也容忍 4 像素。one、two 分别保留至少一票、两票的像素。source 保留投影在源图扩张前景以外的 J 点，K_source 额外要求通过 K 复核。见[结果表](tables/source_summary.csv)。宏平均仅在仍有保留像素的物体上计算，分母见 objects。逐像素位置检验不检查完整部件连通性，也没有直接代表生成性能。

## 独立章节稿

运行 `cd manuscript && tectonic chapter3.tex` 生成独立 PDF。排版使用 macOS 的宋体与冬青黑体。在其他平台应替换为可用中文字体。未覆盖论文工程。图片布局用原始 PNG 嵌入 SVG，红框、机位编号与图注均为单独图层。
