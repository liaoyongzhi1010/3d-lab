# 从一张实拍照片到六个生成视角

这轮检查两个问题。第一，去掉凳腿和椅背的模板后，单图预测的深度能否减轻多视图生成的结构错误？第二，源图校正、置信度调节和翻转检查各自带来了多少额外改善？

![四组实拍对照](figures/overview.png)

## 先区分两种错误

- **输入保真度**。实拍三叶桨有三片。种子 123 的无引导 V1、V3、V4、V6 都能看到第四片。B、C、D、F 在这四张图里都恢复三片，中心孔仍有偏差。多张图一起生成了错误的物体，单看数量不能证明它们彼此矛盾。[逐组红框](figures/rotor-spot-123.png) · [三种子复测](figures/rotor-seeds.png)
- **跨视图冲突候选**。种子 42 的锅铲在 V1 看似单柄，V2、V3、V5、V6 的连接处出现分叉或三角空隙。原始深度固定引导已减轻分叉，个别侧视角大幅缩短。种子 123 和 777 未复现同样的无引导分叉。[局部对照](figures/spatula-spot-42.png) · [三种子复测](figures/spatula-seeds.png)
- **未完整恢复**。玩具飞机部件种子 42 的 V2、V5 出现悬空片，其他角度的连接方式也有变化。引导后出现新的环状结构。[局部对照](figures/plane-spot-42.png) · [三种子复测](figures/plane-seeds.png)
- **引导的副作用**。弹簧夹原始深度在 V2、V5 有凸起，加入深度后生成结果也出现凸起。翻转检查无法消除两次预测共有的偏差。[弹簧夹完整对照](figures/clamp.png) · [薄机翼反例](figures/wing-123.png)

所有红框都在生成后添加。它们标出供读者比对的位置，不作为模型输入。视角遮挡、透视缩短、内部凹陷和实际结构变化可能有相似的图像表现。这里只把疑似冲突标为候选，没有逐视角配准的真值，也没有测量最终网格质量。

## 配对范围和数据

18 张 YCB 实拍照片分别用种子 42 和 123 跑无引导筛查。根据结构难度和初筛观察挑选 10 张做种子 42 的五组对照，其中 8 张再做种子 123。三个重点案例追加 777。21 个物体与种子的组合，每个组合五种方法，另有 18 组仅用于筛查的无引导输出。共 123 组六视图、738 张生成视图。各组使用相同的参考图、种子和 36 步 Euler Ancestral 采样，单张 RTX A6000，预训练权重冻结。选例和补测都在观察结果后进行，适合分析失效模式，不估计总体发生率。不同种子复用同一物体与几何，不能当成新的独立物体。

[第一次筛查](figures/screen.png) · [复测一](figures/repeat1.png) · [复测二](figures/repeat2.png) · [复测三](figures/repeat3.png)

## 结果

表内均为轮廓冲突率，越低越好。前两列对 21 组配对统计。第三列先对同一输入的种子取均值，再给 10 件物体相同权重。末列按 21 对逐一比较。

| 方法 | 配对均值 | 配对中位数 | 物体等权均值 | 低于 A |
|---|---:|---:|---:|---:|
| A 无引导 | 0.874% | 0.486% | 0.751% | — |
| B 原始深度固定 | **0.474%** | 0.123% | **0.392%** | 16/21 |
| C 校正深度固定 | 1.127% | **0.115%** | 1.135% | **18/21** |
| D 校正深度自适应 | 1.290% | 0.193% | 1.243% | 13/21 |
| F 自适应加翻转检查 | 1.260% | 0.232% | 1.120% | 14/21 |

B 的平均冲突率最低，适合作为后续实验起点。C 有 14/21 组优于 B，但机翼部件种子 123 的 C 达 16.842%，A 和 B 分别为 1.675% 和 0.697%。C 在该例将容差从 1 增至 3 像素后降至约 4.15%，可见薄片对分割和相机误差敏感。F 在锅铲 777 达 8.092%。保留这些点，避免只报胜次。当前证据支持在部分输入上用预测深度改善轮廓相容性，尚无证据认为自适应或翻转检查带来稳定的额外收益。也没有证据表明感知质量维持不变。

![21 个配对的轮廓冲突率](figures/scores.png)

## 几何与引导

1. 实拍背景含转台和标定板。实验记录了每张图的整物体裁框（195 × 130 归一化坐标），分割器读取灰度三通道。前 8 个保留 U²-Net，另 10 个使用 BiRefNet General Lite。根据抠图质量更换分割器是预处理选择。输入前景最长边占 640 方图约 65%。在保留各张取景和分割器记录、将图像编号匿名化后，18 张输入重做预处理的 SHA-256 全部一致。新图可以直接提供干净背景的物体照片。分割和尺寸规范化仍会影响结果。
2. 预训练 TGS 读取三个相同的亮度通道及透明度。单图预测 16,384 个高斯。用源视角软轮廓 IoU 约束 28 × 28 平滑位移场和各高斯的不透明度，在垂直于相机光轴的方向更新高斯中心。优化 60 步，记录最佳状态，提升不足 0.005 时回退。18 张源图有 17 张应用校正，平均软 IoU 从 0.9461 至 0.9606。该指标也是优化目标，只检验输入端拟合。整个几何分支无需物体类别、部件数量、颜色阈值、对称性或预设部件位置。生成器保留彩色参考图。
3. 对同一高斯场，按方位角和俯仰角 (30, 30)、(90, −20)、(150, 30)、(210, −20)、(270, 30)、(330, −20) 投影。半径 2，名义视场角 47.1°。每张深度为沿相机光轴的期望距离，前景透明度合成值大于 0.5。分别编码成近黑远白的 320 方图，按行拼成两列三行，送入 Zero123++ v1.1 对应的预训练深度 ControlNet。
4. A 无引导。B 为原始 TGS 深度，C 为校正后深度，均固定强度 0.5。D 按照透明度、源视角支持度和深度标准差计算局部权重，边缘采用邻域扩张并保留可靠背景约束。残差的空间系数为 0.34 + 0.66w，时间强度在前 48% 保持 0.66，之后余弦衰减到 0.22。
5. F 把输入水平翻转，独立预测并校正，之后把高斯中心和方向变换回原坐标。对比六个相同机位的轮廓和深度，在预测分歧位置减弱控制，空间系数下限同步降至 0.06。该组检验一套组合策略，无法把变化全部归因于翻转。镜像变换作用在相机坐标，没有假设物体左右对称。上述组号只在本轮有效。

## 轮廓冲突率的定义与边界

仅在生成后，用图像边界的通道中位数作为背景，按三通道等权均方根差检测前景，去掉少于 48 像素的连通块。初版灰度评估漏掉机翼的浅色区域，已弃用。几何校正和采样都不读取这些评估掩码。

从每张图每个前景像素沿射线采样 144 个位置，光轴深度范围 0.9 至 3.1。若没有一个位置能同时投到其余五幅图的前景中，该像素计为冲突。每个视角先按前景面积归一化，六张等权平均。主列 err1 容许各坐标轴 1 像素偏差，err0 和 err3 为敏感性分析，err1_relaxed 仅要求其余五幅中四幅支持。面积和碎块数只辅助排查。该诊断只检验名义相机下的轮廓相容性。前景分割、取景、薄片、填孔和成像姿态都会改变指标，低值不能证明几何真实或视觉质量更高。球形轮廓对照为 0%，将其中一幅平移 40 像素后升至 20.69%。这与前面使用 GT 共见点的指标定义不同。

[配对均值](summary.csv) · [21 组同条件对照](pairs.csv) · [按物体汇总](per_object.csv) · [每组六视图](results.csv) · [逐视角记录](views.csv) · [几何与稳定性](geometry.csv) · [输入记录](sources.csv)

## 复现和新物体入口

代码位于 `experiments/reconstruction-1/code`。在已有第三章环境加载 `env.sh` 后，从该代码目录运行。P 使用配置好 gsplat、rembg、TGS 仓库和权重的 geometry 环境，Z 使用 zero 环境。分割器预训练权重需要提前缓存。程序按编号复用已生成的文件，新输入请使用新编号。

```bash
P="$LAB/envs/geometry/bin/python"
Z="$LAB/envs/zero/bin/python"
export PYTHONPATH="$LAB/envs/depth35:$LAB/repos/ml-sharp/src:$PYTHONPATH"
manifest=../results/real37/sources.csv
"$P" real37_photos.py $(awk -F, 'NR>1{print $4}' "$manifest")
"$P" real37_prepare.py --manifest "$manifest"
objects=$(awk -F, 'NR>1{print $1}' "$manifest")
ten="plane spatula clamp rotor arch wing shears chain drill mug"
eight="plane spatula clamp rotor arch wing shears chain"
three="rotor spatula plane"
"$P" real37_geometry.py $objects
"$P" real37_flip.py $ten
PYTHONPATH="" "$Z" real37_generate.py A 42,123 $objects
PYTHONPATH="" "$Z" real37_generate.py A 777 $three
PYTHONPATH="" "$Z" real37_generate.py BCDF 42 $ten
PYTHONPATH="" "$Z" real37_generate.py BCDF 123 $eight
PYTHONPATH="" "$Z" real37_generate.py BCDF 777 $three
"$P" real37_eval.py
```

任意单图可用以下命令另行测试。实验记录中的裁框只用于还原 YCB 照片的取景。

```bash
"$P" real37_prepare.py --image /path/to/object.jpg --key sample01
"$P" real37_geometry.py sample01
"$P" real37_flip.py sample01
PYTHONPATH="" "$Z" real37_generate.py A 42 sample01
PYTHONPATH="" "$Z" real37_generate.py BCDF 42 sample01
```

本轮原始数据目录为 `$LAB/results/pilot-v1/report/real37`。在原始数据包中，original.jpg 是实拍原图，input.png 是用作参考的 RGBA 图。raw.npz 和 opt.npz 存储六机位的数值深度、掩码、透明度、置信度与控制权重。以方法代号和种子命名的 PNG 是无标注输出，配套 JSON 记录哈希。以 -support.png 结尾的是轮廓诊断图，红色代表缺少五个机位的共同支持。用 `python3 real37_tables.py RAW OUT` 校验本次完整数据包、汇总表格。用 `node real37_figures.cjs RAW OUT/figures` 重新绘图，需 librsvg 的 rsvg-convert 和中文字体。GitHub 保留代码、结果表和对照图，完整原图和数值数组存放在实验服务器与本地。

## 数据来源

Calli 等，Yale-CMU-Berkeley (YCB) Object and Model Set，Berkeley high-resolution RGB。2026-12-23 通过 [AWS 开放数据](https://registry.opendata.aws/ycb-benchmarks/) 访问，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原图按实验需要缩放、裁切、提取前景并排版，生成图与深度由上述实验流程输出。每张原图的归档链接、文件名、校验值和裁框均在 sources.csv。
