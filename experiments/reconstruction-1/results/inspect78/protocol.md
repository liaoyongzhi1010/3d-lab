# 复现实验与比较边界

## 实验问题

在同一组生成视图上，检验更换三维重建器是否改善最终 3DGS 的新视角渲染。锁定原生成器、种子、前景和真值，使用三种重建设置。主比较使用 F，A 是检验引导收益能否传递到不同后端的对照。后端不会改变输入它的六张图，因此生成阶段的 [MEt3R 和 LPIPS](../inspect77/stage-summary.csv) 沿用第 34 组。重建端单独报告 6 个新机位与对应真值的指标。

- 开发集有 17 件合成物体、9 件 GSO 扫描物体。每件复用 3 个种子，通常为 42、123、2026，X174 沿用 2718、123、2026。新增 6 件 GSO 物体在两个输入方向各测一次，均为种子 42，分别报告。两轮新增样本为同一批物体。所有 GT 由已知资产渲染，GSO 是扫描资产的渲染图。
- A 和 F 使用同一输入、同一种子、同一套名义机位，Zero123++ v1.1 联合去噪 36 步。A 无深度控制。F 由 TGS 预测单个高斯场，渲染六张相对深度图，Depth ControlNet 固定权重 0.75。详见[上游推理](../inspect77/transfer/inference.md)。深度图来自单图预测，评估真值在推理中不可见。
- 六张生成图的方位角与仰角依次为 (30,30)、(90,−20)、(150,30)、(210,−20)、(270,30)、(330,−20)，每张 320 × 320。六个新机位为 (90,0)、(270,0)、(115,12)、(190,15)、(305,0)、(40,0)。坐标相对输入方向，半径 2，视场角 47.1°。用灰底和 320 × 320 分辨率评分。
- 数据组织相同。每一组的 RGB、U²-Net 前景摘要均核对通过。按行拆分后合成 512 × 512 白底图。两个后端有各自的输入尺寸和渲染实现，实际比较的是完整的重建设置。

## 三种重建设置

1. FreeSplatter-O 直接复用 [inspect77/pilot.py](../inspect77/pilot.py) 对应的 3DGS、相机和渲染结果。估计焦距和位姿，按不透明度至少 1/255 过滤，使用原生渲染器。
2. DA3 自估机位。按 [DA3-GIANT-1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1/tree/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19) 配置加载预训练高斯分支。白底图转 8 位，面积插值到 504 × 504，按 ImageNet 归一化。调用模型的 infer_gs，保留默认参考视图策略。掩码按相同几何顺序近邻缩放。保留源像素属前景、尺度为正且不透明度至少 1/255 的高斯。使用世界空间 wxyz 四元数和二阶球谐，经 gsplat 渲染。保留所有二阶球谐系数写入 PLY。
3. DA3 加机位条件。第二项的输入和渲染保持不变，另给出生成器的名义内外参。以首相机为基准，平移按相机中心的中位距离归一化。遵循 [DA3 高斯分支](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/model/da3.py#L245-L282) 的实现，仍用网络解码位姿。平移同步 [GS Adapter](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/src/depth_anything_3/model/gs_adapter.py#L88-L118) 的尺度调整。只给输入视角相机设定，不提供评估用新机位图像或真值深度。

**配准与评估**　两个模型都以旋转正交配准、相机中心最小二乘拟合到名义机位，再把评估相机变换到各自预测的坐标系。FreeSplatter-O 保留上一轮的尺度截断范围 [0.45, 2.2]，DA3 使用自身单位下的正比例尺度，非正或极小值用均方根尺度兜底。未按真值物体框重新裁剪或拟合位姿。相机角残差以生成器设定为参照，误差可能同时来自实际生成偏离设定和姿态估计。

## 先导复核

先在 fields78.py 中列明的 8 对上验证机位输入路径，随后用完全相同的封装扩展至其余 82 对，原先 8 对各计一次。起初用像素中心检查回投影时，第一组中位偏差为 5.76 像素，在写结果前停止。检查模型源码后，按预测的 XY 偏移修正验证坐标，保持推理和渲染不变。各输入图每隔 12 像素抽样，将高斯中心投回来源相机，检查与像素中心加预测偏移的距离。记录的 median_ray_error_px 只是坐标实现的自检，不能说明预测真实几何的精度。生成时先导与后续脚本各有摘要记录。

[比较汇总](overview.csv) 的 main_exclude_pilot_ids 另去掉先导中涉及的 4 个开发物体的全部种子，检查剩余 22 件。此项为事后敏感性分析，先导样本没有从总表删除。比较所用数据是开发样本和小规模补充样本，未据此声明开放类别泛化。

## 离线复算

需要 Python 3、NumPy 和 Pillow。复算从上一轮归档直接读取原图和评分，LPIPS 采用已核验图像与脚本摘要的 AlexNet 0.1 评分记录，其他图像指标从原始 PNG 重算。统计方向见 [stats78.md](stats78.md)。作图使用 macOS 冬青黑体，其他系统可指定环境变量 CJK_FONT。图中的红框来自 compare78.py 和 selected78.py 的人工标注，仅用于检查，未参与评分。

Git 仓库默认使用同级 inspect77 和 inspect69/archive。在 Mac 第 35 组目录中运行时，先指定同级第 34 组的路径。

```bash
export CH3_BASELINE="$PWD/../34-固定深度全流程与跨类别验证"
export CH3_ARCHIVE="$CH3_BASELINE/replay/inspect69/archive"
```

```bash
python3 -B stats78.py --strict
python3 -B stats78.py --conditioned --strict
python3 -B pilot78.py
python3 -B overview78.py
python3 -B compare78.py
python3 -B selected78.py
python3 -B report78.py
python3 -B plate78.py --strict
python3 -B gallery78.py --strict
node test78.cjs --strict
```

最后一行是可选的离线图册测试，需要 Playwright 和 Chrome。overview.csv 的 vs_FS、vs_DA3 为机位条件组减去对应参照的配对均值，lo、hi 为物体级 10000 次自助抽样的百分位区间。wins、losses 分别要求 IoU 和 LPIPS 同时改善、同时退步，单位为物体与种子。triplets.csv 每一行对应三套重建结果，POSE 表示 DA3 机位条件组。

## 在原实验环境重建

A6000 实验目录为 /home/3d-lab/results/pilot-v1/report/inspect78。需已有的 chapter3 geometry、metrics41、inspect72、inspect77 和上游生成归档。请在同级空目录中只复制脚本后运行，防止旧的完成记录导致跳过。脚本查验代码包、配置与权重摘要，新增依赖仅安装到实验子目录。Python 3.10.12，torch 2.4.0，gsplat 1.5.3。DA3 使用 bfloat16 自动混合精度，模型参数冻结。保留第三章共享锁、让出机制和本进程显存上限。重建种子固定为 42，图册种子标记的是上游生成的随机种子。

```bash
bash setup78.sh
bash run78.sh --check
bash run78.sh
bash eval78.sh --once
bash posed78.sh
bash complete78.sh
python3 -B audit_ply78.py
```

两种 DA3 的 PLY 分别在 fields 与 conditioned/fields 下，新增物体在对应的 transfer 或 side 子目录下。每个物体和种子的 A、F 有独立相机文件。服务器保留高斯模型，代码仓库只含校验摘要、相机、渲染、指标及图册，不含模型权重与 PLY。

## 数据来源

GSO 资产来自 Google Research 的 [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。图中包含重渲染、缩放、模型生成与框选。资产名、来源、模型和纹理摘要见上轮 [数据说明](../inspect77/reproduce.md) 和各 gt 子目录。合成数据来自第三章的已有生成脚本。DA3 模型卡标注 CC BY-NC 4.0，本次限研究比较，未再分发权重。

## 本地模型索引

- models/selected 保存 H14-2026、H04-42、X174-2718、X211-42 的 F 组 FreeSplatter-O 高斯场，分别对应 [精选图](selected.png) 的四行。完整六视图与重建新机位在 selected 子目录，表格见 [selection.csv](selection.csv)。四组由人工检查原始渲染后选出，保留真值对照和误差。V3、V5 的框分别用于观察玩偶侧脸与机器人手臂。仅凭单一投影看不到手臂，无法断定三维模型完全缺少该部件。
- models/H05-42、models/X082-42、models/X214-42 各含 A 和 F 两份自估机位的 DA3 高斯场。models/pose 下的同名目录各有一份加入机位条件的 F 组高斯场。对应的 FreeSplatter-O 文件在第 34 组 models 中。
