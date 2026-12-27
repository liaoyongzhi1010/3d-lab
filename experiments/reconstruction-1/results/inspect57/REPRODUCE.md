# 第三章复核说明

## 阅读与范围

打开本地 index.html 可在正文之后切换六视图结果，点击图像查看原图。GitHub 直接阅读 [chapter.md](chapter.md)，[索引](README.md) 提供逐件图册。本文的主实验是共享三维几何与生成控制，评估到六视图为止。无模型训练、深度改写、候选筛选或网格提取。稿件与原始论文工程分开保存。

## 数据来源

- 生成资料来自 [chapter47](https://github.com/liaoyongzhi1010/3d-lab/tree/a88f913cd3590da95be393865c4e3b251f577b9e/experiments/reconstruction-1/results/chapter47)。既有 26 个主样本、6 个复测输入与种子组合，每个组合含 A/F/T/P 和 GT，另有 9 个 W，对应 generation/hashes.csv 中的 169 行。本轮复核所有哈希、每个物体的 6 视角和汇总表。R、D 使用独立的 rankgen 目录。H05 的固定组复跑只作程序一致性核对。
- 30 个几何输入及此前 5 个开发输入来自 [inspect55](../inspect55/README.md)。本机另存于同级 15-局部几何形态与粘连识别。GT 使用匹配相机 Z，C、R 的计算不读取 GT。生成输入与几何主组重合 G12/X210、G13/X212、G14/X216，另与 5 个开发输入全部重合。不同子集有 53 张不同的源图，仍有同类或相似合成物体。不合并计算显著性。
- 生成扫描样本和几何扫描样本都是资产渲染，手工挑选自现有数据池。test 为代码中的主组标签，不表示独立盲测。实验包括训练时未更新的预训练模型，并不能说明所有互联网图片或所有随机种子下的表现。
- 各目录之前可能重复使用同一字母。此处 A 无控制、F 固定 0.75、T 仅分时、P 原置信度分时、R 双分量排名分时、D 直接调节、W 视角错位。几何表中 confidence 指 C，opacity 指 α，concentration 指 −σ，support 指 S，thin 指法向厚度的相反数，rank 指 R。所有方法均以分数较高为更可信。
- 主方法和既有消融的均值、配对统计与复测数据在 generation 下。complete.csv、comparisons.csv、dual.csv、transfer.csv、leave_one_out.csv 为本轮核对表。dual.csv 中 both 要求 MEt3R 与 LPIPS 同时严格低于 A 和 F，没有把并列当作改善。IoU 另列。候选冲突区未经独立盲评，物体分数不等于部件修复率。
- 数组全精度保存在服务器，arrays.sha256 包含 35 份 data 与 26 份 gen 的置信度文件。本机 data 也保留 35 份全精度数组。GitHub 不上传 NPZ 和运行日志。原始 RGB 使用各模型和渲染器直接输出，绘图代码只负责排版、统计和标注。红框来源见上轮 boxes.json。图 3-10 是显式挑选的反例，24 像素方框、步幅 6、至少 95% 共同前景，正确像素比例高于 95% 或低于 5% 再取框内分数极值，见 regions.json。
- summary.csv 与 rank_summary.csv 分别为原几何量和追加排序。dev、test、generation 对应 5、30、26 个输入。*_views.csv 按视角、*_cases.csv 按物体。auc_surface 只比较共同前景的深度，auc_mask 只看预测点是否落入 GT 前景。无两类样本时该视角的 AUROC 跳过。good1 至 good5 是可靠像素比例，bridge1 至 bridge5 为错误连接核心的像素数。intervals.csv 按物体重采样，10,000 次，种子 5701。generation/paired.csv 是保留的早期原表，使用 4701，新增区间统一用 5701。

## 本机复核

以下命令从本目录执行。统计只需 Python 3.9 或更高版本标准库。复画需要 Node.js 25、unzip、rsvg-convert 和中文字体。

```sh
shasum -a 256 -c manifest.sha256
python3 check.py
python3 compare.py --png
node graphs.cjs
python3 build.py
```

核对既有 169 行原始图像时，用 python3 check.py ../chapter47/raw 代替上面的第一条 Python 命令。本机把路径改为同级 07-第三章实验总览与补充验证/raw，另可传 --arrays 核对 35 份深度评分原始文件。在本机具备同级 15 目录或服务器 inspect55 原数组时运行 node plot.cjs 重绘几何图。node examples.cjs ../chapter47/raw 重绘生成图册。颜色使用统一相机 Z 范围 1.20 到 2.75，越近越黄，超界值截断仅用于显示，置信度按 0 到 1 显示。红框位于目标相机，不能原样贴到不同机位的源图上。

## A6000 复跑

服务器位于 /home/3d-lab/results/pilot-v1/report/inspect57。依赖现有 /home/3d-lab/chapter3 环境、相邻 chapter47、paired43、inspect55、模型权重及数据集。仓库不打包权重，不能在空白机器上直接执行。需要从单图重新预测 TGS 时，使用相邻 chapter47 的 replay.sh 和 inspect55 的 run.sh。此处复用其归档高斯以隔离控制变量。

在相同 report 父目录另建空的运行目录，复制本目录的 py、sh、协议和样本清单及 before.sha256 文件，不复制 data、gen、rankgen。运行 bash run.sh。idle.py 等待设备空闲并在检测到其他进程时停止本次子进程，重启后跳过已完成文件。缓存目录中运行只复核已有结果。before.sha256 覆盖初始方案，R 是观察原分数后追加的探索，D 的设置见 direct-plan.md 与 before-direct.sha256。

rank_trial.py 使用原 chapter47/code/run.py 中的 P 调度器。仅在独立 rankgen 目录内调用，里面的 P.png 是该调度器运行时副本，已另存为 R.png 并标识 R.json。论文表中 P 总是指原始 chapter47 输出。direct.py 复用相同 13 路控制残差的缩放逻辑。score_R.json 和 score_D.json 由 chapter47 的相同 score.py 生成，推理代码只读参考图、深度条件和自身的高斯特征。图像一致性采用环形六对 MEt3R。GT 参与 LPIPS、IoU 以及几何分数评估，不参与选取条件或采样。
