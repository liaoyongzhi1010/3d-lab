# 第三章局部引导复现说明

## 在本机复核

从本目录运行。Python 3.9 或更高版本即可校验分数。运行 stats.py 会重建 CSV。它核对每件输出、图像哈希、种子、预测深度、预览、36 步每步 13 路残差及逐视角均值。复核先于重算，避免覆盖校验清单。

```sh
shasum -a 256 -c manifest.sha256
shasum -a 256 -c frozen.sha256
shasum -a 256 -c confirm.sha256
python3 stats.py --png --k --extra --repeat-k
```

在本机第三章的第 18 个目录中，原始 A、F、同机位 GT 及上一版 D 分别取自第 07 和第 17 个目录。仓库使用相邻的 chapter47/raw 与 inspect57/rankgen。查验时使用下列脚本，重绘需要 Node.js 25、rsvg-convert 和中文字体。论文图中各方法的裁剪坐标和红框相同，全部来自归档输出，输入图显示完整物体。SVG 保留文字、框线和内嵌原分辨率图像。2 倍 PNG 只提高排版分辨率。

```sh
raw='../07-第三章实验总览与补充验证/raw'
prev='../17-几何可靠性与第三章定稿资料/rankgen'
if [ -d ../chapter47/raw ]; then raw='../chapter47/raw'; prev='../inspect57/rankgen'; fi
python3 check_sources.py "$raw" "$prev"
node show.cjs "$raw"
node scan.cjs "$raw"
node repeat_scan.cjs "$raw"
FULL=1 REVIEW=1 EXTRA=1 K=1 REPEAT_K=1 node paper.cjs "$raw"
node chart.cjs
python3 gallery.py
```

帧顺序为每行两格、三行六格。每格 320×320。RGB 感知距离和掩码 IoU 与同机位 GT 比较，MEt3R 在六组环形邻接生成视图间计算。cases.csv 每物体每方法一行，views.csv 的 v 对应单视角和从该视角出发的一对。paired.csv 的差值为 after 减 before，绝对差不超过 1e-7 记平。每组以物体为单位配对重采样 10000 次，随机种子 5801，报告均值差的百分位区间。输入已观察过，因此区间只描述这批样本。repeats.csv 含三个指定对象的种子复核，extra_views.csv 只含追加的视角。J 仅对三个对象的种子 42 放宽距离判据。

扫描线只做可视检查。X082 检查 V2 的 y=130 和 V5 的 y=140，筛选红绿通道之差大于 90 的连续区间。N24 在 y=120 检查相对图像边缘中位背景的 RGB 均方根差大于 10 的连续区间。长度至少为 5 像素。scan.csv 另列阈值变化，repeat_scan.csv 提供上下偏移 4 像素的结果。某些角度能看到局部断点、暗色边缘或重叠，扫描线段数不保证等于完整部件数。图中数字只标注种子 42 的可见截面。红框、编号、类别、GT 均不参与引导。

## 服务器重跑

在 A6000 的 /home/3d-lab/results/pilot-v1/report/inspect58 中使用相邻 chapter47 的 plan.sh、code、raw 与 inspect57/gen 的归档 TGS 几何。环境与权重见既有 [chapter47](../chapter47) 和 [inspect57](../inspect57/REPRODUCE.md)。使用新目录重跑时只复制源码、协议、reference 和代码校验清单，保持相邻依赖的相对位置。含已有结果时采用断点恢复。不要覆盖现有日志。

```sh
bash run.sh >job.log 2>&1 &&
bash extra.sh >extra.log 2>&1 &&
bash confirm.sh >confirm.log 2>&1 &&
bash repeat_k.sh >repeat_k.log 2>&1
source setup.sh
CUDA_VISIBLE_DEVICES="" "$P" old_strength.py
python3 stats.py --png --k --extra --repeat-k
```

run.sh 运行 E 并在 X082 复跑固定引导。extra.sh 生成两组新种子的 A、F、E 及主种子的 J。confirm.sh 在相同 26 件物体运行 K。repeat_k.sh 在原种子先逐件验证 K 控制图哈希，再复用追加的 A 运行 K。idle.py 检查显卡活动，繁忙时等待，运行期间发现其他 CUDA 进程只停止自己的子进程。服务器侧 GT 仅供独立评测步骤读取。每个主试验的 prep.json 记录控制矩阵哈希和各视角统计，gate.npz 中包括对齐轮廓、候选空隙和缩放前的抑制图。gate_stats.csv 中 E_affected_ratio 是 E 专属的前景比例，cells 为各方法自身的强抑制格数，含扩张边缘。seconds 是单次受控采样耗时，不含生成 A。

仓库不含模型权重、服务器日志、NPZ 数组和中间缓存。本机另有 arrays.sha256，可用 shasum -a 256 -c arrays.sha256 核验。probe.py 和 probe.cjs 是单独的深度轮廓检查，后者依赖相邻 inspect55/data 中的 truth.npz。该检查和 review.csv 中按像素变化挑出的局部观察角度不用于生成或打分。
