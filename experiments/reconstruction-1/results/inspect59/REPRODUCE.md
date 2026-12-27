# 复现与核验

## 数据边界

固定的 K 来自 [上一轮](../inspect58/README.md)。本轮不改变 TGS、Zero123++ v1.1、Depth ControlNet、相机、36 步采样器、权重或检测参数。13 个输入见 pool.json。10 个合成输入与 3 个扫描资产渲染未进入上一轮 26 件生成主表，但以前做过几何诊断。旧例 N10、N24 的 42、123、2026 读取自上一轮的 repeats.csv，本目录的副本为 reference.csv。H05、H13、H14 存入 archive 供回看，不计入新数据。首轮 H17 与上次的 H13 是同种设计的不同输入角度。物体数量按输入 ID 计，不等于不同三维资产或类别数。

首轮评分前锁定 protocol.md 与 plan.json。复测对象依据无引导结果与物体类型选取。supplement 是看到首轮 K 的结果后追加的探索组，单列。测量单位为同一物体同一种子的一整组六视图。六组环形相邻对计算 MEt3R，LPIPS 和前景 IoU 比较同机位 GT。使用相邻 chapter47 的 score.py 及其原有模型。训练权重和环境未打包。

## 本地离线复核

在本目录运行。Python 3.9 及以上只用标准库即可核验分数。先检查清单再重新生成。GitHub 存储 RGB、控制图预览及表格，本地另存 gate.npz、运行日志和哈希。macOS 的 shasum 在 Linux 可以换成 sha256sum。

```sh
shasum -a 256 -c manifest.sha256
shasum -a 256 -c frozen.sha256
python3 stats.py
python3 contrast/review.py
node chart.cjs
python3 gallery.py
```

stats.py 先验证三臂采样 SHA256、种子、GPU 型号、参考图、深度、GT、控制矩阵哈希、13 路残差的 36 步记录以及逐视角分数的均值。K 与 F 比较，绝对差不超过 1e-7 记平。两项同时改善要求 K 的 MEt3R、LPIPS 分别严格低于 F。beats_AF 进一步要求同时严格优于 A。跨种子均值先在物体内计算，再对物体等权。95% 区间通过以物体为单位配对重采样 10000 次得到，种子为 5901。组内物体少且有同类模型，区间只作描述。

表中 screen 为首轮 13 组，repeat 为其中六件每件三个种子，包括已出现在首轮的 42。add 为三个新增输入各三个种子，anchor_new 为既有两个输入各两个新种子，anchor_all 再含上一轮三个种子。各行有重叠。pairs.csv 包括标明 previous 的六行历史结果。cases.csv、hashes.csv、views.csv 只计本轮。sensitivity.csv 每次去掉首轮一件物体以检查均值对单例的依赖。objects.csv 是按输入汇总的结果。不要把多个种子、视角和重复组相加当作独立物体。

## 重绘

使用 Node.js 25、rsvg-convert、unzip 和中文字体。maps.cjs 与 region_check.cjs 需要本机的 gate.npz。若仅从 GitHub 下载，跳过这两条，直接使用已附的 gate.png、gates.csv、region_check.csv。页面离线可用。

```sh
shasum -a 256 -c arrays.sha256
node maps.cjs
node region_check.cjs
node bulbs.cjs
node plates.cjs export
node plates.cjs arms
node plates.cjs selection
node plates.cjs vanish
node plates.cjs maps cause H17-42-5 N30-42-5 N05-42-4
node plates.cjs detail raising H17-42-5 H17-123-5 H17-2026-5
node plates.cjs detail sticking N30-42-5 N30-123-5 N30-2026-5
python3 redraw.py
node chart.cjs
python3 gallery.py
python3 report.py
```

手臂区域等矩形是看过首轮输出后选的诊断范围，保持相机和种子间定义一致，未用于模型。region_check.cjs 的 H17 V5 观察窗为 x∈[48,178)、y∈[13,153)，红色像素条件 R−G>70 且 R−B>75，仅用于衡量这只玩偶可见袖子的面积。没有按颜色检测任意物体的部件。控制图中黄色表示空隙判据命中，青色表示 40×40 控制单元扩张和平滑后的减弱区域。mean_scale 测量控制图采样前的区域均值，不能解释为模型全部层的实际输出差。图中相同位置的红框属于事后视觉标注。相机背向、转身和遮挡会使数量难以判断，不能以颜色或单幅图断言部件在三维中消失。

## A6000 复跑

使用服务器 /home/3d-lab/results/pilot-v1/report/inspect59 所在的现有第三章环境。复跑时建平级空目录，只复制脚本、协议、pool.json、plan.json、frozen.sha256 与 supplement 的脚本、锁定清单和计划，保留同级 chapter47、final42、check01、inspect55、inspect57 和既有模型。GPU 只通过 idle.py 串行进入，若发现其他 CUDA 进程，停止自己的工作子进程并在空闲时从已完成的样本继续。已有文件可续跑，独立复跑应使用新目录。

```sh
set -e
source setup.sh
sha256sum -c frozen.sha256
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" stage.py >stage.log 2>&1
nice -n 18 python3 idle.py "$P" depth.py >depth.log 2>&1
bash fixed.sh >fixed.log 2>&1
bash main.sh >main.log 2>&1
bash supplement/run_add.sh >supplement/add.log 2>&1
```

stage.py 核对历史无引导 A，准备参考图与独立的 GT。depth.py 对已有的 TGS 高斯重新渲染六张深度，检查与既有深度的轮廓完全一致且最大数值差小于 1e-5。补充组用同一权重新推理 TGS。control.py 只读 A 和 TGS 预测，不读目标。generate.py 复用原 residual hook。score59.py 在采样完成后才将同机位真值用于评测。生成 K 时需要 A 预览，因此多一次无引导采样，不属于相同推理成本。

五齿对照的数字来自每个 320×320 视角上 y=120 的截面。对复核结果与真值，在 RGB 上相对背景中位数的均方根差大于 10 时记为前景，连续宽度至少 5。将 y 改为 116 和 124，阈值改为 8 和 12，共九种组合，结果保存在 teeth.csv。K 的四个截面计数对这九种设置稳定。GT 为低对比灰色，部分阈值会漏检，图中 GT 另用合成模型的已知数量核对。数字不代表六视角重建件数。未对 A 和 F 自动编号，灰色背景和粘连两者均可造成误计。

灯头分离检查用于同一机位 V5 的局部诊断，N26 另检查 V2。N26 的 V2 真值在高阈值 45 下检测不到灯头，只用 25 和 35 核认该角度真值。bulbs.cjs 在 RGB 原图上取 R−B > 2t 且 G−B > t 的像素，统计至少 120 像素的八连通区域，主读数 t=35。用 t=25 和 45 复核。plate-bulbs.png 中每个数字标记一个连通区域，编号按重心从左到右。N10 种子 123 的 F 在三个阈值下分别为 1、2、2，K 均为 4，GT 均为 5。N30 复测九种种子与阈值组合均为 1、1、6。N03 真值本身会出现 3 或 4 块，不能用这个观察窗判断其灯头个数。此检查依赖颜色，只用于解释选定样本的结果。模型运行阶段没有读入这些色彩条件、标注、数量或类别。

## 新增方向性检查与未用种子

在同一目录运行 python3 contrast/review.py。程序只向 contrast/angle.py 传入有序的六个空隙面积，先算支持和方向性再查分。一条记录在对照表中只出现一次。contrast/history.csv 的前 26 行来自上轮 26 个输入的原始种子，其中 X214 为 2026、X174 为 2718，其余为 42。末四行是 N10、N24 的 123 和 2026。若重新生成此归档，需有同级 inspect58，运行 python3 contrast/prepare_old.py。上一轮已生成的分支沿用旧评分，原始来源见相邻目录。

contrast/plan.md 和 angle.py 的校验值见 protocol.sha256。新增种子 5903 在相邻服务器目录 inspect59x 复测。四个输入都生成 A 和 F，只有方向证据通过才另行生成 K。其余输入的 R 直接使用 F，既不产生第二个候选结果，也不使用各自评分选组。R 在推理时仍比单次 F 多用一次 A 预览。contrast/routes.csv 记录方向选择，contrast/summary.csv 的 all_first 取 26 个历史输入加 16 个本轮新输入，每个仅一个种子。all_repeat 则只纳入预选的 6 个、追加的 3 个与两个旧例，取各自原来的 3 或 5 个种子。fresh 单列新种子。两项均改善以 1e−7 为容差，配对差值按输入重采样 10000 次，种子为 5903。独立的原方法汇总 summary.csv 保留先前约定的 5901，因此区间尾数可能有差异。各表重叠组不能相加。

在已复现完整 inspect59 的同级环境，进入 inspect59 后运行 bash contrast/start.sh 即可从头生成新种子独立对照。新建平级 inspect59x 存放输出，复跑需避免与原结果混用。此次因 GPU 短暂空闲时反复让出，补充组最后几次生成及后续运行通过 contrast/warm.py 和 contrast/resume.sh 调度。它们沿用同一本机模型、采样器、推理脚本和评价脚本，将扩散权重在 CPU 预先加载。出现其他计算进程时，只结束自己的 GPU 子进程，已完成的文件保留。调度器不保证切换瞬间绝对无重叠。

sockets.csv 的 N26 红色灯座使用 R−G > t 且 G−B < 45 的八连通区域，至少 120 像素，t 为 55、65、75。主读数 65。上下相接的黄色灯头与红色灯座分开测量。rake.csv 对六齿 N28 使用与五齿 N24 相同的截面方法，数值可能受阈值和阴影影响，不能替代逐图复核。
