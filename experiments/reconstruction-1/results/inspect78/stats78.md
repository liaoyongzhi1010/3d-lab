# 第三章后端配对统计

## 先看哪个对照

| 对照 | 基准 base | 比较项 test | 能回答的问题 |
|---|---|---|---|
| backend_F | FreeSplatter-O 使用 F | DA3 使用 F | 已有的固定深度引导流程换后端后是否改善 |
| backend_A | FreeSplatter-O 使用 A | DA3 使用 A | 去掉前端深度引导后，后端优势是否保留 |
| guidance_DA3 | DA3 使用 A | DA3 使用 F | 共享深度带来的收益是否传递到 DA3 的新机位 |
| guidance_FS | FreeSplatter-O 使用 A | FreeSplatter-O 使用 F | 同一批已回传对象上的旧流程参照 |

A 是无深度引导的六视图，F 是同一参考、同一随机种子、固定深度强度 0.75 的六视图。每个后端接收同一组 RGB 和同一份 U²-Net 掩码。后端各自的预处理分辨率、相机估计、坐标配准和高斯渲染等步骤都可能影响结果。主比较使用各自估计的输入位姿，均以相同的六个名义新机位渲染。切换后端不会改变已经生成的六视图及其 MEt3R。

## 机位条件对照

主组的 DA3 只看图像。另在 `conditioned/` 中单独评估接收六个名义相机内外参的 DA3。这里的名义机位来自生成器的预设，实际重建仍用 DA3 预测的相机，因此 `da3_nominal=0`。两组共享 FreeSplatter-O 参照。条件组的 backend_A 和 backend_F 同时涉及后端和可用机位信息的差异，不能单独归因于 DA3。若要观察给定机位条件的作用，按 split、id、seed 和 contrast 配对两个目录中 backend_A 或 backend_F 的 test 值。

[条件组均值与区间](conditioned/backend-summary.csv)、[条件组双优率](conditioned/backend-wins.csv)、[条件组相机诊断](conditioned/backend-poses.csv) 沿用同一套指标。所有条件组 CSV 都有 `da3_mode=pose-conditioned` 标记。相机诊断的 `pilot=1` 标出先导 8 对，含主集 4 对、transfer 和 side 各 2 对。完整统计复用这 8 对，再加 82 对补跑数据，每对仅计一次。两个目录的结果分别统计。

核验每个 A、F 的 `script` 和 `pilot_script` 分别匹配 `fields78.py` 和 `posed78.py` 的 SHA-256。先导名单取自 `fields78.py` 的 PRIORITY，名单外还要核验 `completion` 与 `complete78.py` 一致。相机诊断分别保存两臂的高斯适配尺度 `adapter_scale`、学习到的像素偏移中位数 `offset_px` 和扣除该偏移后的重投影误差中位数 `median_ray_error_px`。三项均须有限，最后一项须在 [0, 5) 像素。该误差检查高斯中心投回原相机时的坐标一致性，无法验证物体形状或新机位的真实精度。

## 怎样读表

- [均值、变化和区间](backend-summary.csv) 每行给出一个分组、一项对照的一个指标。delta 始终是 test 减 base。IoU 和 PSNR 越大越好，LPIPS、miss 和 extra 越低越好。IoU 通过透明度大于 127 得到前景，另报 64 和 191 两个阈值。miss 与 extra 的分母都是真值前景面积，extra 可能超过 1。PSNR 是全图分数，union_psnr 只在预测和真值前景并集内计算。
- [两项均改善的比例](backend-wins.csv) both_better 要求同一对的新机位 IoU 严格提高且 LPIPS 严格下降。both_worse 要求两项均退步。另分仅一项提高、至少一项相等。object_weighted_rate 是各物体内部双优率的均值。objects_both_better 先对同物体各个种子的指标取均值，然后判断是否双优。all_seeds_both_better 只在种子齐全时判定每个种子是否都双优，分母是 complete_objects。新增物体只有一个种子，不能判断跨种子稳定性。
- [逐物体](backend-objects.csv)、[逐种子](backend-pairs.csv)、[逐视角](backend-views.csv) 按 split、id 和 contrast 查找。视角编号和方位角相对当前单图输入。新机位的渲染质量只能间接反映三维结构，分数改善不能排除局部断裂、重复和朝向错误。
- [未同时改善的记录](backend-failures.csv) 包含单项改善和平局，与两项均退步分开。该文件只作诊断，汇总不删除任何已完成的差结果。
- [相机诊断](backend-poses.csv) 给出各流程六个输入机位相对名义姿态的平均旋转角残差，单位为度。生成器本身可能偏离名义机位，因此不能将残差全部归因于重建器。如果使用已知名义相机，因位姿由实验条件指定，角残差不用于比较估计能力。
- [待回传清单](backend-pending.csv) 列出缺失的 DA3 文件。没有齐备的 A 与 F 时，该物体和种子的四组配对均不入表。文件存在但哈希或几何核验失败时会终止，原有 CSV 不会被新结果覆盖。

## 分组与不确定性

主集 all 为 26 件、每件 3 个随机种子，其中 synthetic 17 件、GSO 9 件。transfer 与 side 使用同六件新增 GSO 物体、种子 42，后者整体转 90°。两个角度分别汇总，不能当成 12 件独立物体。合成物体中有相似结构，新增物体也按结构目的选取，结果不代表任意实拍对象。

同一物体和种子内，先对六个新机位取算术均值。同一物体内对可用配对种子取均值，最后各物体等权。用 NumPy 随机种子 7401 对完整的物体配对量进行 10000 次有放回抽样，取第 2.5 和 97.5 百分位。少于两个物体时区间留空。部分回传的统计只描述当时已完成的样本，且不同物体可能有不同数量的可用种子。最终结论以严格完整核验为准。

## 复算

需要 NumPy、Pillow 及上一轮 inspect77 的数据、inspect69/archive 的生成图归档。默认在本目录运行并将 CSV 写回本目录。

```bash
python3 -B stats78.py
python3 -B stats78.py --strict --check-only
python3 -B stats78.py --strict
```

机位条件组按以下命令单独复算。首条命令支持部分回传，第二条只检查全量数据，最后一条在 90 对全部核验通过后写入条件组目录。

```bash
python3 -B stats78.py --conditioned
python3 -B stats78.py --conditioned --strict --check-only
python3 -B stats78.py --conditioned --strict
```

如果目录结构不同，用 `--previous` 指向 inspect77，`--archive` 指向 inspect69/archive，`--current` 指向含有生成脚本和 `conditioned/` 的 DA3 实验根目录，`--out` 指定单独的 CSV 目录。也识别 CH3_PROJECT、CH3_BASELINE 和 CH3_ARCHIVE。使用 `--conditioned` 时默认在 `--current` 下的 `conditioned/` 读写，拒绝将 CSV 写入主组根目录。`--nominal` 仅供另做固定输入位姿的独立实验，不能和 `--conditioned` 同用。

逐项核验旧计划、输入、参考图、预测深度、生成图、前景、真值、评分脚本、DA3 脚本和权重记录、渲染、透明度以及相机文件摘要。对新机位额外检查相对旋转、归一化相机中心与内参，允许两个重建器的全局坐标系和尺度不同。离线重新从 PNG 计算全部轮廓与 PSNR 指标。LPIPS 采用已核对图像来源和评分脚本的原评分记录。PLY 只核对重建和评分记录中的摘要，未在此脚本内读取大文件。
