# 第三章 · 在固定六视图上选择 3DGS 重建器

**本批默认采用 GeoLRM。** 26 件物体各 3 个种子，六个新视角共 468 张图每种方法。三种方法都用 F 的同一组六张生成图与前景。保留全部 78 组。GeoLRM 的平均轮廓、感知距离和全图 PSNR 均最优。SplatAnything 在部分物体上效果更好。以本批平均质量选定单一默认后端，未逐例按真值挑选模型。

[离线图册与机位放大](index.html) · [逐物体统计](by-object.png) · [完整协议](protocol.md) · [总体与子集](summary.csv) · [配对结果和区间](paired.csv) · [逐物体](objects.csv) · [逐种子](pairs.csv) · [逐视图](views.csv)

## 先看三维形状

下载目录后可离线同步转动三种重建器的 3DGS。每页从保存的三套高斯重渲染 72 个等间隔角度。检验仅使用固定六个新机位的原始渲染，环视帧不参与打分。

[玩具小桌](turn/X210-42.html) · [五柱长椅](turn/N04-42.html) · [举手玩偶](turn/H05-42.html) · [双头龙玩具](turn/X212-42.html)

![同机位定性对照](comparison.png)

[小桌 N4](plates/X210-42.png) 的桌面在 FreeSplatter-O 下明显倾斜，另两种基本水平，SplatAnything 的桌腿分离更清楚。[长椅 N5](plates/N04-42.png) 的 GeoLRM 局部间隙更明显，靠背仍有粘连。该组整体指标由 SplatAnything 略胜。[双头龙 N4](plates/X212-42.png) 的 FreeSplatter-O 结果明显偏左，GeoLRM 和 SplatAnything 更居中。不能据此声称后端补出了缺失的头部。

![底座、机翼和脚部的局部差异](detail.png)

[衣架 N1](plates/N12-42.png) 的 SplatAnything 底座下出现向外延伸的薄片。[飞机 N2](plates/X211-123.png) 的同一模型在右侧机翼上方多出一圈红色结构。[机器人 N6](plates/H04-2026.png) 的两只脚在 SplatAnything 下几乎连在一起。GeoLRM 在这些位置保留了较干净的轮廓，其他位置仍可能有变形。

## 全部样本上的后端选择

| 重建器 | 轮廓 IoU ↑ | LPIPS ↓ | PSNR ↑ (dB) | 并集 PSNR ↑ (dB) | 对 FreeSplatter-O 两项改善 | 三个种子均两项改善 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FreeSplatter-O | 0.5517 | 0.1694 | 24.14 | 15.18 | 参照 | 参照 |
| GeoLRM | 0.6848 | 0.1187 | 25.65 | 16.24 | 66/78 | 18/26 |
| SplatAnything | 0.6730 | 0.1215 | 25.40 | 16.16 | 68/78 | 19/26 |

两项改善指相同输入、相同种子下新视角平均 IoU 上升且 LPIPS 下降。先取三种子均值，两个新后端各自比 FreeSplatter-O 有 23/26 件物体两项改善。GeoLRM 的 17 件合成物体与 9 件扫描物体分别为 0.7209 / 0.1126 和 0.6164 / 0.1303，均优于两个对照的同子集 IoU 与 LPIPS 均值。

- GeoLRM 减 FreeSplatter-O 的 IoU 均值差为 +0.1330，配对物体重采样 95% 区间 [0.0880, 0.1857]。LPIPS 差为 −0.0507，区间 [−0.0694, −0.0347]。
- GeoLRM 与 SplatAnything 直接比较，39 组两项均优，19 组均差，20 组各有高低。IoU 差 +0.0118，区间 [0.0028, 0.0227]。LPIPS 差 −0.0027，区间 [−0.0062, 0.0005]，不能断言感知质量稳定领先。
- 两种新模型使用生成器预设的机位，FreeSplatter-O 先估计相机。按 FreeSplatter-O 的旋转残差排序，[偏差较小的 39 组](camera-check.csv)中，GeoLRM 仍有 IoU 0.7068、LPIPS 0.1166，FreeSplatter-O 为 0.6538、0.1423。偏差较大的 39 组差距扩大。机位差异可能解释部分收益，这个事后分组无法隔离相机因素。
- 本次只比较同一 F 输入下的重建效果。选择 GeoLRM 不会改变六张生成图的 MEt3R，也不能把以往在 FreeSplatter-O 上测得的无引导与固定引导差异直接写成 GeoLRM 的收益。

## 局限

![部分失败样例](limitations.png)

[剪刀](plates/X216-42.png) 的指环、[玩偶](plates/H05-42.png) 的手肘在三种方法下都不够准确。[玩具车](plates/X174-2718.png) 是反例，三种子平均后 FreeSplatter-O 的 IoU 0.8109、LPIPS 0.0961 都优于两个新模型。车顶花纹在上游已改变。红框均为观察标记，示例按差异清晰度选择，不影响全量统计。

服务端保存 234 份 3DGS，逐一检查高斯数、数值、文件尺寸和摘要。对应清单为 [FreeSplatter-O](audit-fs.json)、[GeoLRM](audit-geo.json)、[SplatAnything](audit-splat.json)。Mac 第 37 组另有 4 件物体共 12 份原始 PLY，未上传至 GitHub。
