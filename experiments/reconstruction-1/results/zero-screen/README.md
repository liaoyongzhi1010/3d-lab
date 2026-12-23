# 3.1　同一件物体的六个视角能否由同一套几何解释？

先查 Zero123++ v1.1 的无引导输出。手工选取同一部件上能辨认的点，检查其他视角能否预测这个点的投影。优先复核 **玩具马鼻端** 和 **敲桩玩具的红桩顶面中心**。本轮没有测试深度引导的效果，也没有使用参考几何进行推理。

[输入、种子和原始输出摘要](pool.csv) · [逐视角标注和计算结果](landmarks.csv) · [完整性校验](panels.sha256)

## 两个主例与两个对照

![四个局部点的误差](figures/point-summary.png)

| 物体与标注点 | 用于测量的视图 | 生成图 RMS / px | 扫描参考 RMS / px | 解读 |
| --- | --- | ---: | ---: | --- |
| [10 玩具马](figures/full-10-42.png) · [鼻端](figures/point-10.png) | V2、V3、V4、V5 | 9.84 | 1.96 | V3 的预测点落在鼻端轮廓外，V4 也有较大偏移 |
| [71 敲桩玩具](figures/full-71-42.png) · [红桩顶面中心](figures/point-71.png) | V1、V3、V5 | 9.06 | 3.84 | 俯视图中红色顶面可见。木槌的连接变化另作观察，不混入点误差 |
| [39 恐龙](figures/full-39-42.png) · [尾尖](figures/point-39.png) | V2、V3、V5、V6 | 5.06 | 1.19 | 对视场角敏感。改用 55° 后两组误差的排序反转，降为备选 |
| [74 蘑菇玩具](figures/full-74-42.png) · [木槌头中心](figures/point-74.png) | V1、V3、V4、V5、V6 | 1.86 | 0.66 | 用作位置误差小的对照。木柄缺失仍属于复原错误 |

![玩具马鼻端的留一视角检查](figures/point-10.png)
![红桩位置检查](figures/point-71.png)

复核同一匹马的另外两份已有生成结果。保持输入、视角集合及选点规则，种子 [123](figures/point-10-123.png) 为 7.50 px，种子 [2026](figures/point-10-2026.png) 为 6.35 px。[六视图 123](figures/full-10-123.png) 和 [六视图 2026](figures/full-10-2026.png) 可一起复核。三个种子共享同一输入，不算三个独立物体。

## 需要人工判断的现象

| 输入与六视图 | 红框 | 本轮判断 |
| --- | --- | --- |
| [61 环形底座](figures/full-61-42.png) | [支脚](figures/check-61-42.png) | V2、V4、V6 近侧可见 4、4、3 个，参考为 3、3、3。各图近侧对应不同弧段，尚需确认同一支脚的对应关系。六图均封闭中心孔属于共同错误 |
| [71 敲桩玩具](figures/full-71-42.png) | [木槌](figures/check-71-42.png) | V1 木槌有圆柱形头，V3 杆与支架重合，V5 只见杆端。遮挡仍可能解释部分差异 |
| [17 兔形摇铃](figures/full-17-42.png) | [橙色挂件](figures/check-17-42.png) | V5 出现开口，V1、V6 看似连续。侧面投影可能遮住孔洞 |
| [05 木制小狗](figures/full-5-42.png) | [圆面](figures/check-5-42.png) | V2 两轮之间多出圆形木纹，现有证据不足以确认第三个车轮 |
| [72 配对板](figures/full-72-42.png) | [积木组数](figures/check-72-42.png) | 俯视生成图均为两组，实物有四组。保留为一致地猜错的对照 |
| [S10 三脚凳](figures/full-S10-42.png) | [凳腿](figures/check-S10-42.png) | 旧合成例，V4 最明显。V2 也有四个脚端，仅凭此无法推断视角互相矛盾。与编号 10 的 GSO 玩具马分开，[五个种子清单](stool.csv)不计入 76 件 |

## 数据与复核规则

- 68 件已有物体和 8 件新增 GSO 扫描物体均取种子 42。共 76 次联合生成、456 个视角，36 步，320 × 320。逐个浏览输入与 A 组图，选 27 件渲染匹配视角的扫描参考。另浏览其中 18 件的种子 123、2026 作探索。重点样本在观察输出后选择。没有据此估计模型总体失败率。
- [01–08](figures/sheet0.jpg) · [09–16](figures/sheet1.jpg) · [17–24](figures/sheet2.jpg) · [25–32](figures/sheet3.jpg) · [33–40](figures/sheet4.jpg) · [41–48](figures/sheet5.jpg) · [49–56](figures/sheet6.jpg) · [57–64](figures/sheet7.jpg) · [65–68](figures/sheet8.jpg) · [新增 69–76](figures/fresh.jpg)
- 名义相机的方位依次为 30°、90°、150°、210°、270°、330°，俯仰交替为 +30°、−20°，半径 2，视场角 47.1°。原点为每格左上角。生成图和扫描图独立选点。每次留出一个视角，用其他视角的手工坐标做深度加权线性三角化，迭代十次后回投到留出的视角，逐点记录欧氏距离。按同一物体所选视角取均方根。白点是标注，青色十字是回投位置。两组独立计算，无需跨组对齐。
- 对 40°、47.1°、55° 做敏感性检查，记录在 landmarks.csv。马鼻端和红桩的生成误差在这三档均高于参考。该指标同时受实际生成视角漂移、手工选点、表面遮挡和局部形变影响。单点偏差无法唯一确定原因，下一步应在同一物体补充多个锚点，先排除整体相机偏差。
- [极线与目标轮廓凸包检查](pairs.csv)按有向视图对统计。对距离前景边界至少 3 px 的像素，检查极线距目标凸包的最小距离是否大于 6 px。另将六图轮廓在 [192³ 网格和 5 px 容差](hull-192-5.csv)、[224³ 网格和 9 px 容差](hull-224-9.csv) 下求交并回投。这两项只检验外轮廓。灰色胶带 #65 与背景颜色接近，分割不可靠，未将其高误差列为案例。轮廓有支持也无法说明内部部件一致。
- 固定本页的输入、种子、视角集合和比较点后再做引导实验。若目标部件缺失或不可见，单独报告，不能将缺失误差记为零，或更换对方法更有利的物体。

## 复现

在已配置的 /home/3d-lab/chapter3 运行下列命令。旧批次使用服务器现有缓存。生成脚本会复用已完成的 A 组。S10 依赖已有 tracks3 缓存。

```sh
source env.sh
P=$LAB/envs/geometry/bin/python
Z=$LAB/envs/zero/bin/python
D=$LAB/results/pilot-v1/report/zero-screen
"$P" track_screen.py sheet
"$P" track_fresh.py assets
"$Z" track_fresh.py gen
"$P" track_screen.py compare 42 1 4 5 7 10 12 15 17 22 23 29 33 38 39 46 49 57 61 65 66
"$P" track_screen.py compare 123 10
"$P" track_screen.py compare 2026 10
"$P" track_fresh.py compare 69 71 72 73 74 75 76
"$P" track_stool.py
OPENBLAS_NUM_THREADS=1 "$P" track_epi.py
"$P" track_hull.py 192 5
"$P" track_hull.py 224 9
```

本目录 panels 中的 JPEG 为模型和参考渲染的拼版副本，未绘制框线。可直接从该目录重算局部指标和绘图，无需 GPU。需要 Node、rsvg-convert 和中文字体。

```sh
mkdir -p rebuilt
cp panels/*.jpg rebuilt/
node ../../code/track_landmarks.cjs rebuilt
node ../../code/track_screen.cjs rebuilt rebuilt
cmp landmarks.csv rebuilt/landmarks.csv
```

GSO 扫描来自 Google，[数据镜像和版本](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3/objects)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。图中使用扫描模型的新视角渲染和基于输入的生成结果，并添加了标记与说明。完整物体标识见 pool.csv。文献中的案例展示可参照 [Slice3D 补充材料图 14](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Wang_Slice3D_Multi-Slice_Occlusion-Revealing_CVPR_2024_supplemental.pdf#page=3)及 [Carve3D 图 11](https://desaixie.github.io/carve-3d/)。前者以 SyncDreamer 的椅子为例，后者包含 Zero123++ 对比。本页数值来自本项目。
