# 补充重建对照

本组复核既有实验，未更换采样参数、重跑生成或修补渲染。A 与 F 使用同一物体、种子及 FreeSplatter-O 后端。A 是 Zero123++ 无引导，F 用 TGS 的共享三维高斯在六个生成机位渲染相对深度，按固定强度 0.75 经 Depth ControlNet 引导。真值仅用于检查和评分。

[离线图册](index.html)　[快艇局部](boat.png)　[第一组红框图](structure.png)　[第二组红框图](more.png)　[完整记录](audit.csv)

## 可用于讨论的六个观察

| 物体和条件 | 生成与最终重建的对应现象 | 仍存在的问题 |
|---|---|---|
| [玩具快艇，原方向，42](plates/transfer-Q04-42.jpg) | 对照 V2 与 V4 的船底、N4 的双瓣轮廓和 N6 的重复红色躯干。加深度后这些重复明显减少。 | 人偶仍贴着船体，驾驶舱开口不清。 |
| [玩具马，123](plates/X214-123.jpg) | V2 和 V5 的后腿明显缩短，N1 也缺少后方支撑。F 恢复了向下延伸的后腿轮廓。 | 左右腿仍重叠，毛色和真实姿态有偏差。 |
| [球头立柱，2026](plates/X106-2026.jpg) | 无引导 V1、V5 的立柱之间出现细线，N6 仍可见。F 的横向连线显著减弱。 | 柱间间距偏窄，仅凭渲染不足以确认三维拓扑。 |
| [举手玩偶，2026](plates/H05-2026.jpg) | A 的手臂整体下垂，F 在 V4、V5 和 N2 恢复抬手姿态。这是输入姿态保真的例子。 | 手臂偏粗且贴头。种子 123 的两项重建指标均退步。 |
| [六柱衣架，2026](plates/N12-2026.jpg) | V3、V5 中向外扩张的底座收窄，N4 更接近目标长条形。 | 此处展示轮廓保真，球头间隙仍偏窄。 |
| [消防车，侧向，42](plates/side-Q05-42.jpg) | A 的 V3 和 N3 可见底盘外伸横杆，F 消失。 | 车轮与车身错误仍明显，MEt3R 从 0.2642 升至 0.2908。只适合展示局部变化。 |

## 解读与复算

人工按新视角渲染清晰度、差异可读性和平均 IoU 提高且 LPIPS 下降选择上述六张对照。它们是对第 35 组的定性补充，不构成独立测试集。每行每物体的 6 个 V 和 6 个 N 均完整保留，V、N 是不同的机位集合。统一的红框仅标注观察位置，未用于推理或评分。

[复核表](audit.csv) 包括 4 件开发物体的全部 12 组及其他 2 件 GSO 扫描物体在相同种子下的两个输入方向，共 16 条。selected=1 表示图示条件。both_better 要求 F 相对 A 的新机位平均 IoU 更高且 LPIPS 更低。MEt3R 衡量生成六图之间的相容性。两种重建指标改善不能单独证明生成冲突已解决。前景尺度、相机估计和遮挡也会影响对比。

完整统计见 [inspect78](../inspect78/README.md)。生成、重建步骤和 GSO 来源见 [inspect77](../inspect77/reproduce.md)。扫描资产来自 Google Research 的 [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。实验包含归一化、渲染、生成、重建及可视化。未修改用于评分的图像。

使用 Python、NumPy 和 Pillow，在本目录运行 `python3 -B examples79.py`。默认从同级 inspect77、inspect78 和 inspect69/archive 加载，亦支持 Mac 第 34、35、36 组的原目录结构，中文字体可用 CJK_FONT 指定。[选图清单](selection.csv) 给出每个机位的红框像素坐标和 F 组三维高斯的 SHA-256。Mac 下运行 `python3 -B examples79.py --check-models` 可额外核验六份 PLY。独立文件存在 models/fields、models/transfer/fields 或 models/side/fields 的物体与种子目录，大文件不入 Git。
