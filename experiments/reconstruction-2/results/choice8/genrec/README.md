# 约 20° 六景的生成先验核验　GenRec 阶段

已在 A6000 完成六个开发场景，全部场景纳入。每景比较同一端点，未优化三维高斯，另保留 GEN3C 的独立比较。场景内先统计，场景间等权。原始图片、生成帧和模型留在服务器。local compare.html 为离线滑动查看器。

|方法|区域|PSNR ↑|SSIM ↑|LPIPS ↓|缺失轮廓召回 ↑|
|---|---|---:|---:|---:|---:|
|Flash3D|首帧可见内部|20.730|0.7754|0.1813|—|
|ViewCrafter 1024|首帧可见内部|17.820|0.6621|0.2263|—|
|GenRec|首帧可见内部|22.174|0.7638|0.1263|—|
|Flash3D|新显露内部|14.451|0.6369|0.5538|定义基准|
|ViewCrafter 1024|新显露内部|14.250|0.6105|0.5067|3.53%|
|GenRec|新显露内部|15.100|0.6104|0.3816|17.89%|

## 观察

- 030 旋梯的楼梯踏步和扶手轮廓更接近实拍。GenRec 新显露内部的三项是 25.05 dB、0.8085、0.1827。红框里的大部分像素按首帧深度被分为可见或边界，不能将整幅图的改善全部归于新显露区域。
- 038 红木厨房右侧吊柜的分缝更清晰，最右侧却像深色玻璃，并未正确恢复木柜。013 的窗格和水龙头出现，窗格比例和吊灯位置仍有偏差。
- 123 恢复了分隔拱口的柱子，未恢复另一侧栏杆。102 没有补出桌边的黑椅。078 把挂画和墙面生成成玻璃门。
- 六景新显露区 LPIPS 全部低于 Flash3D 和 ViewCrafter。PSNR 分别有 4 景和 3 景较高。SSIM 均值落后 Flash3D，与 ViewCrafter 接近。由此不能声称全面胜出。

## 核验方式

首帧前表面深度投影和 z-buffer 区分可见、新显露和独立边界。沿用 trust7 的高分辨率粗渲染、ViewCrafter 1024 和原始掩码，统一至 512×320 网格后取行 5 至 314，即有效 512×310。SSIM 与 LPIPS（AlexNet 0.1）按空间响应汇总，感受野跨越分区。用 Canny 提取边缘，要求距粗渲染任一边缘超过 2 像素，实拍缺口能在候选新增边缘 2 像素内找到明暗方向差不超过 30° 的对应则命中。局部误差仅是诊断。房间静态结构与渲染相机配准、光照及纹理均可能影响结果。未校色、未用目标图矫正相机、挑种子或更新权重。

[GenRec 官方代码](https://github.com/atcelen/GenRec/tree/8e6ae6fe1631b46cb6a1dca4d40289eca4ab4513) 配合 [GenRec 权重](https://huggingface.co/atcelen/GenRec) 和 [DA3](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE)。从同一首图估计 DA3 深度，用与首帧参考深度的有效像素比例中位数统一尺度。预计算深度分支锁定相机，目标 RGB 全零占位。用真实首帧和轨迹第 3、7、10、14、17、21、24 个目标位置，生成 7 张图，最后一张对应约 20°。种子 123，25 步，guidance 1.5，depth_filter_thresh 0.05，8192 像素查询分块。冷启动另计。单景生成 41.8 至 54.1 秒，最高 PyTorch 保留显存 18,676 MiB，DA3 分进程峰值 9,522 MiB。ViewCrafter 输入同一真实首帧和连续 24 个粗渲染，未调整原视频。

在服务器第四章工作目录运行 choice_genrec_setup.sh、choice_genrec_fetch.py 和 choice_genrec_run.sh all。评估命令为 bash code/ch4/code/choice_tables.sh flash view genrec。逐景数据见 scenes.csv，红框见 roi.csv，正向配对改善见 paired.csv。
