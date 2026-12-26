# 单图前表面点云能否缓解大视角拉伸

这次只改视频模型的条件序列，检查生成帧能否提供可用的监督。无 3DGS 参数更新。第一批三个旧验证场景共四条轨迹，厨房使用两种运动范围。保留全部轨迹，独立测试集未变。相机转角没有计入平移，走廊和沙发以平移为主。

## 方法核查

- [Scene Splatter，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Scene_Splatter_Momentum_3D_Scene_Generation_from_Single_Image_with_CVPR_2025_paper.pdf) 在潜空间约束已知内容，再用渲染高斯尺度导出的权重融合约束分支与普通生成分支。普通分支仍使用渲染条件。[公开推理入口](https://github.com/shengjun-zhang/Scene-Splatter/blob/main/scenesplatter.py#L379-L406) 首段只生成一次，后续段才运行两个分支并优化高斯。论文公式 13–15 和代码的数值处理有差异。这里没有复现其动量或多轮优化。
- [UAR-Scenes，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Bose_Uncertainty-Aware_Diffusion-Guided_Refinement_of_3D_Scenes_ICCV_2025_paper.pdf) 用相机控制的视频扩散生成伪视角，通过傅里叶风格迁移对齐外观，按语义分割不确定性控制高斯更新，并做自适应增密和剪枝。论文写 MotionCtrl，[公开脚本](https://github.com/sarosijbose/UAR-Scenes/blob/main/long_scene_generation.py#L290-L312) 使用相机射线嵌入和视频条件，[配置](https://github.com/sarosijbose/UAR-Scenes/blob/main/configs/config.yaml) 指向 CameraCtrl 的 SVD 权重。不能据此将任意遮罩处理归因给作者。
- [ViewCrafter](https://drexubery.github.io/ViewCrafter/) 使用点云渲染序列作为条件。本文试验保留 Flash3D 的前表面深度和标定轨迹，使用[同样的 PyTorch3D 渲染设置](https://github.com/Drexubery/ViewCrafter/blob/main/utils/pvd_utils.py#L345-L360) 将首图 RGB 点云逐帧投影。没有重新估计相机或使用多张输入图。与原来只涂黑靠右连通区域的方案相比，可见区的采样、边缘和其他空洞也会变化。

## 对照和指标

原始 Flash3D、以其渲染生成的视频和点云条件视频在同一末帧比较。复用已有未遮挡视频，点云条件另生成一次。保持真实首帧、25 帧、512×320、相机、种子 123、DDIM 50 步、perframe_ae=True 以及提示词固定。运行时逐一锁定 GPU，分进程释放模型。厨房大转角另列黑色遮挡与 50% 软遮挡的既有生成结果。

[末帧表](endpoints.csv) 按原图前表面深度重投影的固定几何区域报告。new 是去掉边界后的未覆盖区域，可能含投影误差。MAE 采用 8 位 RGB。局部 SSIM 和空间 LPIPS-Alex 先在整图计算再按位置平均，边界外也有影响。这是生成机位与实拍的诊断，不能作为优化后 3DGS 在未见机位的成绩。[轨迹统计](averages.csv) 对较短的三条轨迹逐帧求区域 MAE 后等权平均，仅使用该区至少 100 像素的帧。厨房大转角只诊断末帧，不与短轨迹混算。[耗时与显存](cost.csv) 为各阶段内部计时和 PyTorch 峰值。

![末帧分区诊断](metrics.png)

## 独立开发样本

先排除旧名单及相同来源链接，只用位姿和第 0 帧，选取角度在 10°–20.5° 且运动相对平稳的候选，按最接近 15° 的相机确定终点。10 个候选中人工预选 3 个室内场景，覆盖窗框和书架、开放式厨房与地板、客厅和门洞。[固定名单](dev15.json) 包含每条轨迹的 25 个生成机位和 3 个保留机位。[几何诊断](dev15.csv) 只检查 Flash3D 初始化、源视角标定与投影覆盖，预选时没有读取候选目标图或比较视频。该批用于开发，不进入盲测表。

## 追加对照

预选的三个样本中，开放式厨房（9e2a8cc5f32dd46b）在相近转角下未覆盖面积最小。先固定此样本，再完成同一个相机轨迹的原条件和点云条件生成，随后解码对应验证帧。另两条仅完成初始几何检查。[开放式厨房逐帧](open.csv) 和[末帧分区指标](open_metrics.csv) 单列，不与第一批混合。

[偏色检查](color.csv) 为额外的事后诊断。分别对两种生成结果，在目标机位的原图可见区内部计算重投影 RGB 减生成 RGB 的逐通道中位数，把三个偏移量加回整张生成帧并截断到 8 位范围。偏移量估计不读取实拍。该近似只能检查全局色偏，未实现 UAR-Scenes 的傅里叶风格迁移，也不能验证局部结构是否真实。

## 复核命令

在第四章实验根目录使用既有 pilot、kitchen20 及两种遮挡缓存和 priqa 的 PyTorch3D 环境。依赖 Noto Sans SC 字体与 LPIPS-Alex 缓存。初始化新场景只需运行一次。

```bash
source env.sh
P=code/ch4/code
bash "$P/frontpoints.sh"
for c in hard kitchen; do python "$P/frontpoints_eval.py" "$c"; done
bash "$P/frontpoints_audit.sh"
python "$P/frontpoints_pool.py"
python "$P/frontpoints_dev.py" prep
bash "$P/frontpoints_dev.sh"
python "$P/frontpoints_panels.py" preview
python "$P/frontpoints_panels.py" summary
python "$P/frontpoints_graph.py"
bash "$P/frontpoints_open.sh"
python "$P/frontpoints_color.py" hard kitchen hall sofa open
python "$P/frontpoints_color.py" evaluate
python "$P/frontpoints_crops.py"
```

## 结果解读

- 开放式厨房（15.08°）在新显露区内部有 21 个机位达到 100 像素。对应的轨迹平均 MAE 为 Flash3D 27.97、原条件 22.69、点云 30.12。点云条件在末帧增加了窗框，但其位置不完全准确，附带新增盆栽。末帧新显露区空间 LPIPS 分别为 0.596、0.512、0.479。可见区的轨迹平均 MAE 则为 14.53、16.90、17.04。此对照的原条件与点云视频生成耗时 86.03、86.21 秒，点云渲染 4.76 秒。
- 沙发场景 19 个有效机位的新显露区平均 MAE 为 64.16、61.47、53.54。走廊为 5.02、28.52、51.06。两者末帧缺口都约 8%，表现差异很大。缺口面积本身无法判断是否值得采纳生成像素。
- 厨房大转角的点云条件生成了形状清楚的门洞，实拍是窗户。新显露区末帧 MAE 从原条件 56.78 上升至 71.06，校色后为 62.47。开放式厨房点云条件校色也有反例，误差从 55.93 升至 71.01。保持可见区并在新显露区检查结构延续性值得进一步验证。
