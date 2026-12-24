# 第三章方法选取与文献对照

## 主图怎样取舍

![共享几何条件](figures/overview.png)

**研究问题**　给定一张已分离前景的物体图和预训练多视图扩散模型，如何在无需再训练的前提下，缓解物体从不同方向看时的部件缺失、姿态矛盾和重复结构，同时保留原图外观？

**最短路径**　同一输入分成两路。彩色图像作为外观参考，亮度与前景轮廓交给 TGS。将同一份三维高斯从六个目标相机渲染为深度，按行拼接送入 Depth ControlNet。Zero123++ v1.1 一次输出六个方向。

| 原图中的模块 | 在当前实现中的地位 | 正文处理 |
|---|---|---|
| 居中裁剪、图像编码器、VAE | 原图分支要保留。它向模型提供参考图的全局与空间信息 | 合并为一条“参考图像”箭头，预处理写在实现细节 |
| 六视角联合去噪 | 这是 Zero123++ 的生成主干 | 主图保留模型名称和输入输出。步数、调度器、潜变量尺寸列入设置表 |
| 共享三维高斯与相机对应 | 产生互相配准的六张深度图，是这里检验的几何约束 | 主图用同一物体的三维预测和六张深度讲清楚 |
| 源轮廓校正和置信度 | 不是运行固定深度所需的步骤。校正源图可能改变不可见侧 | 原方法和新版分别做对照，避免将校正与调度的联合结果归因给其中一个 |
| 高斯交换 | 可独立开关。需要几何投影可靠、视角共见和特征可比才能有帮助 | 放到增量消融，对照旧版 N→C、固定 B→D 和新版 R→G |

## 同类研究提供了哪些证据

| 来源 | 已有工作 | 对本项目的直接启示 |
|---|---|---|
| [Zero123++ 论文](https://arxiv.org/abs/2310.15110)、[官方模型实现](https://huggingface.co/sudo-ai/zero123plus-pipeline/blob/main/pipeline.py)和[深度条件示例](https://github.com/SUDO-AI-3D/zero123plus/blob/main/examples/depth_controlnet.py) | 已有图像条件、六格生成和可加载的深度 ControlNet 权重，示例给出 36 步和 0.75 控制强度 | 本组固定 0.50 延续原有配对基线。0.75 是官方演示参数，本批没有声称击败所有固定强度 |
| [TGS · CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zou_Triplane_Meets_Gaussian_Splatting_Fast_and_Generalizable_Single-View_3D_Reconstruction_CVPR_2024_paper.pdf) | 从单张输入预测点云和三平面特征并解码三维高斯 | 一次预测供六个相机复用。遮挡侧仍是模型推断 |
| [MVD-Fusion · CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Hu_MVD-Fusion_Single-view_3D_via_Depth-consistent_Multi-view_Generation_CVPR_2024_paper.pdf) 与 [ConsistNet · CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_ConsistNet_Enforcing_3D_Consistency_for_Multi-view_Images_Diffusion_CVPR_2024_paper.pdf) | 前者使用深度引导的三维跨视角注意力，后者将多个视角的特征聚合至三维再沿相机射线回传 | 共享几何有先例。学习过的特征融合和直接平均扩散潜变量有不同的假设 |
| [SyncTweedies · NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ad1efab57a04d93f097e7fbb2d4fc054-Abstract-Conference.html) | 在多实例空间中同步去噪后的干净样本估计，包含高斯纹理生成任务 | 支持尝试在干净样本估计上建立联系，但任务和对应关系的可靠性有差异 |
| [Ouroboros3D · CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Wen_Ouroboros3D_Image-to-3D_Generation_via_3D-aware_Recursive_Diffusion_CVPR_2025_paper.pdf) | 利用去噪过程中的多视图估计重建高斯，再将渲染结果反馈给后续去噪，包含模型微调 | 本项目一次预测固定几何，节约了循环重建，但错误高斯也会贯穿全部时间步 |
| [MIRROR · ICML 2025](https://proceedings.mlr.press/v267/xing25b.html) | 免训练地追踪相邻视角中的同一物理点，使用对应区域的信息校正采样 | 与本课题目标最接近。一个高斯可能覆盖前后两个表面，编号相同不能保证对应正确 |
| [WAVE · ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Park_WAVE_Warp-Based_View_Guidance_for_Consistent_Novel_View_Synthesis_Using_ICCV_2025_paper.pdf) 与 [VistaDream · ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Wang_VistaDream_Sampling_multiview_consistent_images_for_single-view_scene_reconstruction_ICCV_2025_paper.pdf) | 分别探索由几何变换引导注意力和噪声初始化，以及在场景反向采样中引入一致性约束 | 提供冻结网络的思路。它们的场景设置和本项目的六视角物体任务不同，不能照搬其数值 |
| [MEt3R · CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Asim_MET3R_Measuring_Multi-View_Consistency_in_Generated_Images_CVPR_2025_paper.pdf) | 使用重建和特征比较评价多视图一致性 | 联合报告共见范围和相同机位的 LPIPS，并回查目标部件。整体分数无法直接判定腿数或姿态 |

## 论文可以怎样界定贡献

研究范围可定为**冻结多视图扩散模型的单图三维先验引导与可靠性分析**。已有工作覆盖了深度条件、三维特征回传和免训练纠偏。将预训练模块串联、使用固定时间窗或改一个强度系数，都不足以单独支持“首次提出”或普遍领先的论断。

本研究能直接验证三件事。第一，预测得到的统一三维形状在什么情况下能约束不同角度的部件。第二，什么条件下它会把错误同步到所有视角。第三，调节控制残差和直接交换潜变量分别带来什么代价。可用源图、六角度深度、无引导与固定对照、可见部件复核、同种子消融和失败样本说明。

若继续研究跨视图交换，优先检验一个部件是否在两个视角都可见，再考虑交换信息。可比较双向投影回环误差、深度前后顺序和不连续边界。当前版本只使用高斯可见权重、相机方向和潜变量相似性，尚未实现独立的双向几何校验。

## 两条写作边界

1. 同一组图对同一只手给出互相矛盾的姿态，支持内部冲突的观察。六个视角一起多画一条腿属于共同形状偏差。后者仍有价值，需要单独说明。
2. 当前的渲染和真值配对使用受控相机。三维先验、置信度及时间调度在推理时均不接触真值。结果只验证生成视图，不能写成已经验证网格或最终重建质量。
