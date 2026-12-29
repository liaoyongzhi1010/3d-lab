# 原始资料与复核步骤

## 打开结果

- 离线双击 index.html。主实验一组一个 JPG，保留六张原图和六个新角度。可切换到新机位 RGB、生成前景和新机位透明度。details 下是人工复核的非随机局部放大案例。
- 主集使用既有归档。plan.json 的 A、F 两项分别给出相对服务器报告根目录的文件路径和 SHA-256。本仓库对应的 RGB、输入、GT、深度和 MEt3R/LPIPS 原始分数在相邻的 inspect69/archive 下，保留相同相对路径。相机、前景、渲染和分数在本次 fields、gt、novel 子目录。
- 服务器使用 /home/3d-lab/results/pilot-v1/report/inspect77。主集 PLY 在 fields/物体-种子/A.ply 与 F.ply，两轮补充在 transfer/fields 和 side/fields。文件分别对应上游输入，不能将 A、F 的相机混用。GitHub 只存 PLY 摘要、相机、输入及渲染，避免把大模型纳入 Git。Mac 本轮目录的 models 留有 H05、X082、X214 种子 42 的六份 PLY。
- 新物体 transfer 和 side 子目录各自包括选择清单、来源、输入、六个深度条件、TGS 高斯、RGB、分数和最终 3DGS 渲染。side 重复使用同六件物体。每个子目录中的 review.json 只用于画框和说明，查阅它不会改变数值。

## 离线重算

在 Git 仓库的 experiments/reconstruction-1/results/inspect77 中运行。需 Python、NumPy、Pillow，绘图采用 macOS 中文字体。stats77 读取相邻的 inspect69、inspect72、inspect74 和 inspect75。若使用独立的 Mac 目录，可把 CH3_PROJECT 设为上述 results 目录。局部离线验证不依赖远程控制连接。

```bash
python3 -B stats77.py --strict
python3 -B novel77.py --strict
python3 -B chart77.py
python3 -B plate77.py
python3 -B details77.py
python3 -B novel77.py --transfer --strict
python3 -B novel77.py --side --strict
python3 -B transfer/album77.py --strict
python3 -B side/album77.py --strict
python3 -B sensitivity77.py
python3 -B gallery77.py
```

离线脚本按对象配对复核原始评分、输入哈希、相机与新机位图，独立从 PNG 重算新机位轮廓 IoU 与 PSNR。MEt3R 和 LPIPS 读取模型打分文件。test77.cjs 可用 Playwright 和 Chrome 检查图册。

## 在已有 A6000 环境重跑

本轮依赖服务器既有 chapter3 环境、模型权重、chapter47/code、inspect65/66 的生成文件及 inspect72 共享锁。没有打包第三方权重或远端账号配置。重跑应在新实验目录中保留同级依赖，并复用现场的 GPU 让出机制。主集使用既有基线，启动前把同机 inspect72/guard.py 复制到运行目录，或把其目录加入 PYTHONPATH。依次执行如下命令。

```bash
source env.sh
export PYTHONPATH="$PWD/../inspect72:$PYTHONPATH"
bash prepare.sh
CUDA_VISIBLE_DEVICES="" "$P" -B gt77.py
bash run.sh
bash score.sh
```

新增物体的推理细节见 [inference.md](transfer/inference.md)。在 transfer 目录 source ../env.sh 后执行 "$P" -B assets77.py、bash infer77.sh 和 bash after77.sh。side 目录对应替换为 assets_side77.py。先保留 transfer 的原始扫描资产目录。after77.sh 在六组 F 已完整保存后串行或按共享锁调度评分与重建。新目录重算时不要复制任何完成标记以免触发断点跳过。脚本使用第三章共享锁，其他项目正在运行时应等待。评估真值单独准备，推理入口只读单张输入及前景、参考图和预测深度。

## 图像与模型来源

扫描模型来自 Google Research 的 [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-google-research/) 及 [hugging-3d/gso-objects](https://huggingface.co/datasets/hugging-3d/gso-objects/tree/ee2e4626a191aaea219749b67ff50b07878a9ff3/objects)，依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。处理包括归一化、视角渲染、裁剪、参考图转换、生成、重建和对照排版。具体资产 ID 与纹理摘要在各 gt/物体/meta.json 中。合成物体由第三章的 ch42_shapes 和 visible31 提供。观察用框和图注均为本轮后加。论文中的图片仅作为分析参考，图册内均为本项目数据。
