# 已知区域保护与短轨迹复核

[主实验](../pilot-01/test/means.csv)使用 3 个验证场景、12 个测试场景。120 步的 D 相对等权 B 的真实留出全图平均变化为 +0.028 dB、+0.0030 SSIM、−0.0052 LPIPS，仍未全面超过 Flash3D。两项消融见[汇总表](test/macro.csv)。完整主实验名单和相机见 [pilot.json](../../configs/pilot.json)。

本轮将两个开发案例上的观察带回同一测试名单，在 120、500 步检查 B、V、P。测试集已使用过，结果仅用于复核。未据结果筛选样本。所有组都从同一份初始高斯开始，真实首帧全图监督、视频、轨迹、种子、学习率和每步机位相同。V 给几何覆盖区的视频权重 0.05，其他位置 1，按权重和归一化。P 在 V 之外增加可见区域初始渲染约束，具体见[预设配置](../../configs/region500.json)。

| 组别 | 留出 PSNR ↑ | SSIM ↑ | LPIPS ↓ | 可见区 PSNR ↑ | 新显露区 PSNR ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash3D | 24.257 | 0.8638 | 0.1012 | 25.756 | 21.222 |
| B 500 | 22.678 | 0.8164 | 0.1516 | 24.795 | 17.513 |
| V 500 | 22.732 | 0.8222 | 0.1414 | 24.999 | 17.515 |
| P 500 | 23.391 | 0.8536 | 0.1091 | 25.831 | 17.572 |

![配对差值](paired.png)

P 比 500 步等权优化减少了外观漂移。相对初始场景，全图 PSNR 仍低 0.866 dB，10 个可计算新显露区的场景里只有 2 个的该区 PSNR 更高。第 9 景从 34.80 降至 8.62 dB，保留在统计内。120 步 P 相对初始场景的全图 PSNR 差 +0.043 dB，配对区间跨零。

- [逐机位](test/views.csv)、[逐场景](test/scenes.csv)、[平均值](test/macro.csv)、[配对差值与区间](test/paired.csv)。按机位再按场景等权，区间按场景配对重采样 10,000 次。全图 12 景 36 机位，新显露区内部 10 景 29 机位。全图 LPIPS 用标量，区域用空间图均值，SSIM 全图用标准有效窗口，区域用局部 SSIM 图。开发集 [结果](dev/scenes.csv) 与主表分开。
- [相机与覆盖率](audit/coverage.csv)、[主实验采样和标定核验](audit/cases.csv)、[主实验耗时](audit/cost.csv)、[复核耗时](test/timing.csv)。初始化和生成均只运行一次。复核耗时不包含此前缓存的初始化及视频生成。
- 下列命令在第四章服务器目录运行，需要原始场景缓存及两个开发场景 500 步等权结果。先单独检查 V，再固定 P 与测试安排。模型、训练缓存和实拍图不随代码提交。

```bash
source env.sh
P=code/ch4/code
flock tmp/gpu.lock python "$P/region500.py" dev setup V
CUDA_VISIBLE_DEVICES="" python "$P/region500_metrics.py" dev V
python "$P/region500.py" test setup
bash "$P/region500.sh"
CUDA_VISIBLE_DEVICES="" python "$P/region500_audit.py"
CUDA_VISIBLE_DEVICES="" python "$P/region500_panels.py" maps dev end pilot test cases
CUDA_VISIBLE_DEVICES="" python "$P/region500_summary.py"
```
