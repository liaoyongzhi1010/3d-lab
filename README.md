# 3D-Lab

三维重建与攻击方向的论文、代码和实验管理仓库。

## 项目结构

```text
3d-lab/
├── paper/                     # 西电学术型硕士论文（XDUTS / xdupgthesis）
│   ├── main.tex
│   ├── chapters/
│   ├── figures/
│   ├── tables/
│   └── references/
└── experiments/
    ├── reconstruction-1/      # 重建方法一
    ├── reconstruction-2/      # 重建方法二
    └── attack/                # 攻击实验
        ├── code/              # 每个实验均有独立代码目录
        ├── configs/
        ├── data/               # 原始/处理数据说明与本机数据目录
        ├── checkpoints/        # 模型权重，本机保存，不进 Git
        └── results/            # 指标、图表和实验结论
```

每项实验目录各自包含 `code/`、`configs/`、`data/`、`checkpoints/` 和 `results/`。

## 写作与实验约定

- 论文从 `paper/main.tex` 编译，使用 XeLaTeX；先替换主文件里的个人信息占位符。
- AI 或人工修改后先检查 `git diff`，确认后再提交；不要直接提交未经检查的生成内容。
- 每项结果尽量关联代码版本、配置、随机种子、数据划分和运行命令。
- 大型数据集和模型权重不进入 Git；保留来源、许可、校验值和获取/生成步骤。
- 本仓库初始化没有创建提交，也没有推送到远端。
