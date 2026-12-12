# 西电学术型硕士论文完整项目包

## 本项目包含

- `main.tex`：论文主文件，已经设置学术型硕士类型与六章结构。
- `xdupgthesis.cls`、`xdufont.sty`、`xdulogo.pdf`：XDUTS 研究生论文模板文件。
- `chapters/`：中英文摘要、致谢和六章正文文件。
- `figures/`：插图目录。
- `tables/`：表格示例。
- `references/references.bib`：参考文献数据库示例。

## 上传到 Overleaf 或 TeXPage

这两个平台可以使用同一个 ZIP 项目包：新建项目时选择“Upload Project/上传项目”，上传本 ZIP。ZIP 根目录含 `main.tex`，不需要再上传 `xduts-template` 子目录或额外下载 TeX Live 安装镜像。

上传后检查主文件为 `main.tex`，编译器选择 **XeLaTeX**，然后编译。中英文摘要、参考文献和致谢由 `xdupgthesis` 类根据 `main.tex` 中的文件路径自动排版。

首次使用时，请把 `main.tex` 中“待填写”字段和英文示例替换成你的实际论文信息；章节文件里的内容目前是写作占位提示。

## 目录用途

- 章节正文：编辑 `chapters/chapter*.tex`。
- 图片：上传到 `figures/`，正文中用 `\includegraphics{figures/文件名}` 引用。
- 表格：编辑或复制 `tables/example-results-table.tex`，用 `\input{tables/文件名}` 插入。
- 文献：在 `references/references.bib` 维护 BibTeX 条目；正文使用 `\cite{引用键}` 引用。

模板类文件来自 [XDUTS](https://github.com/note286/xduts)，版本为该项目 CTAN 包中附带的版本。模板源文件声明采用 LPPL 1.3c 或更高版本；西电校徽文件版权归西安电子科技大学所有。

模板格式、必填信息和学校最新要求，以 [XDUTS 手册](https://mirrors.cloud.tencent.com/CTAN/macros/xetex/latex/xduts/xduts.pdf)及研究生院通知为准。
