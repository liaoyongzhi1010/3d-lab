#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
node atlas.cjs
mkdir -p checks
{ echo '\documentclass{article}\usepackage[paperwidth=353.6mm,paperheight=170mm,margin=0mm]{geometry}\usepackage{graphicx}\begin{document}\pagestyle{empty}'
for f in figures/plate*.png;do echo "\\noindent\\includegraphics[width=\\textwidth,height=.99\\textheight,keepaspectratio]{../$f}\\newpage";done
echo '\end{document}'; } > checks/atlas.tex
tectonic -C --outdir . checks/atlas.tex
pdfinfo atlas.pdf|grep Pages
