"""Build the chapter guide, offline reader and named sections of the existing wiki."""
from pathlib import Path
from html import escape as esc
import csv,sys,statistics as st,collections,xml.etree.ElementTree as et
p,tmp,rev=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
def read(s):return list(csv.DictReader((p/(s+'.csv')).open()))
scores=read('scores');ys=read('ycb');geom=read('geometry');su=read('summary')
def f(n):return f'{float(n):.3f}'
def pct(n):return f'{100*float(n):.3f}%'
def avg(rows,col):return st.mean(float(x[col]) for x in rows)
def sub(rows,**keys):return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
def one(rows,**keys):
    r,=sub(rows,**keys)
    return r
def ym(s,c,a):return float(one(ys,obj=c,seed=s,arm=a)['err1'])
objs=sorted({x['obj'] for x in ys})
assert len(ys)==72 and len(objs)==18
pairs=[(s,c) for c in objs for s in (42,123)]
def ywin(s,c):return ym(s,c,'B')<ym(s,c,'A')
def ysum(seeds):
    t=[x for x in pairs if x[0] in seeds]
    return [str(len(t)),*[pct(st.mean(ym(*x,a) for x in t)) for a in 'AB'],str(sum(ywin(*x) for x in t))]
same=sum(all(ywin(s,c) for s in [42,123]) for c in objs)
with (p/'real_pairs.csv').open('w') as z:
    w=csv.writer(z,lineterminator='\n');w.writerow(['obj','seed','A_unsupported','B_unsupported','lower_B','A_pieces_views','B_pieces_views'])
    for s,c in pairs:w.writerow([c,s,ym(s,c,'A'),ym(s,c,'B'),int(ywin(s,c)),*[one(ys,obj=c,seed=s,arm=a)['separate'] for a in 'AB']])
url='https://github.com/liaoyongzhi1010/3d-lab/blob/'+rev+'/experiments/reconstruction-1/results/story40/'
md=[];web=[];blocks=[];sections=[]
def add(x,m,h):
    blocks.append(x);web.append(h);md.append(m)
def finish():
    name='part'+str(len(sections)+1)
    xml='\n'.join(blocks)
    t=et.fromstring('<root>'+xml+'</root>')
    assert len(list(t.iter()))<475
    print(name,len(list(t.iter())),t[0].text)
    (tmp/(name+'.xml')).write_text(xml)
    sections.append(name);blocks.clear()
def h(s,n=2):
    tag='h'+str(n);b='<'+tag+'>'+esc(s)+'</'+tag+'>'
    add(b,'#'*n+' '+s,b)
def para(s):
    t='<p>'+esc(s)+'</p>';add(t,s,t)
def table(title,cols,rows):
    h(title,3)
    assert all(len(r)==len(cols) for r in rows)
    b='<table>'+''.join('<tr>'+''.join('<td>'+('<b>'+esc(k)+'</b>' if i==0 else esc(k))+'</td>' for k in map(str,r))+'</tr>' for i,r in enumerate([cols]+rows))+'</table>'
    first,other=b[len('<table>'):].split('</tr>',1)
    b='<table><thead>'+first.replace('<td><b>','<th><p>').replace('</b></td>','</p></th>')+'</tr></thead><tbody>'+other.replace('<td>','<td><p>').replace('</td>','</p></td>').replace('</table>','</tbody></table>')
    add(b,'\n'.join('| '+' | '.join(map(str,r))+' |' for r in [cols,['---']*len(cols)]+rows),'<div class="table">'+b+'</div>')
def links(items):
    a=[];b=[];c=[]
    for name,u in items:
        if not u.startswith('http'):assert (p/u).exists(),u
        href=u if u.startswith('http') else url+u
        a.append('<a href="'+esc(href)+'">'+esc(name)+'</a>')
        b.append('['+name+']('+u+')');c.append('<a href="'+esc(u)+'">'+esc(name)+'</a>')
    add('<p>'+'　·　'.join(a)+'</p>',' · '.join(b),'<p class="links">'+'　·　'.join(c)+'</p>')
def fig(id,title,msg):
    u='figures/'+id+'.png';assert (p/u).exists(),u
    add('<p><b>'+esc(title)+'</b>　'+esc(msg)+' <a href="'+url+u+'">查看原图</a></p>',
        '!['+title+']('+u+')\n\n**'+title+'**　'+msg,
        '<figure><a href="'+u+'"><img loading="lazy" src="'+u+'" alt="'+esc(title)+'"></a><figcaption><b>'+esc(title)+'</b>　'+esc(msg)+'</figcaption></figure>')
h('从六张图中的结构冲突到共享三维深度引导',1)
para('把同一排立柱从两个方向看，为什么一个角度能数出四根，另一个角度只能数出三根？本章从这个可见的冲突出发，检查共享三维先验能否让同一处结构在不同视角下相容，并保留输入物体的特征。')
fig('prior-failures','图 3-1　无引导、共享深度与高斯重建','先看两幅彩色图的立柱，再数右侧黑白图中的开口。每行由完整六图重建，红框位置沿用原始筛查机位。')
blocks.clear()
h('3.1　多视图生成中的跨视图几何不一致问题')
para('一张图中被遮住的物体背面可能有多种合理形状。即使每个角度单独看都自然，同一组六张图仍可能无法由同一个刚性物体解释。本文关注三个容易直接核验的现象，包括部件增减、连接分叉和贯通开口被封闭。')
fig('overview','图 3-2　从两个方向检查同一排立柱','每两列属于一种方法。第一行看 V1、V5，后两行看 V2、V5。A 为原版，B 为固定深度，D 为单图校正和自适应深度。GT 为真实几何渲染。')
para('以四柱靠背为例，原版在 V1 生成四根可辨立柱，在 V5 仅有三组。固定深度让两幅图都变为三组，仍缺少一道贯通缝隙。引入单图轮廓校正和自适应强度后，两幅图都可辨四根。中央间距仍偏小，因此只能确认数量和分隔得到改善。')
table('表 3-1　判别规则',['需要判断的属性','如何核对','容易造成误判的情形'],[
['跨视图相容性','同一组六图内对照同一可见部位','透视缩短、背面不可见、两腿投影重叠'],
['结构正确性','与同机位真值或输入中可见的结构核对','六个角度一起少一根柱也可以很一致'],
['修复范围','查看原冲突位置及其余四个角度','两张图的局部改善不能代表六图全部正确'],
['重建影响','固定分割及重建器，从新角度检查结构','前景漏分与位姿偏差也可能封住缝隙']])
h('3.1.1　已有工作如何展示和评价一致性',3)
para('ConsistNet 的图 6 采用相同输入、不同方法和对应角度的并排比较。MEt3R 将两张图的特征投影到共同坐标中，考察重叠区域的相容性。Carve3D 则通过重建后从原机位回渲，检查哪些观测难以被一个三维表示同时解释。本文沿用这三种观察思路，报告自己实现的轮廓和共见点诊断。没有运行这三篇论文的模型或官方评分代码。')
links([('ConsistNet，CVPR 2024 图 6','https://openaccess.thecvf.com/content/CVPR2024/papers/Yang_ConsistNet_Enforcing_3D_Consistency_for_Multi-view_Images_Diffusion_CVPR_2024_paper.pdf#page=7'),('MEt3R，CVPR 2025 第 3 节','https://openaccess.thecvf.com/content/CVPR2025/papers/Asim_MET3R_Measuring_Multi-View_Consistency_in_Generated_Images_CVPR_2025_paper.pdf#page=3'),('Carve3D，CVPR 2024','https://desaixie.github.io/carve-3d/')])
h('3.1.2　先核查原版六视图，再比较同机位结果',3)
para('先固定单张输入、相机顺序和随机种子，保留原版生成的全部六图。只在同一部件可辨的机位标记疑点。对每组方法沿用相同的部位与角度，红框只用于展示。先前筛查的 44 个合成物体中，W116 与 W118 是已知异常，两件物体的额外种子用于复核。整段连续编号 W112 至 W123 均纳入主表，避免只保留修好的样本。该集合用于小规模诊断，不能估计自然图像中的失败率。')
links([('原版六图，球头立柱','figures/screen-0.png'),('原版六图，四把靠背椅','figures/screen-1.png'),('原版六图，四架梯子','figures/screen-2.png')])
fig('real-pairs','图 3-3　实物输入中的连接和形状异常','锅铲的 V3 与 V1 最具辨识度。玩具机身的悬空黄杆和鞋底折叠还可能包含单视图畸变。前两件取自 YCB，船鞋来自 GSO。')
para('本文把判断单位固定为一次联合生成的六张图。一个视角与真值不同，只能说明该视角存在误差。若多个可比角度给出互相矛盾的部件数量或连接关系，才将其列为跨视图冲突。既有狮子示例和人为增腿案例只用于说明问题，均不计入本方法自然修复的样本。')
finish()

h('3.2　从单张图像构建共享三维先验')
fig('pipeline','图 3-4　共享几何引导的多视图生成流程','上游 TGS 由单图构建三维高斯。下游 FreeSplatter 从生成的六图独立重建。二者分别负责提供约束和检验效果。')
para('输入为一张带前景掩码的物体图像。TGS 分支使用灰度信息和前景掩码预测一组三维高斯。Zero123++ 分支保留彩色参考图。六幅目标深度图从同一个高斯集合渲染，共享坐标系和遮挡关系。算法不需要识别物体类别，也不指定腿数、立柱位置或部件颜色。')
h('3.2.1　单图预测器的选择',3)
para('前期在八件有真值的物体上比较六视角先验。以相机校准后的 Splatter Image 为参照，TGS 在六件物体上有更高的轮廓交并比，在五件上有更小的深度绝对误差。TGS 因而作为本章默认先验。单图预测仍受遮挡和类别偏差影响，部分凳腿本已重叠，投影后难以分开。')
tab=read('../depth35/summary')
table('表 3-2　前期八件物体的深度诊断',['先验','轮廓 IoU ↑','深度绝对误差 ↓','覆盖率 ↑'],[
[name,f(r['iou']),f(r['z_abs']),pct(r['coverage'])] for k,name in [('si','Splatter Image，已校准'),('sida','校准后融合单目深度'),('tgs','TGS'),('tgsda','TGS 融合单目深度')] for r in [one(tab,sample='all',method=k)]])
links([('TGS，CVPR 2024','https://openaccess.thecvf.com/content/CVPR2024/papers/Zou_Triplane_Meets_Gaussian_Splatting_Fast_and_Generalizable_Single-View_3D_Reconstruction_CVPR_2024_paper.pdf'),('预测器对照原始数据','depth_earlier.csv')])
h('3.2.2　源视角轮廓校正与六视角投影',3)
para('令 αᵢ 为沿相机射线第 i 个高斯在像素处的不透明度，wᵢ = αᵢ ∏(j＜i) (1 − αⱼ)，a = Σᵢwᵢ。按相机深度从近到远合成。目标深度 Z = Σᵢwᵢzᵢ / (a + ε)，深度方差 σ² = max(0, Σᵢwᵢzᵢ² / (a + ε) − Z²)。只有 a 大于 0.5 的区域进入前景深度。')
para('校正分支只观察输入轮廓。在 256 × 256 源图上，优化一个 28 × 28 的二维平滑位移场及高斯不透明度偏移。目标为 1 减软 IoU，加位移平滑、幅度和不透明度惩罚，权重依次为 0.022、0.014、0.0018。Adam 两组学习率为 0.12、0.16。运行 60 步，源视角软 IoU 增益小于 0.005 时沿用原始高斯。所有网络参数冻结。')
table('表 3-3　单图校正会不会改善其他视角',['12 件均值','输入软 IoU ↑','六图轮廓 IoU ↑','深度 MAE ↓'],[
[name]+[f(avg(sub(geom,arm=k),col)) for col in ['source_fit','iou','depth_mae']] for k,name in [('raw','初始高斯'),('cal','源图校正后')]])
para('源图 IoU 从 0.940 提升至 0.969，六视角轮廓 IoU 从 0.736 降至 0.728。深度 MAE 在预测与真值前景的交集上计算，先减去每个物体六图深度差的中位数。单图优化可以拉开输入中已有证据的结构，也会将二维修正带入未观察区域。因此保留原始高斯分支作为必要对照。')
links([('逐物体深度数据','geometry.csv'),('四柱深度及六图','figures/W116-42.png'),('六柱深度及六图','figures/W118-42.png')])
h('3.3　共享几何如何约束六视图联合生成')
para('六台相机方位角为 30°、90°、150°、210°、270°、330°，俯仰角依次交替为 +30° 和 −20°。半径为 2，视场角约 47.1°。六张 320 × 320 深度图按行优先拼成两列三行，尺寸为 640 × 960。参考图与整张深度条件同时进入 Zero123++ v1.1 和配套的预训练 Depth ControlNet。各分支使用同一参考、相机顺序、随机种子和 36 步采样。每个条件只生成一组六图。')
links([('Zero123++ 论文','https://arxiv.org/abs/2310.15110'),('Zero123++ 与深度控制官方实现','https://github.com/SUDO-AI-3D/zero123plus')])
h('3.3.1　深度置信度与时空自适应控制',3)
para('置信度 c = a · s · exp(−σ / 0.105)。s 来自高斯投回源图的位置、与源图渲染深度的偏差以及源图透明度。深度混合严重或缺少源图支持的区域获得较低权重。将 c、其 7 × 7 膨胀后平滑结果和 0.59 max(1 − 2a, 0) 逐像素取最大值，裁到 [0,1] 得到 W。背景项用于抑制轮廓外新增的结构，置信度没有经过概率校准。')
para('将 W 在每个机位单独缩放再拼回残差层，避免跨图边界混合。第 t 步的 ControlNet 残差乘以 g(t) [0.34 + 0.66 W]。前约 48% 的去噪过程取 g = 0.66，随后按余弦曲线降到 0.22。C 与 D 的对照检验空间和时间调节的合并作用，尚未分离这两项各自的贡献。')
h('3.3.2　同一高斯在去噪过程中的跨视角约束',3)
para('将约 1.64 万个高斯的可见贡献投到六个 40 × 40 潜变量网格。对当前视角 v 和高斯 i，用其余视角的可见性及置信度构造加权平均 μᵢ,₋ᵥ。只有其他机位提供有效观测时，才把 μᵢ,₋ᵥ 投回当前视角，向当前干净样本估计 x̂₀ 注入有幅度上限的残差。再转换回采样器使用的预测量。')
para('第 4 至 28 步启用交换，正弦平方调度峰值 0.55，残差均方根限幅系数 0.58。G 和 E 共享原始高斯投影对应表，D 和 E 使用相同校正深度与控制强度。重复拟合得到的细小轮廓差异使重新生成对应关系难以逐点复现，因此 E 固定沿用 G 的对应关系。细杆移动后可能与该对应表错位。')
table('表 3-4　只改变有明确对照的因素',['组别','深度来源','控制强度','高斯交换','比较目的'],[
['A','无','无','关','复现原版问题'],['B','原始 TGS','固定 0.5','关','B 对 A，共享深度'],['C','源图校正','固定 0.5','关','C 对 B，轮廓校正'],['D','源图校正','时空自适应','关','D 对 C，自适应'],['G','原始 TGS','固定 0.5','开','G 对 B，交换'],['E','源图校正','时空自适应','开','E 对 D，交换']])
para('B 是简单而必要的强基线。D 用于检验源图校正与自适应深度能否处理细结构。G 和 E 是去噪约束消融。实验结论按每个分支固定报告，不根据某个物体的真值切换方法。')
finish()

h('3.4　实验设置与六视图修复结果')
table('表 3-5　实验对象与问题',['分组','样本与种子','用途'],[
['合成主实验','W112–W123 共 12 件，42','同一批物体比较 A、B、C、D、G、E'],
['已知异常复核','W116、W118，各 42、123、2026','六个条件中有两个与主实验重合'],
['实拍配对','YCB 18 件，各 42、123','只比较 A 与 B，检查真实输入上的跨视图支持'],
['受控干预','两把椅子各 28 种可见组合','检查局部矛盾何时传到重建'],
['其他例图','GSO 船鞋、W98 和 T11','用于辨析单图畸变、残留冲突与遮挡，不并入主表']])
para('实验在 RTX A6000 上运行。合成主实验和重复实验去重后为 16 个输入与种子条件，共 96 组六图。实拍另有 36 对、72 组六图。部分无引导结果与既有对照按输入、生成图及随机种子复核后复用。合成和实拍的输入构图、背景分割与真值可用性不同，分开汇总。')
h('3.4.1　先看原冲突位置是否得到修复',3)
fig('case-W116','图 3-5　四柱靠背中间的立柱消失','从左向右读输入、V1、V5 与放大图。固定引导令两面共同少一组。D 能分开中间两根柱，但间距仍偏窄。')
fig('case-W118','图 3-6　六柱靠背的柱数冲突','原版 V2 可分五组，V5 只有四组。种子 42 下 B 和 D 的两个角度都恢复六组，固定引导已能修复这一处错配。')
fig('pair-check','图 3-7　把失败种子放回同一张图','W118 的种子 123 仍有短柱或粘连。种子 2026 的固定深度也会使柱间间隙挤在一起。对照最右两列真值。')
table('表 3-6　按原始异常逐例判断，种子 42',['对象与机位','A 中的疑点','B 固定引导','D 校正及自适应','判读'],[
['W116，V1 与 V5','4 组 / 3 组','3 / 3','4 / 4','D 修复数量，间距仍偏'],
['W117，V2 与 V5','一侧填实，另一侧有分隔','可辨 5 组','可辨 5 组','间隔改善，局部连接待核'],
['W118，V2 与 V5','5 组 / 4 组','6 / 6','6 / 6','B 已恢复关键机位数量'],
['W119，V2 与 V5','两面均填实','空隙不充分','未贯通','共同偏差未解决'],
['W121，V2 与 V5','一侧有横档，背面封板','新增中部竖杆','残留连接','部分改善'],
['W123，V2 与 V5','横档在背面消失','两面可见横档','两面可见横档','重建仍未贯通']])
para('表中的组数来自人工复核。数横梁下相互分开的立柱，贴合且没有可辨间隔时计为一组。不能从单个侧面投影直接推出物理柱数。正面带横档、背面为整板也可能对应一个有背板的实体，因此将梯子作为有真值的结构偏差示例，不把它单独算作严格的跨视图矛盾。')
fig('known-pairs','图 3-8　从靠背扩展到梯子','比较相同机位的连接与贯通关系。即使横档重新出现，底板和中间竖杆仍可能改变拓扑。')
links([('W117 放大图','figures/case-W117.png'),('W119 失败六图','figures/W119-42.png'),('W121 六图','figures/W121-42.png'),('W123 六图','figures/W123-42.png'),('球头数量冲突','figures/archive-W98.png'),('凳腿遮挡对照','figures/archive-T11.png'),('逐例判读记录','case_review.csv')])
h('3.4.2　扩展到真实输入与不同类型的部件',3)
fig('detail-spatula','图 3-9　锅铲的单铲面和分叉','V1 只有一块铲面，V3 和 V6 出现多余分支与三角空洞。固定深度后分叉消退，但近侧面的投影依然偏薄。')
fig('detail-plane','图 3-10　玩具机身出现悬空杆件','观察 V1、V2 和 V5。固定引导下悬空黄杆消退，局部形状同时变厚。这个例子只说明连接异常有所缓解。')
para('实拍组没有和六台目标相机配准的真值。对每一个前景像素，沿射线在归一化相机深度 0.9 到 3.1 间采样 144 个位置。若没有任何一个三维位置可同时投到其余五张图的前景内，记作一次无支持。其他视图掩码向外容许 1 像素，先算每张图的比例，再平均六图。此指标直接比较生成结果之间的轮廓相容性，未使用预测深度或真值。相机偏差、分割误差和填平空洞都会影响它。')
table('表 3-7　18 个实拍输入的六图无支持率',['种子','成对条件数','A ↓','B ↓','B 更低的组数'],[[label]+ysum(ss) for ss,label in [([42],'42'),([123],'123'),([42,123],'合计')]])
para(f'在 36 个配对条件中，固定引导的平均无支持率由 {100*avg(sub(ys,arm="A"),"err1"):.3f}% 降至 {100*avg(sub(ys,arm="B"),"err1"):.3f}%。有 {same} 件物体在两个种子上都降低，剪刀在两个种子上均升高。实拍照片可以检验轮廓是否相容，无法确定每个隐藏部件的真实形状。')
fig('real-scores','图 3-11　全部 18 件实拍物体，两次随机种子','绿色表示无支持率降低。部分增益可能来自形状简化。例如瓶子在引导后变宽，仍需查看原图。')
for seed in (42,123):
    links([(str(seed)+' · '+name,'figures/ycb-'+str(seed)+'-'+str(i+1)+'.png') for i,name in enumerate(['积木与链条','夹钳、电钻、锤子','瓶子、挂锁、杯子','木板、机身、水壶','螺旋桨、剪刀、锅铲','喷瓶、机翼、扳手'])])
links([('GSO 船鞋的六图与参考','figures/detail-g09.png'),('实拍逐组数据','ycb.csv'),('432 个实拍视角','ycb_views.csv'),('实拍来源与文件名','ycb_sources.csv')])
finish()

h('3.4.3　有真值时怎样避免把共同错误判成修复',3)
para('在合成组中，将真值前景像素按已知深度反投影到三维，再投到其他相机。要求投影在图内、目标为前景且深度偏差小于 0.01。取所有满足条件的有序共见点对 Ω。对每个点对读取两张生成图各自的前景标签 mᵢ、mⱼ，定义共见分歧率为 ΣΩ |mᵢ − mⱼ| / |Ω|。分歧率越低，真实表面在不同视图下的前景判断越一致。')
para('同时报告两侧都漏失的比例，防止把共同删除表面误认为修复。该度量依赖真值位置，整体偏移和尺度错误也会改变得分。两面共同填实空洞可能得到低分歧率，仍需检查部件。前景 SSIM 使用真值前景上的亮度结构相似度，窗口为 11 × 11，标准差 1.5。它衡量对参考图的保真程度，不能代替一致性。')
table('表 3-8　合成主实验，12 件物体同种子配对均值',['方法','共见分歧 ↓','共同漏失 ↓','无支持率 ↓','前景 SSIM ↑','新视角 IoU ↑'],[[r['arm'],pct(r['conflict']),pct(r['miss']),pct(r['unsupported']),f(r['fg_ssim']),f(r['novel_iou'])] for r in sub(su,group='primary')])
fig('main-scores','图 3-12　同一批物体的六种设置','共见分歧使用真值位置，无支持率只使用生成轮廓。两列回答不同问题，应连同部件和清晰度一起解释。')
para('A 到 B 的共见分歧由 18.54% 降至 8.91%，12 件物体均下降。前景 SSIM 由 0.488 升至 0.548，其中 10 件提高。以物体为单位进行 5000 次配对重采样，分歧变化的描述性 95% 区间为 −14.07 至 −5.60 个百分点。样本来自可控的少数结构族，不能据此推断跨类别总体性能。')
table('表 3-9　为什么合成组的两个指标方向不同',['物体族，每组 4 件','共见分歧 A → B','无支持率 A → B','重建 IoU A → B'],[
[name]+[' → '.join(fun(one(su,group=g,arm=a)[k]) for a in 'AB') for k,fun in [('conflict',pct),('unsupported',pct),('novel_iou',f)]] for name,g in [('球头立柱','pegs'),('靠背','backs'),('梯子','ladders')]])
para('合成组的平均无支持率由 0.345% 升至 0.739%，主要来自球头立柱。固定引导改进了物体的整体位置，也可能在部分视角引入重影。相对真值的共见分歧下降与生成图之间的轮廓矛盾增多可以同时发生。无支持率、前景 SSIM 和新视角 IoU 同时改善的严格条件下，B 相对 A 仅有 3/12 件达到。')
fig('objects','图 3-13　按物体查看差异','连续编号全部展示，便于追踪平均值由哪些对象推动。')
h('3.4.4　三个模块各自带来了什么',3)
pairs_table=read('paired')
table('表 3-10　每一步的增量效果，后者减前者',['方法对照','共见分歧变化','降低件数','SSIM 变化','新视角 IoU 变化'],[
[a+' → '+b,f"{100*float(v['conflict_delta']):+.3f} 个百分点",v['conflict_wins']+'/12',f"{float(v['fg_ssim_delta']):+.4f}",f"{float(v['novel_iou_delta']):+.4f}"] for a,b in ['AB','BC','CD','BG','DE','BE'] for v in [one(pairs_table,group='primary',base=a,arm=b)]])
para('共享深度提供了最明显的共见分歧改善。C 相对 B 的增益依赖物体。D 相对 C 在 12 件物体的共见分歧上均未降低，说明这套自适应调度尚不能作为普遍改进。G 相对 B 的平均分歧仅下降约 0.064 个百分点，新视角 IoU 反而下降。E 相对 D 略有改善，但与 B 相比仍有更高分歧。现有数据不支持把去噪交换作为稳定超越固定深度的核心贡献。')
links([('合成主表与分组','summary.csv'),('配对增量与区间','paired.csv'),('每组原始分数','scores.csv'),('逐视角结果','views.csv'),('生成与输入校验','provenance.csv')])
finish()
h('3.5　跨视图冲突对三维重建的影响')
para('把每组完整六图用相同的背景边缘统计法提取前景，再送入冻结的 FreeSplatter-O-2DGS。用估计相机和标称相机组对齐，在新的方位角和俯仰角组合 (90°, 0°)、(270°, 0°)、(105°, 12°) 渲染颜色与不透明度，不提取网格。这样可以区分六图已经存在的错误和重建时新出现的错误。')
links([('FreeSplatter 论文','https://arxiv.org/abs/2412.09573'),('FreeSplatter 实现','https://github.com/TencentARC/FreeSplatter')])
para('以 α 大于 0.5 作为前景。将不接触图像边界、面积至少 90 像素的四连通背景区域计为开口。与直接渲染的真值逐机位比较。三机位全对要求三个角度的数量全部吻合。该计数适用于椅背等有贯通间隙的物体，不能用它判断所有物体是否正确。表中 IoU 为三个新机位的轮廓交并比均值。')
table('表 3-11　同一组六图重建后的开口数，种子 42',['对象','A 无引导','B 固定','D 自适应','直接真值'],[
[c]+[one(scores,obj=c,key=k+'42')['openings'] for k in 'ABD']+[one(scores,obj=c,key='A42')['truth']] for c in ['W116','W117','W118','W119','W121','W123']])
fig('W116-diagnosis','图 3-14　四柱靠背从两道缝到三道缝','D 的三个机位均恢复三道缝。与 B 相比，D 的新视角 IoU 却由 0.602 降至 0.536。恢复数量仍可能伴随整体错位。')
fig('W118-diagnosis','图 3-15　六柱靠背从三道缝到五道缝','种子 42 下，B、D 均在三个新机位保留五道缝。下面用其他种子检查是否重复出现。')
table('表 3-12　两把椅子与三个种子的重复实验',['方法','共见分歧 ↓','前景 SSIM ↑','平均开口数绝对误差 ↓','三机位全对 ↑','新视角 IoU ↑'],[
[r['arm'],pct(r['conflict']),f(r['fg_ssim']),f(r['gap_error']),str(r['exact'])+'/6',f(r['novel_iou'])] for r in sub(su,group='repeat')])
fig('repeat','图 3-16　相同输入在不同随机种子下的开口','六组来自两件预先发现问题的物体。W118 在种子 123 下，D 只能保留四道缝，真值为五道。')
para('重建的三机位全对条件从 A 的 0/6 增加至 B 的 1/6、C 的 4/6、D 的 5/6。D 的整体轮廓 IoU 与前景 SSIM 低于 B。这个结果支持校正和自适应引导在特定细结构上有价值，不能把 5/6 称为六视图修复率或全部物体的成功率。')
h('3.5.1　把冲突作为单独变量进行检验',3)
para('对同一把椅子先渲染正确六图，再在指定机位单独删除同一根中柱。每把椅子有一个完整对照、六种单机位、全部二十种三机位组合以及一组六图都缺柱的对照。后三种条件分别考察局部缺失、多个视角互相矛盾，以及六图共同错误。生成模型不参与此项干预。')
table('表 3-13　删除中柱后，至少一个新机位开口数错误的组数',['缺柱机位数','W116','W118','合并'],[
[str(n)]+[str(sum(int(z['exact_views'])<3 for z in t))+'/'+str(len(t)) for classes in [('W116',),('W118',),('W116','W118')] for t in [[x for x in sub(read('controls'),missing=n) if x['obj'] in classes]]] for n in [0,1,3,6]])
fig('intervention','图 3-17　同样三张图缺柱，后果取决于机位组合','两把椅子共 40 个三机位条件，有 5 组开口计数出错。它们都包含 V1 和 V5，属于事后观察。')
para('只删除一个机位时 12 组均未改变开口计数。三机位中 W116 在 125 出错，W118 在 125、135、145、156 出错。六图共同少柱时两把椅子都失败。跨视图冲突可以传播到重建，影响取决于视角覆盖和重建器的容错能力，无法仅凭一幅异常图断言重建必然失败。')
links([('W116 干预图','figures/test-W116.png'),('W118 干预图','figures/test-W118.png'),('全部干预和真值对照','controls.csv'),('阈值敏感性','sensitivity.csv'),('逐机位重建','novel.csv')])
h('3.5.2　分割和重建误差的独立影响',3)
para('在同一组 RGB 上改用不同前景分割时，细缝可能在重建之前就被抹掉。即便输入真值六图，12 件物体中仍有 W115 和 W119 在至少一个新机位的开口数与直接真值不一致。因此以原始六图判定问题是否缓解，再把高斯结果作为下游佐证。')
fig('prior-mask','图 3-18　只更换前景分割的对照','早期 W118 对照中，固定彩色六图，只改变掩码处理即可得到不同的开口数量。主实验对所有分支固定同一处理。')
finish()

h('3.6　本章小结与结论边界')
para('本文针对单图条件下的多视图扩散模型在部件增减、分叉和开口处出现的跨视图几何冲突，从单张图像预测共享的三维高斯，以同一几何体渲染六幅深度条件，约束 Zero123++ 的联合采样。实验表明，共享深度能够缓解部分典型结构冲突。在四柱靠背上，固定深度使两个角度共同少柱，源视角轮廓校正与自适应引导进一步恢复了立柱数量。真实输入中，锅铲的多余分叉随深度引导消退。')
para('多个视角的矛盾可能传播到高斯重建。该影响与冲突位置和可见范围有关。即使六视图趋于一致，错误几何先验也可能使多个视角共同偏离真实结构。方法在密集细杆、未观察背面和错误遮挡关系上仍有局限。当前去噪交换的收益较小，尚不能证明其稳定优于固定深度引导。')
table('表 3-14　写作时将结论与证据对应',['正文拟回答的问题','直接证据','可以支持的结论'],[
['原版有何冲突','图 3-2、3-5、3-6、3-9','相同结构在可比角度出现数量或连接矛盾'],
['共享深度是否有效','图 3-6、3-9、3-11，表 3-7 至 3-9','若干局部冲突改善，实拍轮廓支持率总体上升'],
['校正和自适应有何增益','图 3-5、3-7，表 3-10、3-12','特定细结构更容易保留，整体增益不稳定'],
['为什么要看重建','图 3-14 至 3-18，表 3-13','部分冲突改变下游开口，分割与估计相机仍会干扰'],
['能否声称全面解决','图 3-7、3-8、3-13','保留粘连、重影和共同偏差的反例']])
h('图表与数据索引',3)
para('写作时可先用图 3-2 提出问题，再用图 3-4 说明方法，图 3-5、3-6、3-9 作为正文案例，图 3-7 放在失败分析。表 3-7、3-8、3-10 分别对应实拍、合成和模块消融。表 3-12 与 3-13 用于解释下游影响。下面的每一项都可回到完整六图和三个新机位。')
for j,name in enumerate(['球头立柱','靠背椅','梯子']):
    links([(c+' '+name+' 六图','figures/'+c+'-42.png') for c in ['W'+str(x) for x in range(112+j*4,116+j*4)]])
    links([(c+' 重建','figures/'+c+'-42-novel.png') for c in ['W'+str(x) for x in range(112+j*4,116+j*4)]])
for c in ['W116','W118']:
    links([(c+' · '+str(s)+' '+title,'figures/'+c+'-'+str(s)+post+'.png') for s in [123,2026] for title,post in [('六图',''),('重建','-novel')]])
links([('第三章 GitHub 实验目录','https://github.com/liaoyongzhi1010/3d-lab/tree/codex/chapter3/experiments/reconstruction-1/results/story40'),('实验代码','https://github.com/liaoyongzhi1010/3d-lab/tree/codex/chapter3/experiments/reconstruction-1/code')])
appendix='<h1>附录　前期探索与原始实验记录</h1><p>以下保留此前的探索过程、图板和不同版本的实验。前文 3.1 至 3.6 使用本轮固定的分组与指标。不同实验中的方法字母只在各自实验内有效。</p>'
blocks.append(appendix)
finish()

(p/'README.md').write_text('\n\n'.join([md[0],'[离线图册](index.html) · [复核与复现实验](REPRODUCE.md) · [逐例判读](case_review.csv) · [实拍配对数据](real_pairs.csv)']+md[1:])+'\n')
style="""
:root{color-scheme:light}body{margin:auto;padding:22px 4vw 110px;max-width:1150px;color:#18314a;background:#f6f8fb;font:17px/1.8 system-ui,-apple-system,sans-serif}
h1,h2,h3{line-height:1.44}h1{font-size:clamp(25px,3vw,38px)}h2{margin:58px 0 16px;border-top:1px solid #ccd6e0;padding-top:30px}h3{margin:34px 0 10px;font-size:19px}
p{max-width:54em}a{color:#006863;text-underline-offset:3px}figure,aside{margin:25px 0;padding:14px;background:white;border:1px solid #dae3eb;border-radius:10px}
figcaption{font-size:15px;padding:5px 10px}img{width:100%;display:block;height:auto}table{width:100%;border-collapse:collapse;background:white}td,th{padding:9px 16px;vertical-align:top;font-size:15px;text-align:left;min-width:85px;border-bottom:1px solid #e3ebf2}
td p,th p{margin:0}th{background:#183856;color:white}tr:nth-child(even){background:#edf4f8}.table{overflow-x:auto}
select,button{font:inherit;border:1px solid #a1b2bf;border-radius:5px;padding:4px 12px;color:#133556;background:white;max-width:100%}select{font-weight:600}
nav{position:sticky;top:0;background:#f6f8fbf5;padding:9px 0;display:flex;flex-wrap:wrap;gap:6px 20px;font-size:14px}h2,aside{scroll-margin-top:68px}
.links{font-size:15px}small{color:#5b6f82}#caption{margin:4px}#listed{display:flex;gap:16px;flex-wrap:wrap}#listed a{font-size:14px}
"""
options=[('overview','重点 · 三组靠背'),('real-pairs','重点 · 实拍对照'),('pair-check','重点 · 种子复核'),('real-scores','实拍 · 全部物体'),('pipeline','方法流程')]
for c,s in [('W'+str(i),42) for i in range(112,124)]+[(c,s) for c in ['W116','W118'] for s in [123,2026]]:
    for post,label in [('','六视图及深度'),('-focus','局部对照'),('-novel','高斯重建')]:
        k=f'{c}-{s}'+post
        if (p/'figures'/(k+'.png')).is_file():options.append((k,f'{c} · 种子 {s} · {label}'))
for k in sorted((p/'figures').glob('*.png')):
    if k.stem not in dict(options):options.append((k.stem,k.stem))
assert len(set(dict(options)))==len(options)
head='<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>第三章 · 六视图几何一致性实验</title><style>'+style+'</style><body>'
nav='<nav><a href="#gallery">逐图查看</a>'
for i,x in enumerate(web):
    if x.startswith('<h2>'):
        web[i]=x.replace('<h2>',f'<h2 id="p{i}">')
        nav+=f'<a href="#p{i}">'+x[4:7]+'</a>'
nav+='<a href="case_review.csv">案例记录</a> <a href="summary.csv">主表</a> <a href="real_pairs.csv">实拍配对</a> <a href="REPRODUCE.md">复现</a></nav>'
reader='<aside id="gallery"><div><button id="prev">上一张</button> <select aria-label="图表" id="list">'+''.join('<option value="'+k+'">'+label+'</option>' for k,label in options)+'</select> <button id="next">下一张</button> <small id="counter"></small></div><a id="full" href="figures/overview.png"><img id="pic" src="figures/overview.png" alt="对照图"></a><small>点击图片查看原尺寸。按左右方向键切换。</small></aside>'
js="""<script>
const item=document.getElementById('list'),N=item.options.length
function show(step=0){
 item.selectedIndex=(item.selectedIndex+step+N)%N
 const p='figures/'+item.value+'.png'
 document.getElementById('full').href=p
 document.getElementById('pic').src=p
 document.getElementById('counter').textContent=(item.selectedIndex+1)+' / '+N
}
item.onchange=()=>show()
document.getElementById('prev').onclick=()=>show(-1)
document.getElementById('next').onclick=()=>show(1)
document.onkeydown=e=>{if(e.target===item)return
 if(e.key==='ArrowRight')show(1)
 if(e.key==='ArrowLeft')show(-1)}
show()
</script></body></html>"""
(p/'index.html').write_text(head+nav+web[0]+reader+'\n'.join(web[1:])+'\n'+js+'\n')
