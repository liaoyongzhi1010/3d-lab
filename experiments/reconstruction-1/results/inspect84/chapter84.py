"""Single content source for the reading copy, GitHub and native Feishu XML. Usage in protocol.md."""
import csv, html, os,sys,base64,re,json
from pathlib import Path as P
from statistics import mean
from xml.etree.ElementTree import fromstring
os.chdir(P(__file__).resolve().parent)
title='第三章　基于共享三维几何先验的多视图生成与三维重建方法'
blocks=[]
def put(t,*a):blocks.append((t,*a))
def h(t):put('h1',t)
def sub(t):put('h2',t)
def p(t):put('p',t)
def key(t):put('key',t)
def tab(caption,columns,rows,width=None):
    assert all(len(r)==len(columns) for r in rows)
    put('table',caption,columns,rows,width)
def fig(f,caption,desc):put('fig',f,caption,desc)
def link(txt,path):put('link',txt,path)
def read(f):
    with open(f,encoding='utf-8-sig') as w:return list(csv.DictReader(w))
def old(s,m,scope='all'):
    return next(r for r in read('reference/'+s+'-stats.csv') if r['scope']==scope and r['metric']==m)
def num(x,r=4):return f'{float(x):.{r}f}'
def delta(x,r=4):return f'{float(x):+.{r}f}'.replace('-','−')
def ci(q,r=4):return '['+delta(q['lo'],r)+', '+delta(q['hi'],r)+']'
def mainrow(stage,stat,label,precision=4):
    r=old(stage,stat)
    return [label,num(r['base_mean'],precision),num(r['arm_mean'],precision),r['improved']+'/78',ci(r,precision)]
def setup():
    key('一张物体图能否先提供统一的三维结构，再让扩散模型补出不同视角的外观？本章用同一组预测高斯为六个目标机位提供深度条件，并把生成图送入同一重建器，在未参与重建的机位上检查效果。')
    link('图文阅读版 · 展开所有对照图','README.md')
    link('实验设置、数据索引与复现步骤','protocol.md')
    h('3.1　多视图生成中的跨视图几何不一致问题')
    p('同一个玩偶，正面的一只手举到头侧，转到背面却能看见两只手都垂在身旁。两幅图分开看都像一张完整的玩偶照片，合起来却很难由同一具静止、刚性的身体解释。当重建器同时接收这两种观测时，手臂的位置便出现了冲突。')
    fig('plates/H05-123.png','举手玩偶的姿态冲突','H05，种子 123。先看无引导 A 的 V1 与 V5，再看相同机位的 F。V5 可辨认两只手，减少了把遮挡误判成缺失的可能。F 保留举臂姿态，背面仍有错误的眼部纹理。')
    p('设输入图像为 I，六个目标机位为 C₁ 至 C₆。跨视图几何一致性要求存在一份合理的静态三维结构，能够在相应机位解释可见部件的位置、连接和遮挡关系。观察时先确定同一部件在两个视角都应可见，再判断两幅图能否同时成立。真值图像用于核实可见性和保真度。')
    tab('判读原则',['观察到的现象','判定','举例'],[
    ['两个可见视角给出互斥的结构','内部几何冲突','举起的手臂在背面变成垂下的手臂'],
    ['各视角一起偏离真实形状','共同的结构错误','本应分离的工具齿在多幅图中都连成横杆'],
    ['视角变化可以解释局部缺失','正常遮挡或无法确认','侧视时前后两条腿投影重合'],
    ['形状基本一致，表面语义错误','外观歧义','玩偶的后脑也有眼睛']],[262,188,323])
    sub('从单幅图像质量到可重建性')
    p('多视图扩散模型能根据输入补全未观察到的纹理，但生成的部件可能随视角改变。直接预测三维表示并渲染时，所有视角共享几何，可初始形状一旦有缺陷，多个机位也会共同继承这一缺陷。本章让前端提供空间布局，把颜色和材质交给多视图生成器，最后重新估计三维高斯。')
    fig('figs/motivation.png','两类生成路线与本章的取舍','图中方块示意信息流。下面一行保留了从输入图像直达生成器的外观条件，避免仅依赖初始高斯的颜色。')
    p('这一问题与 FlashWorld 对视觉质量和视角一致性的讨论相通。FlashWorld 在场景生成中采用跨模式蒸馏。Ouroboros3D 将中间重建结果反复反馈给扩散过程。本章关注单物体，先预测一次三维几何，再以固定深度条件完成一次联合采样，所有网络参数保持冻结。')
    h('3.2　共享三维几何引导的总体框架')
    p('本章研究如何从单张图像自动构造一组六机位几何条件，并检验这些条件对生成与最终重建的作用。方法记作 F。彩色输入直接提供外观，输入前景的亮度与掩码用于估计初始三维高斯 G₀。六个目标机位在同一坐标系内观察 G₀，由此得到彼此关联的深度投影。')
    fig('figs/pipeline.png','从单图到最终 3DGS 的完整流程','H05，种子 42。上半部用预测深度约束六视图生成，下半部用生成图重新估计三维高斯。右下展示两个新的渲染机位。')
    key('核心设计在于把单图预测的三维高斯作为生成前的共享几何条件。先在三维中建立部件之间的相对位置，再按扩散模型的目标相机成组投影。整个流程无需人工标注部件、输入真实深度或按物体类别切换规则。')
    p('前端高斯、深度控制网络、多视图扩散模型和重建器均采用已有预训练模型。本章实现和检验的是三维先验的构造与机位对齐，以及从引导生成到重建新视角的效果传递。固定控制强度和采样步数沿用公开配置。')
    h('3.3　从单图构造六视角共享几何先验')
    sub('3.3.1　初始三维高斯的预测')
    p('利用输入物体的前景掩码统一裁剪和居中。几何分支将 252 × 252 的前景亮度图与掩码送入预训练 Triplane Gaussian Transformer（TGS），得到 16,384 个三维高斯。每个高斯以中心、尺度、旋转和不透明度描述空间占据情况。渲染深度时仅使用几何与可见性信息。彩色参考图仍保留原有颜色。')
    p('初始高斯通过单张图像估计。不可见侧的几何来自模型先验，不能视作实测结果。对于细小开口、相互靠近的部件，多个高斯在图像上的投影重叠，可能把空隙填实。后文将分别比较轮廓覆盖、共同可见区域的深度误差和最终渲染质量。')
    sub('3.3.2　与生成机位对齐的可见深度渲染')
    p('对机位 v 的像素 u，将投影到该像素的高斯按相机深度从近到远排序。令 αᵢ 为第 i 个高斯在该像素的有效不透明度，zᵢ 为相机坐标系的光轴深度。以到达该高斯前的剩余透射率计算可见贡献。')
    put('eq','w_i(u)=α_i(u) ∏_{j<i}(1−α_j(u))','w_i(u)=\\alpha_i(u)\\prod_{j<i}(1-\\alpha_j(u))')
    put('eq','A_v(u)=Σᵢ wᵢ(u)　　D_v(u)=Σᵢ wᵢ(u) zᵢ / A_v(u)','A_v(u)=\\sum_i w_i(u),\\quad D_v(u)=\\frac{\\sum_i w_i(u)z_i}{A_v(u)}')
    p('在累积不透明度 Aᵥ 大于 0.5 的像素保留期望深度，其余位置设为透明背景。每个视角分别将前景内的深度归一化，近处较暗、远处较亮。由此保留每个机位内的相对深度与轮廓。跨视角联系来自共同的高斯与相机变换，不能直接比较两幅归一化深度图的灰度来判断绝对距离。')
    tab('六个目标机位的排列',['画布','左列 · 方位角 / 仰角','右列 · 方位角 / 仰角'],[
    ['第 1 行','V1　30° / +30°','V2　90° / −20°'],
    ['第 2 行','V3　150° / +30°','V4　210° / −20°'],
    ['第 3 行','V5　270° / +30°','V6　330° / −20°']],[140,290,290])
    p('实验采用归一化半径 2 和 47.1° 视场角。每幅深度图为 320 × 320 像素，六幅按表中顺序拼为宽 640、高 960 的控制图。若交换两个单元，即使每幅深度都来自同一高斯场，也会把正确的观测送到错误机位。')
    fig('figs/depth.png','同一高斯场在六个机位下的深度与生成图','举手玩偶与 GSO 螺旋桨飞机，种子 42。每列深度和 RGB 对应一个机位。为方便阅读，图中将六个机位横向展开。')
    h('3.4　基于深度条件的六视图联合生成')
    p('Zero123++ v1.1 的图像编码器与 VAE 从彩色参考图提取外观条件。预训练 Depth ControlNet 在去噪过程中读取六机位深度条件及当前噪声状态，为主干网络的下采样层和中间层产生多尺度控制残差。六视图在同一潜变量画布中联合采样。')
    put('eq','h′ₗ,ₜ = hₗ,ₜ + λ rₗ,ₜ　　λ = 0.75',"h'_{l,t}=h_{l,t}+\\lambda r_{l,t},\\quad\\lambda=0.75")
    p('其中 h 表示主干接收的特征，r 表示对应层的深度控制残差，l 和 t 分别表示注入位置和时间步。12 路下采样残差和 1 路中间残差共用同一系数。固定的是乘数，残差本身仍随空间位置、层和去噪状态改变。采用 Euler ancestral 调度器、36 步去噪和 4.0 的无分类器引导强度。')
    p('对几何引导的预期是减少不同视角中可见部件的布局冲突。两个表面即使具有相似深度，也可能对应完全不同的纹理。因此，同一份深度条件无法单独决定眼睛应出现在头部哪一侧。')
    h('3.5　从生成视图重建三维高斯')
    p('将生成画布恢复成六张图像，利用 U²-Net 提取前景，缩放至 512 × 512 后合成白底。将六张 RGB 图像及其名义机位送入 GeoLRM，跳过其内部的多视图生成步骤，以保证实际重建的图像就是前一节评估的六张图。')
    p('将机位转换至 GeoLRM 的 OpenGL 相机坐标系，输入分辨率为 448 × 448，按训练空间半径 1.5 对生成机位和评价机位同步换算。模型先预测稀疏空间锚点，再解码得到最终高斯 G₁。对输出应用 1/255 的不透明度阈值，导出 3DGS，并渲染未作为重建输入的机位。')
    key('G₀ 只为引导生成提供深度。G₁ 由六张生成图重新估计，没有将 G₀ 直接复制或并入最终结果。若引导只改善了六张图的表面观感，新机位未必同时改善。')
    fig('plates/X214-123-geo.png','从新机位观察玩具马的马蹄和腹部轮廓','X214，种子 123。两组使用同一 GeoLRM 和相机。对照 N1、N2 的短突起和蹄端，检查生成图中的后腿变化是否保留。')
    h('3.6　实验与分析')
    sub('3.6.1　配对实验与评价指标')
    p('在 RTX A6000 上开展实验。开发集含 17 件合成物体和 9 件 Google Scanned Objects（GSO）扫描资产，包含关节姿态、细杆、开口、工具及交通玩具等结构。扫描资产的输入和真值也由渲染得到。样本曾用于观察失败模式与选择配置，部分物体是相近变体，结果限于这批开发样本。')
    p('每件物体用 3 个种子配对。沿用历史记录中的 42、123、2026，X174 的首个种子为 2718。每组方法生成 78 套六视图，共 468 张，并分别重建 78 份三维高斯、渲染 468 张新视图。完整统计包含失败例。示例与红框在结果生成后按可读性选取，不参与推理、评分或样本剔除。')
    tab('主实验的配对设置',['对照组','六视图生成','下游重建'],[
    ['A　无引导','Zero123++ v1.1，保留参考图条件','U²-Net → GeoLRM'],
    ['F　共享几何引导','同一生成器，增加 TGS 六机位预测深度与固定权重 0.75 的深度控制','相同分割和重建配置']],[175,372,218])
    p('A 和 F 共享输入、参考图预处理、目标相机、种子、采样步数及评价程序。真值仅进入离线评价。新机位 N1 至 N6 的方位角与仰角依次为 (90°, 0°)、(270°, 0°)、(115°, 12°)、(190°, 15°)、(305°, 0°)、(40°, 0°)。V 与 N 编号相同也不表示同一机位。')
    tab('指标与解释范围',['问题','测量方法','判断时的边界'],[
    ['视图之间能否互相解释','MEt3R ↓，256 像素，相邻六对含 V6 到 V1','在估计的重叠区域比较重投影特征，受匹配与可见范围影响'],
    ['轮廓是否贴近真值','前景交并比 IoU ↑','生成图依赖前景提取，重建图依赖渲染透明度'],
    ['图像与真值是否接近','LPIPS ↓，AlexNet 0.1。新视图另报 PSNR ↑','包含机位与外观偏差，无法充当纯几何指标'],
    ['是否出现局部矛盾','可见机位间逐部件核查，GT 辅助判断遮挡','回顾性目视分析，不计算总体语义修复率']],[170,280,325])
    p('每套先在六个视角或六个视图对上求均值。对每个物体先平均三种子的配对差，再以物体为单位有放回重采样 20,000 次，报告均值差的 2.5% 与 97.5% 分位数。表中改善数按 78 个配对统计。各子实验有重叠，样本量不累加。')

def results():
    sub('3.6.2　共享几何对六视图和最终重建的影响')
    tab('无引导 A 与共享几何引导 F 的主实验',['评价量','A','F','F 改善','F−A 的 95% 区间'],[
    mainrow('rgb','met3r','六视图 MEt3R ↓'),mainrow('rgb','lpips','六视图 LPIPS ↓'),mainrow('rgb','iou','六视图 IoU ↑'),
    mainrow('geo','lpips','重建 LPIPS ↓'),mainrow('geo','iou','重建 IoU ↑'),mainrow('geo','psnr','重建 PSNR ↑ (dB)',2)],[195,94,94,109,245])
    p('加入共享几何条件后，六视图 MEt3R 的均值降低 0.0196，54/78 对改善，52/78 对的 MEt3R 与生成 LPIPS 同时下降。MEt3R 的配对区间跨过零，尚不能断言这一收益会稳定出现在新物体上。平均重叠比例从 0.4000 升至 0.4150，未观察到因平均重叠范围缩小而产生的表面改善。')
    p('保真度的证据更强。六视图 LPIPS 从 0.2175 降至 0.1106。相同重建器在新机位上的 LPIPS 从 0.2162 降至 0.1187，降幅约 45.1%，前景 IoU 增加 0.1759。由于几何条件也改变了生成图与目标机位的对齐程度，两项变化之间的因果贡献尚不能完全分开。')
    put('board','figs/wins.svg')
    tab('物体类型与三种子稳定性',['子集','MEt3R　A → F','生成 LPIPS　A → F','重建 LPIPS　A → F','三个种子 MEt3R 均改善'],[
     [label,*[' → '.join(num(old(s,k,g)[v]) for v in ('base_mean','arm_mean')) for s,k in [('rgb','met3r'),('rgb','lpips'),('geo','lpips')]],cnt] for g,label,cnt in [('synthetic','合成 17 件','9/17'),('GSO','扫描 9 件','5/9'),('all','合计 26 件','14/26')]],[105,165,169,169,163])
    p('在 9 件扫描资产上，19/27 对的 MEt3R 下降，但按物体取均值仍有 4 件变差。以 X174 乌龟玩具车为例，三个种子的 MEt3R 均变差，重建 LPIPS 和 IoU 却均改善。跨视角特征匹配、真值保真度和下游可重建性反映不同性质，需要同时报告。')
    fig('stability/figure.png','逐物体与逐种子的改善方向','按物体列出全部 78 对，避免把少数好看的局部当成总体趋势。三个种子重建 LPIPS 均改善的物体为 22/26。')
    sub('3.6.3　可见部件与新机位的对应分析')
    p('按相同机位比较各方法，并固定局部观察框。优先查看能排除完全遮挡的部件，再对照真值和新机位。以下选例覆盖姿态、部件连接、开放结构和数量。目视结论仅对应标明的样本与观察角度。')
    fig('plates/seeds-H05.png','举臂姿态的三次重复采样','无引导组 V1 均有伸到头旁的红色肢段与黄色端点，V5 两只手却都低于肩。F 三次都保留举臂线索，种子 123 的后脑仍出现眼睛。')
    fig('plates/X214-123.png','玩具马的后蹄是否延伸到腹部下方','X214，种子 123。无引导 V1 可见向下延伸的蹄端，V2、V5 后腿只剩短突起。F 恢复向下的轮廓。侧视可能发生前后腿重叠，因此不直接按腿数判定。')
    fig('plates/seeds-X214.png','同一玩具马在不同种子下的后腿','种子 123、2026 的差别较直观，种子 42 的 A 已能看到向下延伸的后腿。新机位表现见 3.5 节。')
    fig('plates/N04-42.png','椅背开口的局部恢复','N04，种子 42。A 的 V4 仍可见间隙，V5 接近实板。F 恢复部分开口，但未完全分离。V4 存在斜视歧义，此例仅标为疑似冲突，且整套 MEt3R 略有上升。')
    fig('plates/X106-2026.png','球头立柱在两个可见机位的读数','X106，种子 2026。V1、V2 的 A 可辨 6 个和 5 个球头，F 均可辨 6 个。其余种子的 V5 仍有多出球头的风险，无法推断可靠计数。')
    fig('plates/H14-42.png','双视角同时断臂与结构恢复','H14，种子 42。A 的 V2 和 V4 都有断口，F 都恢复了连接。这说明局部结构保真度改善，两幅图共同画错不构成内部冲突。')
    link('补充图 · 七件物体的完整生成与重建对照','examples84.md')
    link('补充图 · 七件物体逐种子复核与观察窗口','parts84.md')
    sub('3.6.4　消融实验与配置选择')
    p('主实验通过关闭几何条件检验整条引导路径。下文固定其他设置，分别改变几何来源、前景内的深度信息、深度与机位的对应关系以及控制强度。最后固定生成结果比较重建器，使前端选择与后端选择各有独立依据。')
    front()
    p('保留轮廓后，内部深度与机位对应还有多大作用？在同一批 9 个样本上构造两个对照。平坦深度保留六张图的透明度与前景轮廓，将各自前景的灰度替换为该视角的平均值。机位错位仅交换仰角相同的 V2 和 V4 两张条件图，其余四幅保持不变。')
    put("slot","flat")
    if P("flat-stats.csv").exists():
        flat=read('flat-pairs.csv');m=[v for v in flat if v['arm']=='FL'];assert len(m)==9
        fs=read('flat-stats.csv');ord9=[r for r in read('ablation/summary.csv') if r['sample']=='order9']
        out=[]
        for a,label in [('A','无引导'),('FL','保留轮廓，抹平深度'),('W','预测深度，V2 与 V4 互换'),('F','预测深度，正确机位')]:
            d=m if a=='FL' else [v for v in ord9 if v['arm']==a]
            out.append([label,*[num(mean(float(q[k]) for q in d),5) for k in ('met3r','lpips','iou')]])
        tab('同一批 9 件物体的深度内容和机位消融',['条件','MEt3R ↓','生成 LPIPS ↓','轮廓 IoU ↑'],out,[296,138,169,142])
        p('恢复正确机位后，9 件中有 5 件的 MEt3R 降低、8 件的 LPIPS 降低、9 件的轮廓 IoU 提升。正确配准对机位保真度的支持较强，对视图内部一致性的支持相对有限。')
        fz={r['metric']:r for r in fs}
        p('与平坦深度相比，保留内部深度起伏后，MEt3R、LPIPS 和轮廓 IoU 分别有 '+ '、'.join(fz[k]['F_wins']+'/9' for k in ('met3r','lpips','iou'))+' 件改善。平坦深度仍包含由同一高斯场投影得到的六个轮廓，因此该实验检验的是轮廓之外的深度信息。')
    else:
        p("只交换 V2 与 V4 的两幅深度图时，MEt3R 为 0.2897，LPIPS 为 0.1158。恢复正确机位后分别降至 0.2760 和 0.0928。")
    put("slot","endflat")
    fig('ablation/order.png','仅交换两幅深度条件的机位','先比较 V2 和 V4 是否互换，再看下方生成图的部件位置。相同高斯场若送错视角，仍会引入布局偏差。')
    p('控制强度如何确定？在四件物体上保留完整强度扫描，再在 14 件物体上比较共同具备的 0.50 和 0.75 两个档位。控制强度是超参数，无引导组关闭深度条件。')
    a=read('ablation/summary.csv')
    tab('固定强度的敏感性',['物体数','强度','MEt3R ↓','生成 LPIPS ↓'],[[r['n'],'无引导' if r['arm']=='A' else num(r['scale'],2),num(r['met3r'],5),num(r['lpips'],5)] for r in a if r['sample'] in ('sweep4','paired14')],[133,178,175,201])
    p('四件样本的平均 MEt3R 在 0.75 最低，1.00 的 LPIPS 略低，两档之间的 MEt3R 各有两件占优。14 件样本中，强度从 0.50 增至 0.75 后，10 件的 MEt3R 和 12 件的 LPIPS 降低，9 件同时改善。采用 0.75 作为固定配置，没有按样本挑选权重。四件强度扫描和九件机位消融均包含在 14 件之内。')
    fig('ablation/strength.png','同一输入、同一种子下的引导强度变化','从左到右检查外轮廓、细杆分离程度及与真值的对应。加大权重也可能加强前端已有的形状错误。')
    p('生成图固定后，重建器的选择有多大影响？三种重建器使用相同的 78 套 F 图像与前景掩码，按各自的相机接口完成重建。')
    tab('固定 F 的三种 3DGS 重建配置',['重建器','新视角 IoU ↑','LPIPS ↓','PSNR ↑ (dB)','前景并集 PSNR ↑'],[[v['model'],num(v['iou']),num(v['lpips']),num(v['psnr'],2),num(v['union_psnr'],2)] for v in read('reference/backend-summary.csv') if v['group']=='all'],[174,141,113,140,177])
    p('GeoLRM 的均值表现最好。相较 SplatAnything，重建 IoU 高 0.0118，配对区间为 [0.0028, 0.0227]。LPIPS 差为 −0.0027，区间为 [−0.0062, 0.0005]，两种配置的感知质量仍很接近。FreeSplatter-O 需自估相机再配准，各配置在尺度、过滤和渲染器上也有差异，结论只适用于本实验的完整配置。')
    fig('figs/backends.png','固定六视图，更换重建器后观察同一新机位','各行使用完全相同的 F 图像。重点看衣架底座、飞机机翼和机器人脚部。局部锐利程度与整体几何保真度可以有不同排序。')
    sub('3.6.5　失败模式及适用范围')
    p('当初始高斯已误把空隙填实，六张深度图可能将同一错误传播到多个视角。另一方面，深度能说明某个表面在何处，却未必能说明表面应有什么图案。两类误差在重建后均可能保留。')
    fig('plates/N24-42.png','五齿工具的共同错误','种子 42。V2 与 V5 的齿数读数从 4 和 5 变得接近，但齿顶出现真实物体没有的横向连接。相同读数不能保证拓扑正确。')
    fig('plates/N24-42-geo.png','多余横杆进入最终三维高斯','在新机位检查齿顶。若重建器同时接收多幅带有横杆的图像，重建结果也可能保留错误连接。')
    fig('plates/H05-123-geo.png','姿态恢复后，背面仍出现眼睛','H05，种子 123。观察 N2 后脑与 N1 正面。该例体现深度条件对表面语义的限制。')
    p('在预先存档的五件玩偶、三种子、两个背面观察框上，以灰度小于 60 的像素占观察框面积至少 1% 为暗斑阳性。30 个区域中，A 有 2 个阳性，F 有 16 个，GT 为 0 个。该代理量对阴影也敏感，只描述这组局部风险。它提醒我们，改善姿态的同时也可能增加背面纹理重复。')
    h('3.7　本章小结')
    p('本章从多张图能否由一个静态物体解释出发，将同一组单图预测的高斯投影到六个目标机位，以深度约束结构，以彩色参考图保留外观，再从生成结果重建一份新的三维高斯。部件布局在不同视角间的联系由共享三维几何建立，方法无需额外训练。')
    p('在 26 件物体的配对实验中，F 降低了平均跨视图特征误差，并使更多物体在不同随机种子下获得更接近真值的生成图和重建图。最稳定的证据来自新视角保真度。细结构误填和背面重复纹理仍会发生，所得结果尚不足以证明普遍消除了跨视图不一致。')

def front():
    p('为什么选 TGS 作为几何前端？以同一组单图分别运行 Splatter Image、TRELLIS 和 TGS。每个前端只估计一份几何，再渲染固定机位的六个深度图。仅在评估阶段读取真值。相机系深度误差在真值与三个前端均有前景的共同像素上计算，使用归一化编码前的相机 Z，单位为归一化场景长度。')
    p('Splatter Image 使用多类别权重并校准输入裁剪，TRELLIS 采用 image-large 的高斯输出并仅根据输入图配准，TGS 沿用亮度与掩码分支。三者的输入来源相同，模型所需的预处理、尺度和配准方式不同。这里比较三套可部署的前端配置，配准误差也计入结果。')
    stats=read('front-depth-stats.csv')
    def value(ds,scope,k,a):
        v=next(x for x in ds if x['other']==('SI' if a=='F' else a) and x['scope']==scope and x['metric']==k)
        return num(v['tgs_mean' if a=='F' else 'other_mean'])
    arms=[('SI','Splatter Image'),('TR','TRELLIS'),('F','TGS')]
    tab('同一输入替换几何前端，每件对应六个机位',['几何前端','全体 IoU ↑','全体 MAE ↓','扫描 IoU ↑','扫描 MAE ↓'],[[t,*[value(stats,s,k,a) for s in ('all','GSO') for k in ('depth_iou','mae_shared')]] for a,t in arms],[183,137,148,133,150])
    put('board','figs/depthscores.svg')
    p('三者都覆盖的像素平均占真值前景的 48.7%。为避免只看重叠区域而忽略缺失部件，同时报告完整前景 IoU。TGS 的 IoU 分别在 25/26 件和 22/26 件上高于 Splatter Image 和 TRELLIS，共同区域 MAE 分别在 24/26 件和 21/26 件上更低。相较 TRELLIS，TGS 的平均 IoU 高 0.1276，按物体配对的 95% 区间为 [0.0738, 0.1745]。')
    fig('figs/prior-X082.png','前端替换后，椅背是否保留开口','X082。TGS 的六机位平均轮廓 IoU 为 0.8601，但 V2 立柱间存在粘连，TRELLIS 在该位置保留了更清晰的空隙。')
    fig('figs/prior-rgb-X082.png','同样的生成参数，椅背如何变化','X082，种子 42。Splatter Image 条件下 V2 椅背接近实板。TRELLIS 与 TGS 条件下都能看到开口，深度缺陷未必原样传递。')
    fig('figs/prior-H05.png','举臂玩偶的三种预测几何','H05。Splatter Image 的举臂投影不清，TRELLIS 保留的手臂更细，TGS 在头手相邻处仍有局部粘连。')
    fig('figs/prior-rgb-H05.png','三种前端引导同一个生成器','H05，种子 42。三个前端得到不同的手臂姿态和头身朝向。观察 V2 中手与头部之间的距离。')
    fig('figs/prior-X214.png','反例，玩具马的前端排序','X214 的六机位前景 IoU 以 TRELLIS 的 0.6407 较高，TGS 为 0.6087。单个物体的排序可以和总体均值不同。')
    link('前端几何 · 逐物体的完整结果','front-depth-pairs.csv')
    put('slot','front')
    if P('frontend-stats.csv').exists():
        s=read('frontend-stats.csv')
        p('前端产生的深度是否也更适合生成与重建？每件取已存档的第一组种子，除 X174 用 2718 外均为 42。三种前端共享彩色参考图、目标相机、随机数设置、0.75 控制强度、36 步采样和 GeoLRM。该替换实验每件一种子，与主实验三种子均值分开报告。')
        tab('同一组 26 件输入沿不同几何前端运行至最终 3DGS',['前端','MEt3R ↓','生成 LPIPS ↓','重建 LPIPS ↓','重建 IoU ↑','PSNR ↑'],[[t,*[value(s,'all',k,a) for k in ('met3r','rgb_lpips','geo_lpips','geo_iou','geo_psnr')]] for a,t in arms],[150,103,132,132,113,102])
        for r in s:
            if r['scope']=='all' and r['metric']=='geo_lpips':
                p('重建 LPIPS 的配对差值取 TGS 减 '+dict(arms)[r['other']]+'，均值为 '+delta(r['delta_F_minus_other'])+'，95% 区间为 '+ci(r)+'，TGS 在 '+r['F_wins']+'/26 件上更低。')
        p(P('selection.txt').read_text().strip())
        fig('figs/prior-geo-H05.png','举臂玩偶的三种最终重建','以相同 GeoLRM 分别接收三组生成图，再从 N1 至 N6 渲染。请结合对应六视图检查手臂与头部的位置。')
        fig('figs/prior-geo-X082.png','椅背结构能否保留到重建端','相同新机位，观察同一椅背上横梁和开口的连通情况。')
        link('前端替换 · 全部 26 件物体的生成与新机位明细','frontend-pairs.csv')
    put('slot','endfront')
def refs():
    h('文献与复现材料')
    p('相关工作与方法出处')
    for label,url in [
    ('Li 等 · FlashWorld，ICLR 2026。比较两类生成路线的出发点','https://imlixinyang.github.io/FlashWorld-Project-Page/'),
    ('Wen 等 · Ouroboros3D，CVPR 2025。扩散与重建的迭代反馈','https://openaccess.thecvf.com/content/CVPR2025/papers/Wen_Ouroboros3D_Image-to-3D_Generation_via_3D-aware_Recursive_Diffusion_CVPR_2025_paper.pdf'),
    ('Zou 等 · Triplane Meets Gaussian Splatting，CVPR 2024。单图预测高斯','https://zouzx.github.io/TriplaneGaussian/'),
    ('Shi 等 · Zero123++，2023 技术报告。联合多视图扩散','https://arxiv.org/abs/2310.15110'),
    ('Zero123++ 官方实现 · Depth ControlNet、0.75 控制强度和 36 步示例','https://github.com/SUDO-AI-3D/zero123plus'),
    ('Zhang 等 · GeoLRM，NeurIPS 2024。多视图三维高斯重建','https://proceedings.neurips.cc/paper_files/paper/2024/hash/6506964d22ede4d36adae956e6a9919a-Abstract-Conference.html'),
    ('Szymanowicz 等 · Splatter Image，CVPR 2024。单图重建对照','https://openaccess.thecvf.com/content/CVPR2024/papers/Szymanowicz_Splatter_Image_Ultra-Fast_Single-View_3D_Reconstruction_CVPR_2024_paper.pdf'),
    ('Xiang 等 · TRELLIS，CVPR 2025。结构化三维潜变量与高斯解码','https://microsoft.github.io/TRELLIS/'),
    ('Asim 等 · MEt3R，CVPR 2025。跨视图一致性评价','https://openaccess.thecvf.com/content/CVPR2025/papers/Asim_MET3R_Measuring_Multi-View_Consistency_in_Generated_Images_CVPR_2025_paper.pdf'),
    ('Zhang 等 · LPIPS，CVPR 2018。感知距离','https://richzhang.github.io/PerceptualSimilarity/'),
    ('Qin 等 · U²-Net。前景分割','https://github.com/xuebinqin/U-2-Net'),
    ('Google Scanned Objects · 扫描资产来源','https://research.google/resources/datasets/scanned-objects-google-research/')]:
        link(label,url)
    p('实验数据与复核')
    for a,b in [('主实验 · 78 对六视图得分','reference/rgb-pairs.csv'),('主实验 · 78 对最终 3DGS 得分','reference/geo-pairs.csv'),('三种子配对稳定性','stability/notes.md'),('部件观察记录与红框位置','parts84.csv'),('三种单图几何的 468 个视角','depth-views.csv'),('强度和机位消融说明','ablation/notes.md'),('三种重建配置的同源对照','reference/backend-pairs.csv'),('玩偶背面观察区统计','reference/areas.csv')]:link(a,b)
    if P('flat-stats.csv').exists():link('保留轮廓的平坦深度对照','flat-pairs.csv')

