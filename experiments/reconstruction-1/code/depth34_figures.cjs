const fs=require('fs'),cp=require('child_process'),path=require('path')
const root=process.argv[2]||'experiment-preview/depth34/raw',out=process.argv[3]||'experiments/reconstruction-1/results/depth34/figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=143, W=left+N*cols.length+18,H=126+N*rows.length+17;
 let buf=[],ds=new Map()
 const rect=(x,y,w,h,b,stroke='none',s=0)=>buf.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+b+'" stroke="'+stroke+'" stroke-width="'+s+'"/>')
 const t=(x,y,msg,sz=19,bold=0,col='#18304b',anchor='start')=>buf.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+sz+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+msg+'</text>')
 const pic=(file,x,y,v=-1,box)=>{
 const key=path.join(root,file+'.png')
 if(!ds.has(key))ds.set(key,{id:'im'+ds.size,raw:fs.readFileSync(key).toString('base64'),w:v<0?640:640,h:v<0?640:960})
 const id=ds.get(key).id
 let dim=v<0?640:320,ox=v<0?0:(v%2)*320,oy=v<0?0:Math.floor(v/2)*320
 rect(x,y,N-4,N-4,file.endsWith('/SI')||file.endsWith('/R')||file.endsWith('/P')?'#121c29':'#808080')
 buf.push('<svg x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" viewBox="'+[ox,oy,dim,dim].join(' ')+'"><use xlink:href="#'+id+'"/></svg>')
 if(box){const [a,b,c,d]=box.map(i=>i*(N-4)/320);rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,'#f6f8fb');t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')
 cols.forEach((c,j)=>t(left+N*(j+.5),105,c,18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=122+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'})
}
function start(){
draw('baseline','无引导 · 同一张输入，换个角度就变了数量','Zero123++ v1.1   /   seed 42   /   36 步     红框标记同一组部件，右列为 Splatter Image 原始预测。',['输入','视角一','视角二','视角二深度'],[
['三脚凳','V1 → V4',[['T10/input',-1],['T10/A42',0,[65,121,190,169]],['T10/A42',3,[61,70,206,188]],['T10/SI',3]]],
['四柱椅背','V1 → V5',[['W116/input',-1],['W116/A42',0,[71,36,154,148]],['W116/A42',4,[44,64,215,143]],['W116/SI',4]]],
['六柱椅背','V2 → V5',[['W118/input',-1],['W118/A42',1,[89,53,165,119]],['W118/A42',4,[44,64,215,143]],['W118/SI',4]]]],216)
}
start()
function focus(cs,dest,title){
const conf={
T10:['三脚凳',3,[61,68,206,197]],W116:['四柱椅背',4,[45,66,215,141]],W118:['六柱椅背',4,[45,66,215,141]],T11:['五脚凳',3,[46,65,235,213]],W117:['五柱椅背',4,[43,62,222,146]],W101:['七柱椅背',1,[44,38,230,118]],T12:['四脚凳',3,[52,68,226,200]]}
draw(dest,title,'同一输入、相机与噪声，红框为观察区域。局部校正使用规则杆件假设。GT 仅用于评测。',['原图','无引导','自适应 · 通用','自适应 · 局部校正','GT'],cs.map(c=>{
 const [name,v,b]=conf[c]
 return [name,c+'  /  V'+(v+1),[[c+'/input',-1],...[ 'A42','D42','Q42','GT'].map(tag=>[c+'/'+tag,v,b])]]
}),207)}
function full(c,title){
 const rows=[['原始深度','Splatter Image','SI'],['校准深度','单图投影','R'],['局部校正','规则结构先验','P'],['无引导','A','A42'],['原始引导','B · 固定 0.5','B42'],['校准引导','C · 固定 0.5','C42'],['自适应','D · 通用','D42'],['保留背景约束','E · 自适应','E42'],['校正后固定','P · 固定 0.5','P42'],['校正后自适应','Q · 含结构先验','Q42'],['再约束连接','K · 追加诊断','K42'],['真实参考','仅评测','GT']].filter(r=>fs.existsSync(path.join(root,c,r[2]+'.png')))
 draw(c,c+'   '+title+'   /   六视图对照','Zero123++ v1.1  ·  36 步  ·  seed 42      同组内按相机顺序展示。深度图逐视角归一化。',['单图输入',...'123456'.split('').map(n=>'V'+n)],rows.map(([a,b,tag])=>[a,b,[[c+'/input',-1],...Array.from({length:6},(_,v)=>[c+'/'+tag,v])]]),197)}
focus(['T10','W116'],'first','第一批局部校正   /   观察腿与椅背缝隙')
focus(['W118','T11'],'second','六柱椅背与五脚凳   /   数量和连接关系分别检查')

function repeat(c,v,box,title){
draw(c+'-repeat',title,'每一列采用相同随机种子作配对比较。无引导若已正确，只能检验是否保持。',['种子 42','种子 123','种子 2026','GT'],[['无引导','A','A'],['局部校正','Q · 自适应','Q']].map(([a,b,tag])=>[a,b,[...[42,123,2026].map(s=>[c+'/'+tag+s,v,box]),[c+'/GT',v,box]]]),218)}
repeat('T10',3,[61,68,206,197],'三脚凳 V4   /   换随机种子后是否仍有多余的腿')
repeat('W116',4,[45,66,215,141],'四柱椅背 V5   /   观察数量与右侧立柱的连接')

draw('joint','椅背校正后，立柱有没有接上座面？','观察第五视角。红框标出立柱与座面接合处，连接约束只在这两把椅子上测试。',['输入','无引导','仅校正椅背','再加连接约束','GT'],['W116','W118'].map((c,i)=>[[ '四柱椅背','六柱椅背'][i],c+'   /   V5',[[c+'/input',-1],...['A42','Q42','K42','GT'].map(t=>[c+'/'+t,4,[46,132,222,87]])]]),206)

Object.entries({"T10":"三脚凳","T11":"五脚凳","T12":"四脚凳","W116":"四柱椅背","W117":"五柱椅背","W118":"六柱椅背","W101":"七柱椅背","W98":"球头立柱"}).forEach(([c,title])=>full(c,title))
draw('cases','六视图生成   /   八个物体与对照结果','每行固定同一机位。表中未加杆件先验的两列可单独用于检验单图深度引导。',['输入','无引导 A','原始深度 B','自适应 D','背景约束 E','GT'],[["T10",3],["T11",3],["T12",3],["W116",4],["W117",4],["W118",4],["W101",1],["W98",1]].map(([c,v])=>[{"T10":"三脚凳","T11":"五脚凳","T12":"四脚凳","W116":"四柱椅背","W117":"五柱椅背","W118":"六柱椅背","W101":"七柱椅背","W98":"球头立柱"}[c],c+'   /   V'+(v+1),[[c+'/input',-1],...['A42','B42','D42','E42','GT'].map(tag=>[c+'/'+tag,v])]]),171)
draw('splat','单图高斯深度   /   观察投影尺度、缝隙与置信度','置信度越亮，像素上的透明度累积越高、可见高斯的深度越集中。高置信度不代表预测正确。',['输入','原始深度','校准深度','置信度','局部校正深度','GT 深度'],[['T10',3],['T11',3],['W116',4],['W118',4]].map(([c,v])=>[{"T10":"三脚凳","T11":"五脚凳","T12":"四脚凳","W116":"四柱椅背","W117":"五柱椅背","W118":"六柱椅背","W101":"七柱椅背","W98":"球头立柱"}[c],c+'   /   V'+(v+1),[[c+'/input',-1],...['SI','R','Rconf','P','GTdepth'].map(tag=>[c+'/'+tag,v])]]),181)

draw('paired','同一物体，两个机位   /   部件数量与连接分开看','每组左图为 V1，右图机位见行名。Q 使用从单图拟合的杆件布局，红框标出错误最显眼的视角。',['输入','无引导 · V1','无引导 · 右','校正 Q · V1','校正 Q · 右','GT · V1','GT · 右'],[
 ['三脚凳','T10',3,[55,62,221,213]],['五脚凳','T11',3,[46,65,235,213]],['四柱椅背','W116',4,[45,66,215,141]],['六柱椅背','W118',4,[45,66,215,141]]].map(([a,c,v,box])=>[a,c+'  /  V'+(v+1),[[c+'/input',-1],...['A42','Q42','GT'].flatMap(tag=>[[c+'/'+tag,0],[c+'/'+tag,v,box]])]]),165)
draw('tripod','三脚凳   /   一次生成中的六个机位','同一张输入  ·  seed 42  ·  红框为 V4，留意凳面下方的粘连和腿尖偏色。',['输入','V1','V2','V3','V4','V5','V6'],[['无引导','A','A42'],['自适应','D · 无杆件先验','D42'],['局部校正','Q · 径向先验','Q42'],['真实参考','GT','GT']].map(([t,b,f])=>[t,b,[['T10/input',-1],...Array.from({length:6},(_,v)=>['T10/'+f,v,v===3?[55,62,221,213]:null])]]),165)
