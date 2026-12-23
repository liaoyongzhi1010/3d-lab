const fs=require('fs'),cp=require('child_process'),path=require('path')
const root=process.argv[2]||'experiment-preview/tgs36/raw',out=process.argv[3]||'experiments/reconstruction-1/results/tgs36/figures'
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
 rect(x,y,N-4,N-4,v<0?'#808080':'#192d40')
 buf.push('<svg x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" viewBox="'+[ox,oy,dim,dim].join(' ')+'"><use xlink:href="#'+id+'"/></svg>')
 if(box){const [a,b,c,d]=box.map(i=>i*(N-4)/320);rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,'#f6f8fb');t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')
 cols.forEach((c,j)=>t(left+N*(j+.5),105,c,18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=122+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'})
}


const cases={T10:'三脚凳',W101:'七柱椅背',T11:'五脚凳',T12:'四脚凳',W116:'四柱椅背',W117:'五柱椅背',W118:'六柱椅背',W98:'球头立柱'}
const cols=['输入原图','V1   30°','V2   90°','V3   150°','V4   210°','V5   270°','V6   330°']
const regions={T10:{1:[145,104,117,149],3:[111,100,104,154],5:[55,109,86,143]},W101:{0:[50,56,194,110],3:[56,56,207,117],4:[56,65,190,148]}}
function row(c,key,a,b,box=false,vs=[0,1,2,3,4,5]){
 return [a,b,[[c+'/input',-1],...vs.map(v=>[c+'/'+key,v,box&&regions[c]?.[v]])]]
}
const has=(c,file)=>fs.existsSync(path.join(root,c,file+'.png'))
const focus=['T10','W101']
if(focus.every(c=>has(c,'fit'))){
 draw('depth','共享高斯的六视角深度与置信度','每四行一个物体，置信度越亮越可靠。第三行为按输入图估计支撑布局后重新渲染的深度。GT 只用于评测。',cols,focus.flatMap(c=>[['raw','TGS 深度'],['raw-conf','深度置信度'],['fit','局部校正'],['GTdepth','GT 深度']].map(([key,label])=>row(c,key,label,cases[c]))),156)
}
for(let [c,label] of Object.entries(cases)){
 if(!has(c,'raw'))continue
 const rich=has(c,'fit')
 for(let s of [42,123,2026]){
 if(!has(c,'C'+s)||!has(c,'B'+s))continue
 const key=c+(s===42?'':'-'+s),title=label+'   /   '+c+'     ·     种子 '+s
 const list=[['raw','TGS 深度','六个机位'],['A'+s,'A 无引导','Zero123++'],['B'+s,'B 固定引导','原始深度'],['C'+s,'C 自适应','原始深度']]
 const extra=[['fit','校正深度','输入布局拟合'],['D'+s,'D 固定引导','校正深度'],['E'+s,'E 自适应','校正深度']]
 const gt=['GT','GT','真实参考']
 const ok=rich&&has(c,'E'+s)&&has(c,'D'+s)
 const pro=['F'+s,'F 自适应','校正＋空隙保护']
 const done=ok&&has(c,'F'+s)
 let items=[...list,...(ok?extra:[]),...(done?[pro]:[]),gt]
 const make=(data,box=true,vs)=>data.map(([k,a,b])=>row(c,k,a,b,box,vs))
 draw(key,title,'B / C 使用相同的 TGS 深度。'+(rich?'D / E / F 使用局部校正深度。':'')+'固定引导为 0.5。'+(regions[c]?'红框在各行圈出相同位置。':''),cols,make(items),175)
 if(done){
 const show=[list[0],extra[0],list[1],list[2],extra[1],extra[2],pro,gt]
 draw(key+'-main',title+'    ·    引导与局部校正','B 使用原始深度，D、E、F 共用校正深度。对比 D、E 和 F 可单独观察引导策略的影响。',cols,make(show),166)
 if(regions[c]&&has(c,'G'+s)){
 draw(key+'-ablation',title+'    ·    同一份校正深度','固定 0.5、第一版自适应、仅使用时间调度、同时使用空间和时间权重。G 和 F 的时间曲线完全相同。',cols,make([extra[0],['fit-protect','空间权重','明亮处更强'],extra[1],extra[2],['G'+s,'G 仅时间','无空间权重'],pro,gt]),164)
 }
 }
 if(s===42&&regions[c]){
 draw(key+'-pure',title+'    ·    仅改变引导策略','B 和 C 使用完全相同的六张深度。固定引导强度为 0.5。红框在同一机位按固定坐标绘制。',cols,make([...list,gt]),175)
 if(ok){
 let vs=Object.keys(regions[c]).map(Number)
 draw(c+'-zoom',title+'    ·    结构局部对比','前两行看原始与校正深度，接着比较无引导、固定和两种自适应生成。', ['输入原图',...vs.map(v=>'V'+(v+1))],make([list[0],extra[0],list[1],list[2],list[3],extra[1],...(done?[pro]:[extra[2]]),gt],true,vs),205)
 draw(c+'-clean',title+'    ·    无标注原始结果','B 和 C 使用 TGS 深度，D 和 E 使用局部校正深度。每张图均保留完整画幅。',cols,make(items,false),221)
 }
 }
 }
}

if(focus.every(c=>has(c,'F42'))){
 const views={T10:[1,3],W101:[0,3]}
 const rows=[['raw','TGS 深度'],['fit','校正深度'],['A42','A 无引导'],['B42','B 原始固定'],['D42','D 校正固定'],['E42','E 自适应'],['F42','F 空隙保护'],['GT','GT 彩色']]
 draw('paired','从深度到生成结果   /   两类重复结构','三脚凳看 V2 和 V4 的额外支撑，七柱椅背看 V1 和 V4 的柱间空隙。D、E、F 使用相同的局部校正深度。',
 ['输入原图','三脚凳 V2','三脚凳 V4','输入原图','七柱椅背 V1','七柱椅背 V4'],
 rows.map(([f,n])=>[n,'',focus.flatMap(c=>[[c+'/input',-1],...views[c].map(v=>[c+'/'+f,v,regions[c][v]])])]),168)
}
for(const c of focus){
 if(!has(c,'F2026'))continue
 const vs=Object.keys(regions[c]).map(Number),v=c==='T10'?3:0
 draw(c+'-seeds',cases[c]+'   /   同一机位，三个种子','每行使用相同的随机种子。D、E、F 都使用同一份校正后深度。', ['原图','A 无引导','B 原始固定','C 原始自适应','D 校正固定','E 自适应','F 空隙保护','GT'],
 [42,123,2026].map(s=>['种子 '+s,'V'+(v+1),[[c+'/input',-1],...['A','B','C','D','E','F','GT'].map(a=>[c+'/'+(a==='GT'?a:a+s),v,regions[c][v]])]]),158)
}

// Plot per-seed values and means. Values are unchanged from the scored six-view outputs.
function records(pathname){
 const rows=fs.readFileSync(pathname,'utf8').trim().split(/\r?\n/).map(v=>v.split(','))
 const fields=rows.shift()
 return rows.map(row=>Object.fromEntries(fields.map((k,i)=>[k,row[i]])))
}
function dashboard(){
 const data=records(path.join(out,'..','paired.csv')),avg=a=>a.reduce((x,y)=>x+y,0)/a.length
 let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="870" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="#f7f9fb"/>'
 const t=(x,y,v,n=16,color='#15364b',a='start')=>svg+='<text x="'+x+'" y="'+y+'" fill="'+color+'" font-size="'+n+'" text-anchor="'+a+'">'+v+'</text>'
 const bar=(x,y,w,h,f)=>svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="3" fill="'+f+'"/>'
 t(24,40,'同一个物体的三次配对生成',27)
 t(24,72,'条形为三个种子的平均值，白点表示单次结果。每个视角的真值只用于评价。',17,'#577185')
 const names={A:'无深度',B:'原始固定',C:'原始自适应',D:'校正固定',E:'校正自适应',F:'校正＋空隙保护',G:'校正仅时间'}
 for(const [j,c] of focus.entries()){
 let oy=105+j*365
 t(24,oy+25,cases[c]+'   '+c,21)
 const cfg=[['conflict','共见分歧 ↓',.3,100,2,'%'],['part_both','部件双侧命中 ↑',1,100,1,'%'],['iou','轮廓 IoU ↑',1,1,3,''],['psnr','前景 PSNR ↑',25,1,2,' dB']]
 for(let k=0;k<cfg.length;k++) t(227+k*249,oy+25,cfg[k][1],17)
 for(const [i,a] of ['A','B','C','D','E','G','F'].entries()){
 const yy=oy+60+i*42,rows=data.filter(r=>r.case===c&&r.arm===a)
 if(rows.length!==3)throw Error(c+a)
 t(24,yy+6,a+'　'+names[a],17)
 for(const [k,[key,_,max,mul,digits,suffix]] of cfg.entries()){
 let ox=227+k*249,vs=rows.map(r=>+r[key]),val=avg(vs),w=148
 bar(ox,yy-10,w,20,'#e0e6ec')
 bar(ox,yy-10,val/max*w,20,a==='F'?'#00796b':a==='D'?'#285882':a==='E'?'#514c92':'#7699b2')
 t(ox+w+10,yy+5,(val*mul).toFixed(digits)+suffix,15)
 vs.forEach((v,q)=>svg+='<circle cx="'+(ox+v/max*w)+'" cy="'+(yy+(q-1)*5)+'" r="3.3" stroke="#254760" stroke-width=".9" fill="white"/>')
 }
 }
 }
 t(24,850,'横轴上限依次为 30%、100%、1.0 和 25 dB。B、C 共用原始深度，D、E、G、F 共用校正深度。',16,'#577185')
 cp.execFileSync('rsvg-convert',['-o',path.join(out,'metrics.png')],{input:svg+'</svg>'})
 const idx=path.join(out,'..','index.html')
 if(fs.existsSync(idx)){
  const html=fs.readFileSync(idx,'utf8')
  fs.writeFileSync(idx,html.replace(/const data=.*\n/,()=> 'const data='+JSON.stringify(data)+'\n'))
 }
}
if(fs.existsSync(path.join(out,'..','paired.csv')))dashboard()
