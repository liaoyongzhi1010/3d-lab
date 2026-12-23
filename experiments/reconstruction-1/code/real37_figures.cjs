const fs=require('fs'),cp=require('child_process'),path=require('path')
const root=process.argv[2]||'experiment-preview/real37/raw',out=process.argv[3]||'experiments/reconstruction-1/results/real37/figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=149, W=left+N*cols.length+18,H=126+N*rows.length+17;
 let buf=[],ds=new Map()
 const rect=(x,y,w,h,b,stroke='none',s=0)=>buf.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+b+'" stroke="'+stroke+'" stroke-width="'+s+'"/>')
 const t=(x,y,msg,sz=19,bold=0,col='#18304b',anchor='start')=>buf.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+sz+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+msg+'</text>')
 const pic=(file,x,y,v=-1,box)=>{
 if(v===-2){
 const data=fs.readFileSync(path.join(root,file+'.jpg')).toString('base64')
 rect(x,y,N-4,N-4,'#eef2f5')
 buf.push('<image x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" preserveAspectRatio="xMidYMid meet" xlink:href="data:image/jpeg;base64,'+data+'"/>')
 return
 }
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



const names={plane:"玩具飞机部件",drill:"电钻",pot:"水壶",spray:"喷雾瓶",hammer:"锤子",brick:"积木",peg:"九孔板",spatula:"锅铲",clamp:"弹簧夹",shears:"剪刀",mug:"杯子",lock:"挂锁",wrench:"扳手",handle:"清洁剂瓶",rotor:"三叶桨",arch:"拱形积木",chain:"链条",wing:"机翼部件"}
const cols=['单图输入','V1 30°','V2 90°','V3 150°','V4 210°','V5 270°','V6 330°']
const exists=(c,f)=>fs.existsSync(path.join(root,c,f+'.png'))
const boxes={clamp:{1:[126,116,74,78],4:[123,115,81,80]},rotor:{0:[135,47,92,121],1:[136,64,138,100],2:[179,104,85,104],3:[81,28,98,132],4:[26,66,121,103],5:[101,111,65,63]},plane:{1:[41,74,70,125],2:[126,140,135,133],3:[101,183,108,96],4:[202,91,88,124]},spatula:{1:[123,143,154,69],2:[89,106,196,111],4:[96,121,145,105],5:[42,113,160,101]}}
const row=(c,k,a,b,mark=false)=>[a,b,[[c+'/input',-1],...Array.from({length:6},(_,i)=>[c+'/'+k,i,mark&&boxes[c]?.[i]])]]
const keys=Object.keys(names).filter(c=>exists(c,'A42'))
const sheet=(id,objects)=>draw(id,'真实物体   /   Zero123++ 无引导六视图','左列为 YCB 实拍照片提取的输入。右侧六列是同一次生成。每一行只用一张照片，种子 42。',cols,objects.map(c=>row(c,'A42',names[c],c,true)),173)
if(keys.length)sheet('screen',keys)
if(keys.length>=2)sheet('first',keys.slice(0,2))

if(exists('spatula','A42'))sheet('suspects',['plane','spatula'])

if(keys.length>14)sheet('screen3',keys.slice(14))
if(keys.length>=14){sheet('screen2',keys.slice(8,14));sheet('screen1',keys.slice(0,8))}
for(const c of keys){
 for(const seed of [42,123,777]){
 const d=exists(c,'D'+seed),a=exists(c,'A'+seed)
 if(!d||!a)continue
 const k=c+(seed===42?'':'-'+seed)
 const methods=[['raw','TGS 深度','亮度输入'],['opt','校正深度','源图轮廓'],['opt-conf','置信度','亮处支持较强'],['stable-conf','翻转一致性','亮处更稳定'],['A'+seed,'A 无引导','Zero123++'],['B'+seed,'B 固定引导','原始深度'],['C'+seed,'C 固定引导','校正深度'],['D'+seed,'D 自适应','校正深度'],['F'+seed,'F 翻转检查','不稳定处减弱']].filter(([tag])=>exists(c,tag))
 draw(k,names[c]+'   /   实拍单图   ·   种子 '+seed,'六个目标机位均从一个共享高斯场投影。仅用输入轮廓优化几何。每一列的机位固定，未使用目标视图真值。',cols,methods.map(([tag,name,n])=>row(c,tag,name,n,true)),167)
 draw(k+'-pair',names[c]+'   /   同一份输入与随机种子 '+seed,'输入来自 YCB 实拍照片。上两行是校正后深度和无引导结果，末行为自适应引导。红框用于定位观察区域。',cols,methods.filter(([tag])=>['opt','A'+seed,'D'+seed].includes(tag)).map(([tag,name,n])=>row(c,tag,name,n,true)),164)
 }
}

const avail123=keys.filter(c=>exists(c,'A123'))
for(let i=0;i<avail123.length;i+=6)draw('repeat'+(1+i/6),'真实物体   /   复测无引导六视图','每个物体仍只使用同一张实拍照片，种子改为 123。标记位置沿用第一次结果。',cols,avail123.slice(i,i+6).map(c=>row(c,'A123',names[c],c,true)),164)
for(const c of keys){
 if(exists(c,'F42'))draw(c+'-flip',names[c]+'   /   检查翻转后几何能否复现   ·   种子 42','输入水平翻转后再预测三维高斯，翻回原坐标并渲染。亮处表示两次预测更一致。红框仅用于结果对照。',cols,[row(c,'stable-conf','翻转一致性','两次预测',true),row(c,'A42','A 无引导','Zero123++',true),row(c,'D42','D 自适应','校正深度',true),row(c,'F42','F 翻转检查','不稳定处减弱',true)],167)
}

function focus(c,seed,ids){
 const arms=[['opt','校正深度','TGS'],['A'+seed,'A 无引导','Zero123++'],['B'+seed,'B 固定引导','原始深度'],['C'+seed,'C 固定引导','校正深度'],['D'+seed,'D 自适应','校正深度'],['F'+seed,'F 翻转检查','不稳定处减弱']]
 const rows=arms.filter(([tag])=>exists(c,tag)).map(([tag,a,b])=>[a,b,[[c+'/input',-1],...ids.map(i=>[c+'/'+tag,i,boxes[c][i]])]])
 draw(c+'-spot-'+seed,names[c]+'   /   局部结构对照   ·   种子 '+seed,'各行使用相同输入和目标机位。红框标出对照区域，没有参与推理。', ['单图输入',...ids.map(i=>cols[i+1])],rows,215)
}
if(exists('rotor','D123'))focus('rotor',123,[0,2,3,5])
if(exists('spatula','D42'))focus('spatula',42,[1,2,4,5])
if(exists('plane','D42'))focus('plane',42,[1,2,3,4])

const study=[['rotor',123,0,3],['spatula',42,0,2],['plane',42,2,1],['clamp',42,0,1]]
if(study.every(([c,s])=>exists(c,'F'+s)&&exists(c,'B'+s)))draw('overview','实拍物体   /   生成视图中哪些细节变了','行名下方标种子与机位。后三列和第二张无引导视图同机位。红框标位置，前三行为异常候选，末行为引导引入新凸起。',['实拍原图','单图输入','A 无引导 ①','A 无引导 ②','B 固定 ②','D 自适应 ②','F 翻转检查 ②'],study.map(([c,s,i,j])=>[names[c],s+'   V'+(i+1)+' / V'+(j+1),[[c+'/photo',-2],[c+'/input',-1],[c+'/A'+s,i,boxes[c]?.[i]],...['A','B','D','F'].map(t=>[c+'/'+t+s,j,boxes[c]?.[j]])]]),188)
if(exists('plane','F777'))for(const [c,_,i,j] of study.slice(0,3)){
 const tile=(key,num)=>[c+'/'+key,num,boxes[c]?.[num]]
 draw(c+'-seeds',names[c]+'   /   相同输入下的三次生成','每行使用同一种子。每个视角从左至右依次为无引导、校正后自适应、增加翻转检查。',['输入','V'+(i+1)+' · A','V'+(i+1)+' · D','V'+(i+1)+' · F','V'+(j+1)+' · A','V'+(j+1)+' · D','V'+(j+1)+' · F'],[42,123,777].map(seed=>['种子 '+seed,names[c],[[c+'/input',-1],...[i,j].flatMap(v=>['A','D','F'].map(t=>tile(t+seed,v)))]]),182)
}

const paired=path.join(path.dirname(out),'pairs.csv')
if(fs.existsSync(paired)){
 const values=fs.readFileSync(paired,'utf8').trim().split('\n').slice(1).map(r=>r.split(','))
 let svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="'+(210+values.length*40)+'" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="#f7f9fb"/>']
 const label=(x,y,txt,size=18,bold=false,fill='#15344b',anchor='start')=>svg.push('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+fill+'" font-weight="'+(bold?700:400)+'" text-anchor="'+anchor+'">'+txt+'</text>')
 label(24,42,'同一物体、种子下的轮廓冲突率（%）',29,true)
 label(24,79,'每行五组均为同一照片和种子。青色低于 A，橙色高于 A。越低越好，无法判断部件是否真实。',17)
 label(24,126,'物体',18,true);label(178,126,'种子',18,true)
 const labs=['A  无引导','B  原始固定','C  校正固定','D  自适应','F  翻转检查']
 labs.forEach((t,i)=>label(328+i*159,126,t,18,true,'#15344b','middle'))
 values.forEach(([k,s,...vals],j)=>{
  const y=145+j*40
  label(24,y+25,names[k],17);label(178,y+25,s)
  vals.forEach((v,i)=>{
   let x=328+i*159
   svg.push('<rect x="'+(x-76)+'" y="'+y+'" rx="4" width="152" height="36" fill="'+(!i||+v===+vals[0]?'#e6edf2':+v<+vals[0]?'#cdebe4':'#ffdfc9')+'"/>')
   label(x,y+25,(100*v).toFixed(3),18,false,'#183446','middle')
  })
 })
 label(24,185+values.length*40,'每条前景射线须找到一个点，同时投影至其余五张前景轮廓内。容差 1 像素，按六视图等权平均。',16)
 svg.push('</svg>')
 cp.execFileSync('rsvg-convert',['-o',path.join(out,'scores.png')],{input:svg.join('')})
}
