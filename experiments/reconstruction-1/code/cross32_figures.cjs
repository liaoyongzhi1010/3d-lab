// Original PNG tiles from the 320x320 six-view grids and fixed-angle 400x400 mesh renders.
const fs=require('fs'),path=require('path'),cp=require('child_process')
const [root,out,...which]=process.argv.slice(2)
const names={X01:'木羊',X02:'侧视闹钟',X03:'小鸟摇铃',X04:'玩具火车',X05:'滚轮玩具',X06:'杯子',X07:'儿童家具组',X08:'发条狗'}
const codes=Object.keys(names),ink='#152f47',gray='#4c6478',teal='#007460',red='#be3347',blue='#175e9d'
let body='',defs=''
const file=(c,n)=>path.join(root,c,n)
const read=(c,n)=>JSON.parse(fs.readFileSync(file(c,n+'.json')))
const has=(c,n)=>fs.existsSync(file(c,n))
const rect=(x,y,w,h,fill)=>body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'"/>'
const txt=(x,y,v,size=21,color=ink,weight=550,anchor='start')=>body+='<text x="'+x+'" y="'+y+'" fill="'+color+'" font-family="PingFang SC,Hiragino Sans GB,Arial,sans-serif" font-size="'+size+'" font-weight="'+weight+'" text-anchor="'+anchor+'">'+v+'</text>'
const mid=(x,y,v,size=21,color=ink,w=550)=>txt(x,y,v,size,color,w,'middle')
const fmt=v=>v.toFixed(4)
function tile(c,n,i,x,y,w){
 let s=n.endsWith('-mesh')?400:n=='input'?640:320,cols=s==400?6:s==640?1:2,id=c.replaceAll('/','_')+'_'+n
 if(!defs.includes('id="'+id+'"'))defs+='<image id="'+id+'" width="'+s*cols+'" height="'+(cols==2?960:s)+'" xlink:href="data:image/png;base64,'+fs.readFileSync(file(c,n+'.png')).toString('base64')+'"/>'
 body+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" viewBox="'+[i%cols*s,Math.floor(i/cols)*s,s,s].join(' ')+'" overflow="hidden"><use xlink:href="#'+id+'"/></svg>'
}
function output(n,w,h){
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,n+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'"><rect width="100%" height="100%" fill="white"/><defs>'+defs+'</defs>'+body+'</svg>'})
 body='';defs=''
}
const score=(c,k)=>read(c,k+'-mesh').fscore
const rows=[['A','无引导 A'],['SI','高斯预测深度'],['B','原始深度 B'],['Hdepth','轮廓融合深度'],['H','轮廓融合 H'],['Gdepth','高斯辅助深度'],['G','高斯辅助 G'],['GT','扫描真值 GT']]
for(let c of which.filter(c=>names[c])){
 const v=read(c,'depth_iou')
 txt(23,50,c+'    /    '+names[c]+'     ·     输入、六视图与网格',34,ink,700)
 txt(1815,45,'Zero123++ v1.1    ·    种子 42    ·    36 步    ·    引导强度 0.5',21,gray,500,'end')
 mid(116,108,'原始输入')
 tile(c,'input',0,9,132,215)
 for(let j=0;j<6;j++)mid(522+202*j,108,'V'+(j+1),22)
 mid(1734,108,'同角度网格',21)
 const labels=['G 的额外对照','不改变生成图','仅在重建前约束前景']
 labels.forEach((v,i)=>mid(115,415+i*35,v,19,i?gray:ink))
 tile(c,'Gmask-mesh',1,12,515,204)
 mid(114,750,'G ＋ 掩码',22,teal)
 mid(114,790,'F   '+fmt(score(c,'Gmask')),21,teal)
 tile(c,'Gdirect-mesh',1,12,870,204)
 mid(114,1107,'直接提取 G',21)
 mid(114,1145,'F   '+fmt(read(c,'Gdirect').fscore),21)
 tile(c,'Hdirect-mesh',1,12,1225,204)
 mid(114,1462,'直接提取 H',21)
 mid(114,1500,'F   '+fmt(read(c,'Hdirect').fscore),21)
 rows.forEach(([tag,name],i)=>{
  let y=123+201*i,col=tag=='G'?teal:tag=='H'?blue:ink,depth=tag=='SI'||tag.endsWith('depth')
  rect(231,y,187,197,'#f0f5f9')
  mid(324,y+83,name,21,col,640)
  const value=depth?'IoU   '+fmt(v[tag.replace('depth','')].reduce((a,b)=>a+b)/6):tag=='GT'?'扫描模型':'F   '+fmt(score(c,tag))
  mid(324,y+124,value,20,col,500)
  for(let j=0;j<6;j++){let x=424+202*j;if(depth)rect(x,y,197,197,'#142131');tile(c,tag,j,x,y,197)}
  if(!depth)tile(c,tag+'-mesh',1,1636,y,197)
  else{
   rect(1636,y,197,197,'#142131');tile(c,'GTdepth',4,1636,y,197)
   rect(1636,y,197,28,'#344858');mid(1734,y+21,'GT 深度 V5',17,'white')
  }
 })
 txt(23,1766,'深度行的 IoU 比较六个机位的前景与扫描真值。F 为归一化表面的 F-score@0.02。右列为 FreeSplatter-O-2DGS 重建网格，末行为扫描模型。',20,gray,450)
 txt(23,1802,'H 和 G 使用首轮 A 的六视图以及输入轮廓。G 另加入单图高斯。左列给出掩码约束及直接提取体素表面两种对照。',20,gray,450)
 output(c,1850,1834)
}
if(which.includes('all')){
 const pairs=[['input','输入'],['A-mesh','无引导 A'],['B-mesh','原始高斯 B'],['H-mesh','轮廓融合 H'],['G-mesh','高斯辅助 G'],['Gmask-mesh','G ＋ 掩码'],['GT-mesh','GT 网格']]
 txt(21,46,'真实扫描物体    /    八个输入的重建对比',34,ink,700)
 txt(1648,42,'统一机位    ·    F-score@0.02 ↑',21,gray,500,'end')
 pairs.forEach(([n,k],j)=>mid(242+j*217,98,k,22))
 codes.forEach((c,i)=>{
  let y=117+i*242
  mid(70,y+85,c,24,ink,650);mid(70,y+124,names[c],18,gray,500)
  pairs.forEach(([tag,label],j)=>{
   const x=140+j*217
   tile(c,tag,j==0?0:1,x,y,203)
   if(j>0&&j<6){
    let f=read(c,tag).fscore,a=score(c,'A')
    mid(x+101,y+228,fmt(f),22,j==1?ink:f>a?teal:red,620)
   }
  })
 })
 txt(25,2089,'数值用颜色标出相对无引导的方向。绿色表示提高，红色表示降低。每个物体只有一个输入和一个随机种子。',21,gray)
 output('all',1665,2120)
}
// Red boxes correspond to one fixed set of scan points. A alone determines the patch.
function marked(c,t,k,x,y,w,b){
 tile(c,t,k-1,x,y,w)
 let f=w/320
 body+='<rect x="'+(x+f*b[0]-2)+'" y="'+(y+f*b[1]-2)+'" width="'+(f*(b[2]-b[0])+4)+'" height="'+(f*(b[3]-b[1])+4)+'" fill="none" stroke="white" stroke-width="5"/>'
 body+='<rect x="'+(x+f*b[0]-2)+'" y="'+(y+f*b[1]-2)+'" width="'+(f*(b[2]-b[0])+4)+'" height="'+(f*(b[3]-b[1])+4)+'" fill="none" stroke="#e2102f" stroke-width="3"/>'
}
if(which.includes('patch')){
 for(let c of codes){
  let p=read(c,'patch')
  txt(23,46,c+'   '+names[c]+'    /    共见点分歧',33,ink,700)
  txt(1380,43,'同一批扫描表面点    ·    '+p.n+' 个有向对应    ·    种子 42',21,gray,450,'end')
  const vs=[p.src,p.dst]
  mid(125,109,'输入图',22)
  tile(c,'input',0,10,130,225)
  ;[['无引导  A','A'],['轮廓融合  H','H'],['高斯辅助  G','G'],['扫描真值','GT']].forEach(([lbl,k],i)=>{
    let x=252+287*i
    mid(x+140,106,lbl,23,k=='G'?teal:ink,650)
    vs.forEach((idx,j)=>marked(c,k,idx,x,126+287*j,280,p['box'+(j+1)]))
    if(k!='GT'){
      mid(x+139,741,(100*p[k].xor/p.n).toFixed(1)+'%',29,k=='G'?teal:ink,650)
      mid(x+139,790,p[k].xor+' / '+p.n,20,gray,500)
      mid(x+139,841,(100*p[k].both/p.n).toFixed(1)+'%',23,ink)
    }else{
      mid(x+140,746,'参考位置',21,gray)
      mid(x+140,792,'不参与生成',21,gray)
    }
  })
  mid(122,391,'上排  V'+p.src,24)
  mid(122,443,'下排  V'+p.dst,24)
  mid(122,739,'框内分歧率 ↓',22)
  mid(122,788,'分歧数 / 总数',20,gray)
  mid(122,840,'双侧覆盖率 ↑',21)
  txt(26,907,'红框按无引导组分歧最密集的区域选定。上下两框对应同一批扫描表面点，所有方法固定该区域。',21,gray)
  txt(26,942,'若一个视角判为前景，另一个判为背景，记为分歧。框内比例只用于诊断，不能代表整个物体。',21,gray)
  output(c+'-patch',1400,973)
 }
}
if(which.includes('changes')){
 const W=1490,H=1000,k=['A','B','H','G']
 txt(26,48,'共见点前景分歧与最终网格精度',34,ink,700)
 txt(1452,45,'8 个扫描物体   ·   种子 42   ·   相同的 6 个目标机位',20,gray,450,'end')
 const xx=[255,386,517,648,845,980,1115,1250,1390]
 mid(460,110,'共见点前景分歧率 ↓',24)
 mid(1118,110,'网格 F-score@0.02 ↑',24)
 ;[...k,...k,'G＋掩码'].forEach((n,i)=>mid(xx[i],159,n,21,n=='G'?teal:ink,650))
 const rows=codes.map(c=>{
  let m=Object.fromEntries(read(c,'audit-ABGH').map(v=>[v.arm,v]))
  return [...k.map(t=>m[t].u2.conflict),...k.map(t=>m[t].fscore),score(c,'Gmask')]
 })
 rows.push(xx.map((_,col)=>rows.reduce((s,v)=>s+v[col],0)/8))
 rows.forEach((vals,i)=>{
  let y=180+i*74,c=codes[i]
  rect(20,y,1450,70,i===8?'#e6eef5':i%2?'white':'#f3f7fa')
  txt(32,y+43,i===8?'物体均值':c+' '+names[c],19,ink,600)
  vals.forEach((x,j)=>{
   let improved=j<4?x<vals[0]:x>vals[4]
   let color=j==0||j==4?ink:improved?teal:red
   mid(xx[j],y+44,j<4?(x*100).toFixed(2)+'%':fmt(x),21,color,j==3||j==7?700:500)
  })
 })
 txt(26,892,'A 无引导       B 原始高斯深度       H 无高斯的轮廓融合       G 高斯辅助融合       G＋掩码 仅在重建时改变透明度',21,ink)
 txt(26,935,'绿色表示优于 A，红色表示低于 A。分歧率基于扫描真值确定的共见点，点在两幅生成图中前景判断不同时计入分子。',20,gray,450)
 txt(26,972,'共见点分歧可受前景面积影响。等面积复核见实验说明和 size.csv。',20,gray,450)
 output('changes',W,H)
}
// Seed 42 uses the main directory. Other seeds share the same input and SI prediction.
if(which.includes('repeat')){
  txt(22,44,'复测    /    同一输入、三个扩散种子',33,ink,700)
  txt(1385,42,'无引导 A    ·    轮廓融合 H    ·    高斯辅助 G',21,gray,450,'end')
  ;['X08','X06'].forEach((c,i)=>{
    const x=24+i*702
    mid(x+325,107,c+'    '+names[c],26)
    ;['A','H','G'].forEach((k,j)=>mid(x+135+j*209,154,k,23,k=='G'?teal:ink,630))
    ;[42,123,2026].forEach((s,r)=>{
      const y=173+r*290
      let dir=s==42?c:'repeats/'+s+'/'+c
      let data=Object.fromEntries(read(dir,s==42?'audit-ABGH':'audit-AHG').map(t=>[t.arm,t]))
      txt(x+5,y+5,'种子 '+s,16,gray,500)
      ;['A','H','G'].forEach((k,j)=>{
         let a=x+35+j*209
         tile(dir,k+'-mesh',1,a,y+15,197)
         mid(a+98,y+239,'F   '+fmt(data[k].fscore),20,ink)
         mid(a+98,y+265,'分歧   '+(data[k].u2.conflict*100).toFixed(2)+'%',18,k=='G'?teal:gray)
      })
    })
  })
  txt(25,1089,'数据为整组六视图的共见点分歧率和最终网格 F-score@0.02。重建种子固定为 42。',20,ink)
  txt(25,1125,'两个样例根据首轮一正一反的网格变化选取。配对复测只考察对噪声的敏感性。',20,gray)
  output('repeat',1425,1155)
}
