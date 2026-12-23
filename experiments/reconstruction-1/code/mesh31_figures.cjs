// All panels crop raw image sheets. Only the labels and boxes are SVG annotations.
const fs=require('fs'),path=require('path'),cp=require('child_process')
const dir=process.argv[2],out=process.argv[3],ink='#122c43',gray='#445d71',red='#ed2439',teal='#026353'
const file=f=>path.join(dir,f)
const obj=c=>JSON.parse(fs.readFileSync(file(c+'.json'),'utf8'))
function figure(W,H){
  let body='',defs='',imgs={}
  const rect=(x,y,w,h,c,l='none',n=0)=>{body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+l+'" stroke-width="'+n+'"/>'}
  const text=(x,y,t,s=22,c=ink,b=true,mid=false)=>{body+='<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, sans-serif" font-size="'+s+'" font-weight="'+(b?700:400)+'" fill="'+c+'">'+t+'</text>'}
  const tile=(code,col,row,x,y,w,cut=false)=>{
    const id=code+(cut?'cuts':''), data=obj(code==='stress-input'?'stress':code)
    if(!imgs[id]){
      let encoded=fs.readFileSync(file(code+(cut?'-cuts.png':'.jpg'))).toString('base64')
      let cols=cut?4:(code[0]==='S'?7:6), size=code==='stress-input'?320:400
      defs+='<image id="'+id+'" width="'+size*cols+'" height="'+size*data.rows.length+'" xlink:href="data:image/'+(cut?'png':'jpeg')+';base64,'+encoded+'"/>'
      imgs[id]=1
    }
    const s=code==='stress-input'?320:400
    body+='<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+w+'" viewBox="'+[col*s,row*s,s,s].join(' ')+'" overflow="hidden"><use xlink:href="#'+id+'"/></svg>'
  }
  function finish(name){
    const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+defs+'</defs>'+body+'</svg>'
    cp.execFileSync('rsvg-convert',['-o',path.join(out,name+'.png')],{input:svg})
  }
  rect(0,0,W,H,'#fff')
  return {rect,text,tile,finish}
}
function stool(){
 const c='S10',d=obj(c),{rect,text,tile,finish}=figure(1430,993)
 text(30,54,'三脚凳如何被重建成四脚凳？',38)

 text(30,95,'同一输入，固定重建流程。红框标出凳底中央，最右列是实际网格的水平截面。',24,gray,false)
 const cols=[1,3,4,6],x=375,w=256
 ;['仰视图 V4','网格斜下视角','网格另一角度','截面  ·  高度 30%'].forEach((t,j)=>text(x+w*(j+.5),146,t,22,ink,true,true))
 text(160,147,'输入原图',23,ink,true,true)
 tile(c,0,0,35,172,248)
 text(30,476,'GT 模型有 3 条腿',25)
 text(30,525,'同一张输入图，',22,gray,false)
 text(30,560,'5 个生成种子中有 2 个',22,gray,false)
 text(30,595,'最终重建出了 4 条腿。',22,gray,false)
 text(30,689,'截面怎么读？',23)
 text(30,730,'从凳腿中间水平切开，',21,gray,false)
 text(30,764,'数有几个独立的轮廓。',21,gray,false)
 text(30,798,'四个高度下结果相同。',21,gray,false)
 for(let [k,tag] of ['truth','A42','oracle'].entries()){
    const r=d.rows.findIndex(t=>t.tag===tag),y=161+k*256,row=d.rows[r],col=k===1?red:teal
    text(334,y+74,['GT','无引导','对照'][k],22,col,true,true)
    text(334,y+108,['模型','42','GT 图'][k],19,gray,false,true)
    for(const [j,v] of cols.entries()){
      const a=x+j*w+10
      tile(c,v,r,a,y,238)
      if(j===0)rect(a+96,y+55,49,129,'none',red,3)
      if(j===3){
        for(const [cx,cy] of row.centers30)rect(a+cx*.595-16,y+cy*.595-16,32,32,'none',col,2.4)
        text(a+119,y+133,row.counts[1]+' 条',28,col,true,true)
      }
    }
 }
 rect(30,933,1360,1,'#d6e0e9')
 text(30,971,'上排是原始三维模型。中排用 Zero123++ 六视图重建，下排仅将其替换为 GT 渲染的六视图。后两排均用 FreeSplatter。',21,gray,false)
 finish('stool')
}
stool()

function supports(){
 const {rect,text,tile,finish}=figure(1570,1076)
 text(26,50,'生成图多画的一条腿，会进入最终网格吗？',34)
 text(26,92,'同一重建流程，分别输入无引导六视图和 GT 六视图。右侧小图为无引导重建网格的水平截面。',22,gray,false)
 const x0=182,dx=225
 ;['单图输入','对应 GT 视角','无引导生成','GT 网格','无引导重建','GT 图重建'].forEach((s,j)=>text(x0+dx*j+106,137,s,23,ink,true,true))
 for(let [i,c,name,v,num,box] of [[0,'S10','三脚凳',1,3,[153,95,97,211]],[1,'S36','三脚盆架',2,3,[84,133,228,203]],[2,'S11','五脚凳',1,5,[67,94,270,241]]]){
   const d=obj(c),y=151+(i*286)
   const rows=d.rows
   const verdict=rows[1].counts[1]
   text(21,y+31,name,26)
   text(21,y+65,'V'+(d.frames[v-1]+1)+'  ·  种子 42',18,gray,false)
   tile(c,6,1,20,y+81,139)
   text(22,y+255,num+' → '+verdict+' 条腿',23,red)
   for(const [j,[col,r]] of [[0,0],[v,0],[v,1],[3,0],[3,1],[3,2]].entries()){
      const xx=x0+dx*j
      tile(c,col,r,xx,y,214)
      if(j===1||j===2){
        const [a,b,w,h]=box.map(z=>z*214/400)
        rect(xx+a,y+b,w,h,'none',j===2?red:teal,3)
      }
      const s=[c,'V'+(d.frames[v-1]+1)+' 参考图','V'+(d.frames[v-1]+1)+' 生成图',num+' 条',verdict+' 条',rows[2].counts[1]+' 条'][j]
      text(xx+107,y+252,s,22,j===4?red:(j>=3?teal:gray),true,true)
   }
   rect(23,y+271,1514,1,'#dae1e9')
 }
 text(26,1048,'三个合成案例都在 20%、30%、40%、50% 四个相对高度检查。GT 图重建是诊断对照，不代表深度引导结果。',21,gray,false)
 finish('supports')
}
supports()
function real(){
 const {rect,text,tile,finish}=figure(1590,1110)
 text(28,52,'从实物扫描到网格   /   哪些结构在生成后丢失了？',34)
 text(28,95,'左侧输入由 Google Scanned Objects 的扫描模型渲染。中间两列对比同一视角，右侧三列使用同一观察方向。',22,gray,false)
 const x0=204,dx=225
 ;['输入','GT 视图','无引导生成','原始扫描网格','无引导重建','GT 图重建'].forEach((s,j)=>text(x0+dx*j+106,144,s,22,ink,true,true))
 const cases=[
   ['G72','形状配对板','4 组变 2 组',1,5,[[25,62,350,290],[35,105,330,205],[27,28,349,340],[101,32,198,341],[24,29,352,348]],'只保留两组','四组可辨，底板破损'],
   ['G61','环形底座','中心孔封闭',1,5,[[124,131,152,125],[124,131,152,125],[112,106,176,185],[112,106,176,185],[112,106,176,185]],'中心封闭','中心开孔，外形变形'],
   ['G71','敲桩玩具','木槌与底板',2,5,[[259,149,72,145],[129,210,112,135],[279,101,101,229],[110,174,149,194],[278,101,104,227]],'杆与板连成一体','木槌与底板分开']
 ]
 for(let [i,[c,n,t,v,m,boxes,bad,good]] of cases.entries()){
   const y=165+i*282,d=obj(c),view=d.frames[v-1]+1
   text(22,y+64,n,25)
   text(22,y+107,t,21,red)
   text(22,y+163,c+'   ·   V'+view,20,gray,false)
   for(let [j,[col,r]] of [[0,0],[v,0],[v,1],[m,0],[m,1],[m,2]].entries()){
     const xx=x0+dx*j
     tile(c,col,r,xx,y,214)
     if(j>0){
       let [a,b,w,h]=boxes[j-1].map(z=>z*214/400)
       rect(xx+a,y+b,w,h,'none',(j===2||j===4)?red:teal,3)
     }
     text(xx+107,y+247,['单张输入图','V'+view+' 参考图','V'+view+' 生成图','GT',bad,good][j],20,j===4?red:gray,false,true)
   }
   rect(26,y+266,1534,1,'#dae1e9')
 }
 text(26,1050,'后两列都采用 FreeSplatter-O-2DGS 和 48 视角融合。GT 图重建只替换输入的六张彩色图，仍然可能发生变形或破损。',21,gray,false)
 text(26,1086,'三个示例按可见的结构错误挑选。单图存在遮挡，视图共同猜错和视图之间的冲突要分别判断。',20,gray,false)
 finish('objects')
}
real()

function stress(){
 const {rect,text,tile,finish}=figure(1440,1268),d=obj('stress')
 text(26,47,'同一张三脚凳，哪些视角多出一条腿会影响重建？',32)
 text(26,88,'受控渲染实验。三条原腿的位置不动，只在指定机位渲染同一条额外的腿。各行使用相同的重建参数。',22,gray,false)
 const x0=240,dx=231
 ;['俯视 V3','仰视 V4','重建网格','高度 30%','高度 50%'].forEach((s,j)=>text(x0+dx*j+108,137,s,22,ink,true,true))
 for(let [i,r] of d.rows.entries()){
   const y=153+i*207,accent=(i===2||i===3)?red:ink
   text(25,y+44,['未添加','仅 V4','仅仰视图','仅俯视图','全部视角'][i],25,accent)
   text(25,y+81,['六图均为三腿','V4','V2、V4、V6','V1、V3、V5','六图均为四腿'][i],20,gray,false,false)
   text(25,y+143,['三条腿','未形成完整新腿','多出一截短腿','多出第四条腿','四条腿'][i],21,accent)
   for(let [j,col] of [2,3,2,4,5].entries()){
     const x=x0+dx*j+12
     tile(j<2?'stress-input':'stress',col,i,x,y,192)
     if(j===0&&r.views.includes(3))rect(x+51,y+90,36,51,'none',red,3)
     if(j===1&&r.views.includes(4))rect(x+72,y+40,36,110,'none',red,3)
     if(j===2&&i===2)rect(x+45,y+46,35,65,'none',red,3)
     if(j===2&&(i===3||i===4))rect(x+37,y+49,40,103,'none',red,3)
     if(j>2)text(x+96,y+106,r.counts[j===3?1:3]+' 个',20,accent,true,true)
   }
   rect(25,y+199,1380,1,'#e2e7ed')
 }
 text(25,1233,'第三行低处截面有 3 个轮廓，高处有 4 个。最后一行是四腿一致的对照。以上均为人为控制的输入，不代表模型自然发生频率。',20,gray,false)
 finish('controlled')
}
stress()
