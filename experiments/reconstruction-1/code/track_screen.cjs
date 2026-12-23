// Render measurements on the raw 320 px crops. No edits inside image pixels.
const fs=require('fs'),cp=require('child_process'),path=require('path')
const [dir,out]=process.argv.slice(2)
const navy='#112d46',muted='#485f74',green='#006652',red='#ff2438'
const w=1480,h=785
function plate(o) {
 let body=''
 const key=o.seed?o.i+'-'+o.seed:o.i
 const name='check-'+o.i+'-'+(o.seed||42)
 const pic=fs.readFileSync(path.join(dir,name+'.jpg')).toString('base64')
 const rect=(x,y,a,b,c,edge='none',th=0)=>body+='<rect x="'+x+'" y="'+y+'" width="'+a+'" height="'+b+'" fill="'+c+'" stroke="'+edge+'" stroke-width="'+th+'"/>'
 const txt=(x,y,t,s=22,c=navy,mid=false,b=true)=>body+='<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-size="'+s+'" font-weight="'+(b?700:400)+'" font-family="Hiragino Sans GB, PingFang SC, sans-serif" fill="'+c+'">'+t+'</text>'
 function crop(col,row,x,y,W,H,[u,v,a,b],marks=[]){
   const k=Math.min(W/a,H/b), ox=x+.5*(W-a*k),oy=y+.5*(H-b*k)
   body+='<svg x="'+x+'" y="'+y+'" width="'+W+'" height="'+H+'" viewBox="'+[col*320+u,row*320+v,a,b].join(' ')+'" overflow="hidden"><svg x="'+(320*col)+'" y="'+(320*row)+'" width="320" height="320" overflow="hidden"><use x="'+(-320*col)+'" y="'+(-320*row)+'" xlink:href="#raw"/></svg></svg>'
   for(let [m,n,r,t] of marks){
     rect(ox+(m-u)*k,oy+(n-v)*k,r*k,t*k,'none',red,3.5)
   }
 }
 function save(filename,width,height){
   const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+width+'" height="'+height+'"><defs><image id="raw" width="2240" height="640" xlink:href="data:image/jpeg;base64,'+pic+'"/></defs>'+body+'</svg>'
   cp.execFileSync('rsvg-convert',['-o',path.join(out,filename+'.png')],{input:svg})
 }
 rect(0,0,w,h,'#f6f8fb')
 txt(26,48,o.title,34)
 txt(1180,46,(o.i==='S10'?'合成  ':'样本  #')+o.i+'    /    Seed  '+(o.seed||42),22,muted)
 txt(26,88,o.note,23,muted,false,false)
 txt(162,136,'输入图',24,navy,true)
 crop(0,0,24,155,274,274,[0,0,320,320])
 txt(26,485,'上排   Zero123++',24)
 txt(26,520,'无引导生成',22,muted,false,false)
 txt(26,603,'下排   参考渲染',24,green)
 txt(26,638,'同一物体的三维模型',22,muted,false,false)
 for(let [j,v] of o.cols.entries()){
   const x=315+384*j
   txt(x+188,136,'V'+v+'    '+[0,30,90,150,210,270,330][v]+'°',24,navy,true)
   for(let row of [0,1]){
     const y=152+row*277
     rect(x,y,376,220,'#7f7f7f')
     crop(v,row,x,y,376,220,o.crop[j],o.marks[row][j])
     txt(x+188,y+253,o.labels[row][j],23,row?green:navy,true)
   }
 }
 rect(24,707,1430,1,'#c7d5e0')
 txt(26,752,o.bottom,22,muted,false,false)
 if(!o.land||o.i===71)save(name,w,h)
 if(o.land){
   body=''
   const rows=JSON.parse(fs.readFileSync(path.join(dir,'measure.json')))[key]
   const nc=rows[0].pts.length, sw=312, W=212+sw*nc, H=824
   rect(0,0,W,H,'#f6f8fb')
   txt(22,45,o.land+'   /   同一点能否在其他视角找到？     Seed '+(o.seed||42),30)
   txt(22,83,'白点是手工标注，青色十字是用其余视角推算的位置。红框内按相同尺度放大。',21,muted,false,false)
   for(const [r,row] of rows.entries()){
      const y=141+r*310
      txt(20,y+49,r?'参考渲染':'Zero123++',23,r?green:navy)
      txt(20,y+88,'留一视角误差',19,muted,false,false)
      txt(20,y+122,row.rms.toFixed(1)+' px',27,r?green:navy)
      for(let j=0;j<nc;j++){
        const [v,u,t]=row.pts[j], [a,b]=row.pred[j]
        const x=196+sw*j, sx=x+53
        if(!r)txt(x+150,123,'V'+v,22,navy,true)
        crop(v,r,sx,y,192,192,[0,0,320,320],[[u-24,t-24,48,48]])
        const tx=x+16,ty=y+202
        crop(v,r,tx,ty,92,92,[u-24,t-24,48,48])
        const ox=tx+46,oy=ty+46,px=ox+(a-u)*92/48,py=oy+(b-t)*92/48
        body+='<circle cx="'+ox+'" cy="'+oy+'" r="4.5" fill="white" stroke="#111a23" stroke-width="1.8"/>'
        for(const [color,th] of [['#11374a',6],['#4fffff',3]])body+='<path d="M '+(px-8)+' '+py+' h 16 M '+px+' '+(py-8)+' v 16" stroke="'+color+'" stroke-width="'+th+'"/>'
        txt(x+123,ty+55,Math.hypot(a-u,b-t).toFixed(1)+' px',23,r?green:navy)
      }
   }
   txt(21,H-23,'每格原图 320 × 320。行首为各视角误差的均方根，可能受相机偏差和手工选点影响。',19,muted,false,false)
   save('point-'+key,W,H)
 }
 body=''
 rect(0,0,1760,642,'#f6f8fb')
 txt(18,40,o.title+'    /    完整六视图',28)
 for(let i=0;i<=6;i++){
   const x=16+i*248
   txt(x+121,81,i===0?'输入图':'V'+i,22,navy,true)
   for(let row of [0,1])crop(i,row,x,95+249*row,244,244,[0,0,320,320])
 }
 txt(18,622,'上排  Zero123++ v1.1 无引导     /     下排  三维模型参考渲染     /     种子 '+(o.seed||42)+'     ·     36 步',21,muted,false,false)
 save('full-'+o.i+'-'+(o.seed||42),1760,642)
}
plate({i:61,title:'环形底座   /   近侧可见的支脚数变化',note:'相机都从下方观察底座。沿底座近侧边缘，从左到右数红框里的短支脚。',cols:[2,4,6],
 crop:Array(3).fill([40,78,240,140]),
 marks:[[[93,128,163,219],[94,116,166,224],[101,170,229]].map(xs=>xs.map(x=>[x-10,158,20,36])),[[103,167,229],[102,167,229],[102,167,228]].map(xs=>xs.map(x=>[x-10,165,20,32]))],
 labels:[['近侧可见 4 个','近侧可见 4 个','近侧可见 3 个'],['近侧可见 3 个','近侧可见 3 个','近侧可见 3 个']],
 bottom:'三个视角观察的是不同侧面。可见数差异是复核线索，不能单凭近侧数量推断总数。中心孔在生成图中均被封闭。'})

plate({i:71,land:'红桩顶面中心',title:'敲桩玩具   /   木槌和支架的连接关系',note:'看红框内的木槌。V1 能看到圆柱形槌头，V3 的长杆与支架重合，V5 的长杆末端悬空。',cols:[1,3,5],
 crop:Array(3).fill([-45,50,410,240]),
 marks:[[[[79,148,161,110]],[[86,151,170,106]],[[126,186,62,93]]],[[[55,181,131,84]],[],[[209,128,54,117]]]],
 labels:[['右下有圆柱形槌头','长杆与支架重合','杆端露出，未见槌头'],['槌头和槌柄可见','木槌被部分遮挡','木槌与支架分离']],
 bottom:'视角改变会造成遮挡。孤立看杆端不足以确认槌头消失，另用红桩顶面中心检查位置是否一致。'})
plate({i:17,title:'兔形摇铃   /   橙色挂件出现孔洞',note:'V5 的橙色挂件中央能看到灰色背景。V1、V6 只见连续的橙色表面。',cols:[1,5,6],
 crop:Array(3).fill([12,120,278,163]),
 marks:[[[[77,196,105,55]],[[143,193,85,89]],[[93,197,112,61]]],[[[74,205,112,52]],[[151,184,84,94]],[[95,198,107,68]]]],
 labels:[['橙色表面连续','中间出现空隙','橙色表面连续'],['橙色挂件','中央无贯通空隙','橙色挂件']],
 bottom:'侧看时两条边可能重叠。保留为孔洞疑例，后续须检查遮挡关系。'})
plate({i:5,title:'木制小狗   /   后部多出一个圆形部件',note:'看 V2 的尾巴下方。两侧木轮之间多出一个浅色圆面，另外两个视角没有明确对应。',cols:[1,2,3],
 crop:Array(3).fill([-5,67,330,193]),
 marks:[[[[141,145,120,106]],[[111,99,75,92]],[[49,143,114,100]]],[[[139,159,123,99]],[[106,99,70,97]],[[60,147,94,95]]]],
 labels:[['两侧轮子','中间多出圆面','两侧轮子'],['左右轮可见','两轮之间是躯干','远侧轮被遮挡']],
 bottom:'圆面也可能属于躯干或被邻近部件遮住。作为多余部件候选，暂不判为第三个轮子。'})
plate({i:72,title:'配对板   /   三个俯视角都漏掉两组积木',note:'同一张侧面输入看不全后排。三个俯视角均生成两组积木，参考渲染均有四组。',cols:[1,3,5],
 crop:Array(3).fill([-42,54,404,236]),
 marks:[[[[72,96,177,109]],[[75,98,182,113]],[[99,93,102,135]]],[[[38,84,227,163]],[[52,84,235,158]],[[48,87,219,148]]]],
 labels:[['2 组','2 组','2 组'],['4 组','4 组','4 组']],
 bottom:'这是实物复原错误。单看组数，三个生成视角给出相同答案，不计作跨视图数量冲突。'})

plate({i:'S10',title:'三脚凳   /   凳底多出一条腿',note:'最清楚的是 V4。红框里生成出两条并排的蓝腿，参考图相同区域只有一条。',cols:[2,4,6],
 crop:Array(3).fill([-12,56,344,201]),
 marks:[[[[179,86,67,157]],[[129,73,64,177]],[[78,86,62,161]]],[[[179,86,67,157]],[[129,73,64,177]],[[78,86,62,161]]]],
 labels:[['右侧有两个脚端','中央有两条腿','左侧脚端重叠'],['右侧一条腿','中央一条腿','左侧一条腿']],
 bottom:'这组已有结果能说明三脚被补成四脚。多个角度都可见第四条腿，单独用它无法证明视角之间互相矛盾。'})
for(const seed of [undefined,123,2026])plate({i:10,seed,land:'玩具马的鼻端',title:'玩具马   /   鼻端的空间位置',note:'固定各视角的相机，用同一鼻端的空间重投影误差检查位置变化。',cols:[2,3,4],crop:Array(3).fill([0,8,320,292]),
 marks:[[[[239,85,66,70]],[[221,142,72,72]],[[67,27,65,62]]],[[[215,114,54,60]],[[203,143,58,62]],[[100,68,54,57]]]],
 labels:[['V2','V3','V4'],['V2','V3','V4']],bottom:'完整测量同时使用 V5。'})
for(const i of [39,74])plate({i,land:i===39?'恐龙尾尖':'蘑菇玩具的木槌头',title:i===39?'恐龙尾尖':'蘑菇玩具',note:'',cols:[1,3,5],crop:Array(3).fill([0,0,320,320]),marks:[[],[]],labels:[['','',''],['','','']],bottom:''})

function chart(){
 const ms=JSON.parse(fs.readFileSync(path.join(dir,'measure.json')))
 let body='<rect width="1180" height="604" fill="#f6f8fb"/>'
 function text(x,y,t,s=22,c=navy,b=false){body+='<text font-family="Hiragino Sans GB, PingFang SC, sans-serif" x="'+x+'" y="'+y+'" font-size="'+s+'" font-weight="'+(b?700:400)+'" fill="'+c+'">'+t+'</text>'}
 text(32,51,'同一部件的位置能否由其他视角预测？',34,navy,true)
 text(33,92,'每次留出一个视角，计算其余视角预测的位置与标注点之间的距离。',23,muted)
 for(const [j,c] of ['#315da2','#008069'].entries()){
   const x=35+240*j
   body+='<rect x="'+x+'" y="119" width="20" height="17" fill="'+c+'"/>'
   text(x+29,136,j?'扫描模型参考渲染':'Zero123++ 无引导',20)
 }
 text(890,137,'均方根误差（像素）',20)
 for(let v=0;v<=10;v+=2){
   const x=253+v*78
   body+='<path d="M '+x+' 182 v 335" stroke="#ccd5de"/>'
   text(x-6,174,String(v),18,muted)
 }
 for(let [k,i] of [10,71,39,74].entries()){
   const y=225+k*82
   text(34,y+5,['玩具马 · 鼻端','敲桩玩具 · 红桩顶','恐龙 · 尾尖','蘑菇玩具 · 木槌头'][k],21,navy,true)
   for(let r=0;r<2;r++){
     const t=ms[i][r].rms, col=r?'#008069':'#315da2'
     body+='<rect x="253" y="'+(y-24+r*26)+'" width="'+(78*t)+'" height="18" fill="'+col+'"/>'
     text(266+78*t,y-8+r*26,t.toFixed(2),20,col,true)
   }
 }
 text(34,566,'图示为人工挑选的四个局部标志点，每个物体只测一个点。结果受视角设定和人工标注影响。',20,muted)
 cp.execFileSync('rsvg-convert',['-o',path.join(out,'point-summary.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="604">'+body+'</svg>'})
}
chart()
