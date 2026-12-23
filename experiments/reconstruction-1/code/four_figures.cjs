// Compose unmodified model outputs in a fixed camera grid.
const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path')
const root=process.argv[2]||'.', ink='#152d42',gray='#4d6073',green='#006b5b'
const labels=['无引导','独立深度','统一三维','真实深度','扫描真值']
const names=['杯子','螺旋桨飞机','玩具龟车','卧室模型']
function draw(i,s,pre){
 const el=[],defs=[]
 function box(x,y,w,h,c,st='none',sw=0){el.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+st+'" stroke-width="'+sw+'"/>')}
 function txt(x,y,t,n,c=ink,b=true,mid=false){el.push('<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, sans-serif" font-weight="'+(b?700:400)+'" font-size="'+n+'" fill="'+c+'">'+t+'</text>')}
 const ref=(key,w,h)=>defs.push('<image id="'+key+'" width="'+w+'" height="'+h+'" xlink:href="data:image/jpeg;base64,'+fs.readFileSync(path.join(root,pre+key+i+'-'+s+'.jpg')).toString('base64')+'"/>')
 function tile(id,x,y,w,h,q){el.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" overflow="hidden" viewBox="'+q.join(' ')+'"><use xlink:href="#'+id+'"/></svg>')}
 const withMesh=fs.existsSync(path.join(root,pre+'m'+i+'-'+s+'.jpg'))
 const W=withMesh?1842:1634,H=1290
 ref('v',1512,1080)
 if(withMesh)ref('m',1800,720)
 box(0,0,W,H,'#f5f7fa')
 txt(21,45,names[i]+'   /   '+(pre==='a'?'第四版 · 输入轮廓约束':pre==='r'?'第三版 · 遮挡检查与深度融合':pre?'第二版 · 三维表面融合':'第一版 · 三维体素融合'),35)

 txt(W-534,42,'Zero123++ v1.1     /     36 步     /     seed '+s,23,gray)
 txt(21,86,'每列使用相同机位。前四行是模型生成的图像，最下方是扫描模型直接渲染的参考图。',22,gray,false)
 const h=210,top=156,left=361
 txt(22,135,'条件',21);txt(232,135,'输入 / 深度',20,gray,true,true)
 ;['30°, +30°','90°, −20°','150°, +30°','210°, −20°','270°, +30°','330°, −20°'].forEach((t,k)=>txt(left+k*h+103,135,'V'+(k+1)+'  '+t,19,ink,true,true))
 if(withMesh)txt(left+6*h+103,135,'网格',22,ink,true,true)
 for(let j=0;j<5;j++){
   const y=top+j*h
   box(12,y-3,W-25,h-1,j===2?'#dcf3ec':'#ffffff')
   box(13,y-2,5,h-3,j===2?green:'#d2dce2')
   txt(29,y+95,labels[j],23,j===2?green:ink)
   txt(29,y+129,['原始基线','逐图估计','融合再投影','诊断组','仅评测'][j],18,gray,false)
   if(j<4)tile('v',141,y,205,205,[0,216*j,213,213])
   for(let k=0;k<6;k++)tile('v',left+k*h,y,206,206,[216*(k+1),j*216,213,213])
   if(withMesh)tile('m',left+6*h,y,206,206,[360*j,360,360,360])
 }
 txt(22,1254,'同一输入与种子    ·    深度强度 0.5    ·    独立深度和统一三维使用同一批估计值    ·    Google Scanned Objects  /  CC BY 4.0',21,gray,false)
 let name=pre+'case-'+i+'-'+s+(withMesh?'-mesh':'')
 cp.execFileSync('rsvg-convert',['-o',path.join(root,name+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+defs.join('')+'</defs>'+el.join('')+'</svg>',env:{...process.env,XDG_CACHE_HOME:process.env.TMPDIR||'/tmp'}})
}
for(const pre of ['', 's', 'r', 'a'])for(const i of [0,1,2,3])for(const s of [42,123,2026])if(fs.existsSync(path.join(root,pre+'v'+i+'-'+s+'.jpg'))&&(!process.argv[3]||process.argv[3]===pre+i+'-'+s))draw(i,s,pre)
