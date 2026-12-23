// Compose unmodified model outputs in a fixed camera grid.
const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path')
const root=process.argv[2]||'.', ink='#152d42',gray='#4d6073',green='#006b5b'
const labels=['无引导','全局引导','保留约束','扫描真值']
const names=['平衡仙人掌','木制小狗','几何插柱板','捞网玩具','小鸡车','海岸救援艇','兔子车','粉笔盒','木偶家庭','玩具马']
function overview(){
 const el=[],defs=[]
 function box(x,y,w,h,c,st='none',sw=0){el.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+st+'" stroke-width="'+sw+'"/>')}
 function txt(x,y,t,n,c=ink,b=true,mid=false){el.push('<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, sans-serif" font-weight="'+(b?700:400)+'" font-size="'+n+'" fill="'+c+'">'+t+'</text>')}
 const ref=(key,w,h)=>defs.push('<image id="'+key+'" width="'+w+'" height="'+h+'" xlink:href="data:image/jpeg;base64,'+fs.readFileSync(path.join(root,key+'.jpg')).toString('base64')+'"/>')
 function tile(id,x,y,w,h,q){el.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" overflow="hidden" viewBox="'+q.join(' ')+'"><use xlink:href="#'+id+'"/></svg>')}
 const metrics={}
 for(const f of ['scores','joint']){
  const lines=fs.readFileSync(path.join(root,f+'.csv'),'utf8').trim().split('\n').slice(1)
  for(let line of lines){const r=line.split(',');metrics[r.slice(0,3).join('/')]=Number(r[11]).toFixed(3)}
 }
 const W=1930,H=1180
 box(0,0,W,H,'#f5f7fa')
 txt(28,56,'部件能否保留？   /   同一物体的双视角对照',40)
 txt(29,99,'每组内的两张图分别来自同一对相机。红框固定在待检查部位，F 为整件物体重建网格的 F@0.02。',24,gray,false)
 txt(120,158,'输入原图',25,ink,true,true)
 ;['无引导','全局引导','输入保留','相邻支持','扫描参考'].forEach((n,r)=>txt(385+340*r,158,n,25,ink,true,true))
 const arms=['A','repairG','keepRays','jointRays']
 const tests=[
 [5,42,[2,4],[[72,100,178,149],[65,106,194,110]],'船身的轮廓更接近参考，船侧出现额外色块。'],
 [4,42,[5,2],[[50,140,230,123],[39,144,242,110]],'相邻支持让车轮附近出现额外轮片。'],
 [9,2026,[1,5],[[112,157,96,116],[128,110,154,121]],'V1 红框中的腿未完整恢复，整体网格得分仍有提高。']]
 tests.forEach(([i,s,views,regions,note],r)=>{
   const y=180+316*r,v='v'+i+'-'+s,j='j'+i+'-'+s
   ref(v,2240,1280);ref(j,2240,320)
   box(16,y-5,W-32,302,'white')
   box(16,y-5,6,302,'#13786d')
   txt(36,y+32,names[i]+'  ·  种子 '+s+'    /    V'+views[0]+' 与 V'+views[1]+'      '+note,23,ink)
   tile(v,42,y+48,162,162,[0,0,320,320])
   for(let a=0;a<5;a++){
     const xx=218+340*a
     for(let m=0;m<2;m++){
       const id=a===3?j:v,offset=a===4?3:a===3?0:a
       const u=xx+167*m
       tile(id,u,y+48,164,164,[320*views[m],320*offset,320,320])
       const [x0,y0,w,h]=regions[m],q=[u+x0*164/320,y+48+y0*164/320,w*164/320,h*164/320]
       box(...q,'none','white',3);box(...q,'none','#db1635',1.9)
       txt(u+82,y+241,'V'+views[m],19,gray,false,true)
     }
     txt(xx+165,y+277,a===4?'直接渲染':'F   '+metrics[[i,s,arms[a]].join('/')],22,a===3?green:ink,true,true)
   }
 })
 txt(27,1161,'Zero123++ v1.1   /   RTX A6000   /   Google Scanned Objects · CC BY 4.0    ·    三组为事后选取的定性案例，非总体修复率。',21,gray,false)
 cp.execFileSync('rsvg-convert',['-o',path.join(root,'plate.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+defs.join('')+'</defs>'+el.join('')+'</svg>',env:{...process.env,XDG_CACHE_HOME:process.env.TMPDIR||'/tmp'}})
}

overview()
