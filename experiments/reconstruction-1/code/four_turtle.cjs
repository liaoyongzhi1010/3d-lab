// Compose unmodified model outputs in a fixed camera grid.
const fs=require('node:fs'),cp=require('node:child_process'),path=require('node:path')
const root=process.argv[2]||'.', ink='#152d42',gray='#4d6073',green='#006b5b'
function verifyTurtle(version){
 const el=[],defs=[]
 function box(x,y,w,h,c,st='none',sw=0){el.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+st+'" stroke-width="'+sw+'"/>')}
 function txt(x,y,t,n,c=ink,b=true,mid=false){el.push('<text x="'+x+'" y="'+y+'" text-anchor="'+(mid?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, sans-serif" font-weight="'+(b?700:400)+'" font-size="'+n+'" fill="'+c+'">'+t+'</text>')}
 const ref=(key,w,h)=>defs.push('<image id="'+key+'" width="'+w+'" height="'+h+'" xlink:href="data:image/jpeg;base64,'+fs.readFileSync(path.join(root,(version===4?'av':'rv')+'2-'+key+'.jpg')).toString('base64')+'"/>')
 function tile(id,x,y,w,h,q){el.push('<svg x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" overflow="hidden" viewBox="'+q.join(' ')+'"><use xlink:href="#'+id+'"/></svg>')}
 const W=1368,H=1120
 const seeds=[42,123,2026]
 seeds.forEach(s=>ref(s,1512,1080))
 box(0,0,W,H,'#f4f6fa')
 txt(23,48,'玩具龟车  /  黄色拖环的跨视图检查',35)
 txt(23,87,'红框为相同机位的固定裁剪。种子 42 的 V5 画出额外的黄色碎片，三维融合后仍在。',22,gray,false)
 const columns=[[42,3,'V3'],[42,5,'V5'],[42,6,'V6'],[123,5,'V5'],[2026,5,'V5']]
 for(const [t,[s,k,label]] of columns.entries())txt(311+t*232,138,label+'   ·   '+s,21,ink,true,true)
 const names=['无引导','独立深度',version===4?'统一三维 ④':'统一三维 ③','真实深度','扫描真值']
 for(let j=0;j<5;j++){
    const y=157+j*171
    box(12,y-2,W-24,167,j===2?'#dcf3ec':'white')
    txt(25,y+92,names[j],23,j===2?green:ink)
    for(const [t,[s,k]] of columns.entries()){
      const x=204+t*232
      tile(s,x,y,213,162,[216*k,j*216+30,213,162])
      const q=k===5?[x+60,y+94,80,54]:k===3?[x+134,y+48,63,54]:[x+13,y+45,64,54]
      box(...q,'none','white',4)
      box(...q,'none','#e11330',2)
    }
 }
 txt(24,1055,'无引导组在另外两个种子中没有同样明显的多余碎片。此例不能算作稳定复现或成功修复。',22,ink)
 txt(24,1093,'Zero123++ v1.1   ·   36 步   ·   第四行为真实深度引导的生成图   ·   Google Scanned Objects  /  CC BY 4.0',18,gray,false)
 cp.execFileSync('rsvg-convert',['-o',path.join(root,version===4?'turtle4.png':'turtle.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'"><defs>'+defs.join('')+'</defs>'+el.join('')+'</svg>',env:{...process.env,XDG_CACHE_HOME:process.env.TMPDIR||'/tmp'}})
}
verifyTurtle(3)
verifyTurtle(4)
