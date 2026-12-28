const fs=require('fs'),cp=require('child_process')
const names={X215:'玩具马',X230:'马克杯',spatula:'锅铲',peg:'九孔木板',X124:'小狗拖车',X112:'木桩玩具',g06:'烘焙器具',g07:'桌椅套装',g08:'木制拖车',plane:'玩具飞机',rotor:'螺旋桨',X082:'六柱椅背',X106:'球头立柱',N24:'五齿工具'}
const data=fs.readFileSync('primary.csv','utf8').trim().split('\n').slice(1).map(x=>x.split(','))
let files=[]
for(let [j,[i,title]] of Object.entries(names).entries()){
 let pairs=data.filter(r=>r[1]===i&&r[3]==='A'),h=pairs[0][0]==='YCB'?652:876
 let b=27,hr=h+90,W=1614,H=hr*3+164
 let s='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="white"/>'
 function t(x,y,str,z,col='#15344a',bold=true){s+='<text x="'+x+'" y="'+y+'" font-size="'+z+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+str+'</text>'}
 t(32,61,title+'   /   三个随机种子',38)
 t(1103,56,'无引导 → 共享深度    ·    '+(j+1)+' / 14',26,'#006c67')
 for(let [p,r] of pairs.entries()){
   let id=i+'-'+r[2],f=data.find(x=>x[1]===i&&x[2]===r[2]&&x[3]==='F'),y=91+hr*p
   let file=fs.readFileSync('paired/'+id+'.png')
   s+='<rect x="27" y="'+y+'" width="1560" height="3" fill="#aec7d3"/><image x="'+b+'" y="'+(y+12)+'" width="1560" height="'+h+'" xlink:href="data:image/png;base64,'+file.toString('base64')+'"/>'
   const z=y+h+51,fmt=(v,k)=>k===8?(100*Number(v)).toFixed(3)+'%':Number(v).toFixed(4),v=k=>fmt(r[k],k)+' → '+fmt(f[k],k)
   t(44,z,id,24,'#006a64')
   t(295,z,'轮廓不相容率   '+v(8),23,'#375469',false)
   t(788,z,'MEt3R   '+v(5),23,'#375469',false)
   t(1190,z,r[6]?'LPIPS   '+v(6):'无对应真值',23,'#375469',false)
 }
 t(34,H-31,'三项误差均越低越好。红框用于标出观察区域。保留全部种子及不改善的配对。',22,'#50667b',false)
 let path='checks/atlas'+j+'.pdf'
 cp.execFileSync('rsvg-convert',['--unlimited','-f','pdf','-o',path],{input:s+'</svg>'})
 files.push(path)
}
cp.execFileSync('pdfunite',[...files,'paired.pdf'])
