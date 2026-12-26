const fs=require('fs'),cp=require('child_process')
process.chdir(__dirname)
function csv(file){
 const [columns,...rows]=fs.readFileSync(file+'.csv','utf8').trim().split(/\r?\n/).map(s=>s.split(','))
 return rows.map(row=>Object.fromEntries(row.map((v,i)=>[columns[i],Number(v)])))
}
const one=csv('cases'),avg=csv('mean')[0]
const black='#122f44',muted='#4e6575',ink='#08786e',warm='#b34818'
let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="670" viewBox="0 0 1440 670" font-family="Hiragino Sans GB, PingFang SC, sans-serif"><rect width="1440" height="670" fill="#fff"/>'
function label(x,y,s,sz=24,clr=black,b=0,anchor='start'){svg+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+clr+'" font-size="'+sz+'" font-weight="'+(b?700:400)+'">'+s+'</text>'}
function line(x,y,X,Y,color,dashed=false){svg+='<line x1="'+x+'" x2="'+X+'" y1="'+y+'" y2="'+Y+'" stroke="'+color+'" stroke-width="2" '+(dashed?'stroke-dasharray="6 6"':'')+'/>'}
label(50,58,'轮廓和表面深度需要不同的可靠性信号',38,black,1)
label(1390,55,'14 组物体  /  84 个视角',24,muted,0,'end')
label(50,104,'每个小圆点代表一个物体的六视角平均 AUC，菱形为全组均值。虚线 0.50 表示随机排序。',23,muted)
for(const j of [0,1]){
 const left=48+700*j,x0=left+160,x=k=>x0+680*(k-.30)
 label(left,169,j?'B   表面深度是否准确':'A   预测前景是否正确',30,black,1)
 label(left,207,j?'在双方共有前景，按相机深度误差中位数分组':'在 TGS 预测前景，按是否落在真值轮廓内分组',21,muted)
 for(let i=3;i<=9;i++){
   const p=x(i/10);line(p,234,p,511,i===5?'#647786':'#e4ebef',i===5)
   label(p,539,(i/10).toFixed(1),19,muted,0,'middle')
 }
 const rows=[['平均不透明度','alpha40',ink],['前景覆盖率','cover40',muted],['平均置信度','conf40',muted],['旧引导权重','gate40',warm]]
 rows.forEach(([title,suffix,col],k)=>{
   const key=(j?'z_':'')+'auc_'+suffix, y=267+69*k
   label(left,y+8,title,22,col,1)
   const xx=[]
   for(const a of one){
     const p=x(a[key])
     let u=[0,-10,10,-20,20,-30,30].find(u=>xx.every(([X,Y])=>Math.hypot(p-X,u-Y)>10))??0
     xx.push([p,u])
     svg+='<circle cx="'+p+'" cy="'+(y+u)+'" r="5" opacity="0.53" fill="'+col+'"/>'
   }
   svg+='<path transform="translate('+x(avg[key])+' '+y+')" d="M 0 -12 L 12 0 L 0 12 L -12 0 Z" fill="'+col+'" stroke="#ffffff" stroke-width="2"/>'
   label(left+659,y+9,avg[key].toFixed(3),24,col,1,'end')
 })
}
line(723,145,723,548,'#d5e1e7');line(48,569,1390,569,'#d5e1e7')
label(48,609,'4 种信号均在每视角 40 × 40 的网格上比较。平均置信度使用原始分数，旧引导权重还经过最大池化和均值池化。',21,muted)
label(48,645,'这项检查只衡量误差排序能力。它不能直接预测生成图像的一致性，也不评价 TGS 漏掉的物体区域。',21,muted)
fs.writeFileSync('reliability.svg',svg+'</svg>')
for(const fmt of ['png','pdf'])cp.execFileSync('rsvg-convert',['-f',fmt,'-o','reliability.'+fmt,'reliability.svg'])
