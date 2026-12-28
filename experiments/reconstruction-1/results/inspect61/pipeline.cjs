// Show the exact tensors used by the pilot for six views and the control weights.
const fs=require('fs'),cp=require('child_process')
const id='X106',d='runs/'+id+'-42/',keys=['A','K']
const blue='#143650',teal='#006f67',grey='#4a667c'
const W=1550,H=1055
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB,sans-serif"><rect width="100%" height="100%" fill="white"/>'
function t(x,y,s,n=20,c=blue,b=0,anc='start'){svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" text-anchor="'+anc+'" font-weight="'+(b?700:400)+'" fill="'+c+'">'+s+'</text>'}
function rect(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function def(k,file){let raw=fs.readFileSync(file);svg+='<defs><image id="'+k+'" width="'+raw.readUInt32BE(16)+'" height="'+raw.readUInt32BE(20)+'" xlink:href="data:image/png;base64,'+raw.toString('base64')+'"/></defs>'}
function pic(k,v,x,y,n){
 rect(x,y,n,n,k==='D'?'#101e2b':'#808080')
 svg+='<svg x="'+x+'" y="'+y+'" width="'+n+'" height="'+n+'" viewBox="'+(v?[320*((v-1)%2),Math.floor((v-1)/2)*320,320,320].join(' '):'0 0 640 640')+'"><use xlink:href="#'+k+'"/></svg>'
}
function matrix(p){
 const b=fs.readFileSync(p),off=b[6]===1?10+b.readUInt16LE(8):12+b.readUInt32LE(8)
 if(b.length-off!==6*40*40*4)throw Error(p)
 return Array.from({length:9600},(_,i)=>b.readFloatLE(off+i*4))
}
def('src','data/'+id+'/input.png');def('D','data/'+id+'/raw.png')
for(const k of keys)def(k,d+k+'.png')
const m=matrix(d+'strength.npy')
pic('src',0,22,15,143)
t(191,52,'同一张输入图如何约束六个视角',32,blue,1)
t(1515,48,'球头立柱   /   种子 42',19,grey,0,'end')
t(191,91,'TGS 预测共享的三维高斯。对照无引导预览和六张深度图，检查哪些空隙在其他视角也有证据。',21,grey)
t(191,126,'只在这些区域减弱 Depth ControlNet 的残差。其他位置保持固定强度 0.75。',21,grey)
const xx=v=>319+(v-1)*202
for(let v=1;v<=6;v++)t(xx(v)+98,180,'V'+v,20,grey,1,'middle')
const specs=[['A','无引导预览','先生成一组六视图','从轮廓中提取空隙'],['D','共享深度','同一组高斯投影','六个目标机位'],['M','局部减弱量','根据投影复核','深色区域减弱得更多'],['K','最终六视图','同一种子重新采样','每步调节控制残差']]
specs.forEach(([k,title,sub,info],j)=>{
 const y=196+206*j
 rect(20,y+15,4,132,j===2||j===3?teal:'#adc4d0')
 t(40,y+40,'0'+(j+1),17,grey,1)
 t(40,y+78,title,26,j>=2?teal:blue,1)
 t(40,y+110,sub,19,grey);t(40,y+140,info,19,grey)
 if(j===2){for(let u=0;u<160;u++){let a=u/159;rect(40+u,y+154,1.1,9,'rgb('+[240-236*a,246-140*a,249-145*a].map(Math.round).join(',')+')')}t(39,y+184,'0',14,grey);t(201,y+184,'0.75',14,grey,0,'end')}
 for(let v=1;v<=6;v++){
   let x=xx(v)
   if(k!=='M')pic(k,v,x,y,197)
   else{
     rect(x,y,197,197,'#f0f6f9')
     for(let a=0;a<1600;a++){
        let g=1-m[(v-1)*1600+a]/.75
        if(g>0)rect(x+a%40*4.925,y+Math.floor(a/40)*4.925,5,5,'rgb('+[240-236*g,246-140*g,249-145*g].map(Math.round).join(',')+')')
     }
   }
 }
})
t(20,1040,'第三行展示实际使用的 40 × 40 控制矩阵中的减弱量，不代表真值误差。',17,grey)
fs.writeFileSync('paper/steps.svg',svg+'</svg>\n')
cp.execFileSync('rsvg-convert',['--unlimited','-o','figures/steps.png','paper/steps.svg'])
