const fs=require('fs'),cp=require('child_process'),path=require('path')
let root=process.argv[2]||'experiment-preview';const out=process.argv[3]||'experiments/reconstruction-1/results/story40/figures'
function draw(dest,title,sub,cols,rows,N=212){
 const left=149, W=left+N*cols.length+18,H=126+N*rows.length+17;
 let buf=[],ds=new Map()
 const rect=(x,y,w,h,b,stroke='none',s=0)=>buf.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+b+'" stroke="'+stroke+'" stroke-width="'+s+'"/>')
 const t=(x,y,msg,sz=19,bold=0,col='#18304b',anchor='start')=>buf.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+sz+'" font-weight="'+(bold?700:400)+'" fill="'+col+'">'+msg+'</text>')
 const pic=(file,x,y,v=-1,box,crop,points)=>{
 if(v===-2){
 const data=fs.readFileSync(path.join(root,file+'.jpg')).toString('base64')
 rect(x,y,N-4,N-4,'#eef2f5')
 buf.push('<image x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" preserveAspectRatio="xMidYMid meet" xlink:href="data:image/jpeg;base64,'+data+'"/>')
 return
 }
 const key=path.join(root,file+'.png')
 if(!ds.has(key))ds.set(key,{id:'im'+ds.size,raw:fs.readFileSync(key).toString('base64'),w:v>=20?1920:v>=10?960:640,h:v<0?640:v>=10?320:960})
 const id=ds.get(key).id
 let dim=v<0?640:320,ox=v<0?0:(v%2)*320,oy=v<0?0:Math.floor(v/2)*320
 if(v>=10){ox=(v-10)*320;oy=0}
 if(v>=20){ox=(v-20)*320;oy=0}
 if(crop){ox+=crop[0];oy+=crop[1];dim=crop[2]}
 rect(x,y,N-4,N-4,v<0?'#808080':'#192d40')
 buf.push('<svg x="'+x+'" y="'+y+'" width="'+(N-4)+'" height="'+(N-4)+'" viewBox="'+[ox,oy,dim,dim].join(' ')+'"><use xlink:href="#'+id+'"/></svg>')
 if(points) for (const [px,py,label] of points){
 const xx=x+(px-ox%320)*(N-4)/dim,yy=y+(py-oy%320)*(N-4)/dim
 buf.push('<circle cx="'+xx+'" cy="'+yy+'" r="8.3" fill="#15324e" stroke="white" stroke-width="1.15"/>')
 t(xx,yy+4.3,label,12.5,1,'white','middle')
 }
 if(box){const [a,b,c,d]=box.map((value,index)=>(value-(index===0?ox%320:index===1?oy%320:0))*(N-4)/dim);rect(x+a,y+b,c,d,'none','#fff',4);rect(x+a,y+b,c,d,'none','#f22c31',2.6)}
 }
 rect(0,0,W,H,'#f6f8fb');t(19,35,title,25,1); t(19,66,sub,16,0,'#465c76')
 cols.forEach((c,j)=>t(left+N*(j+.5),105,c,18,1,'#20405a','middle'))
 rows.forEach(([a,b,items],i)=>{let y=122+i*N;t(16,y+N*.47,a,18,1);t(16,y+N*.47+27,b,15,0,'#486278');items.forEach((v,j)=>pic(v[0],left+j*N,y,v[1],v[2],v[3],v[4]))})
 const defs=Array.from(ds.values()).map(m=>'<image id="'+m.id+'" width="'+m.w+'" height="'+m.h+'" xlink:href="data:image/png;base64,'+m.raw+'"/>').join('')
 cp.execFileSync('rsvg-convert',['--unlimited','-o',path.join(out,dest+'.png')],{input:'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+W+'" height="'+H+'" font-family="Hiragino Sans GB, sans-serif"><defs>'+defs+'</defs>'+buf.join('')+'</svg>'})
}




const real=[
['real37/raw/spatula',42,'锅铲','铲面分叉',1,3,[72,79,190,165],[26,89,266,168]],
['real37/raw/plane',42,'玩具机身','连接断开',1,2,[24,43,267,186],[28,33,259,193]],
['den39/raw/g09',42,'船鞋','鞋底折叠',2,3,[79,87,171,174],[38,91,233,143]]]
function focus(title,subtitle,dest,entries,k='B',n=218){
const rows=entries.map(([c,s,label,note,v,w,b1,b2])=>[label,'V'+v+' · V'+w+'  '+note,[[c+'/input',-1],...[...('A'+k)].flatMap(a=>[[c+'/'+a+s,v-1,b1],[c+'/'+a+s,w-1,b2]])]])
draw(dest,title,subtitle,['单张输入','A · 视角一','A · 视角二',k+' · 同视角一',k+' · 同视角二'],rows,n)
}
focus('实物输入  /  同一次生成的两个角度能否对应同一件物体？','前两列红框看原版 Zero123++，后两列看相同种子加入共享三维深度后的结果。真实照片无配准真值。','real-pairs',real)
const known=[
['story40/W117',42,'五柱靠背','柱间封闭',2,5,[68,72,194,88],[30,48,254,168]],
['story40/W118',42,'六柱靠背','立柱数量',2,5,[68,72,194,88],[30,48,254,168]],
['story40/W121',42,'五档梯子','背面封板',2,5,[50,28,222,259],[42,28,233,259]],
['story40/W123',42,'七档梯子','背面封板',2,5,[50,28,222,259],[42,28,233,259]]]
focus('同一处结构  /  从正反两个角度检查立柱与横档','红框依次为原版 V2、V5 和固定深度引导 V2、V5。可见性变化和整块封板需结合真值检查，不能只凭颜色判断。','known-pairs',known)
const sel=[['W116',42,1],['W118',42,2],['W118',123,2],['W118',2026,2]]
function cropPair(c,v){
 return c==='W116'&&v===1?[36,21,194]:v===2?[58,17,213]:[33,30,244]
}
const aa=sel.map(([c,s,v])=>[c,'种子 '+s+' · V'+v+'/5',['A','B','D','R'].flatMap(a=>[v,5].map(i=>['story40/'+c+'/'+(a==='R'?'REF':a+s),i-1,undefined,cropPair(c,i)]))])
draw('pair-check','关键机位局部  /  横梁下有几根分开的立柱？','两列为一组，按相同顺序比较。第一行看 V1 和 V5，其余看 V2 和 V5。即使两边数量相同，仍要对照真值。',['A · 角度一','A · V5','B · 角度一','B · V5','D · 角度一','D · V5','GT · 角度一','GT · V5'],aa,185)

const examples=[
['W116','四柱靠背',1,[45,37,155,152]],['W117','五柱靠背',2,[64,63,204,100]],['W118','六柱靠背',2,[64,63,204,100]]]
for(const [c,label,v,box1] of examples){
  const rows=[['A42','A 无引导'],['B42','B 固定深度'],['D42','D 自适应'],['REF','GT 真值']].map(([k,name])=>{
  const f='story40/'+c+'/'+k
  return [name,'V'+v+' 和 V5',[['story40/'+c+'/input',-1],[f,v-1,box1],[f,4,[30,48,254,168]],[f,v-1,undefined,cropPair(c,v)],[f,4,undefined,cropPair(c,5)]]]
  })
  draw('case-'+c,c+'   /   '+label+'   ·   从两个方向看同一排立柱','红框为同一结构，最右两列是原图对应区域的放大。每行的两个视角取自同一次六图生成，种子 42。',['单张输入','V'+v,'V5','V'+v+' · 局部','V5 · 局部'],rows,221)
}
const rows=examples.map(([c,label,v,bb])=>[label,'V'+v+' 和 V5',[['story40/'+c+'/input',-1],...['A42','B42','D42','REF'].flatMap(k=>[v,5].map(i=>['story40/'+c+'/'+k,i-1,undefined,cropPair(c,i)]))]])
draw('overview','同一排立柱，从两个视角能看到几根？','每两列是一组。四柱靠背在固定引导下两边都只剩三组，加上源图校正和自适应控制后，两个角度都可辨四根。',['单图输入','A · 无引导','A · V5','B · 固定','B · V5','D · 自适应','D · V5','GT · 真值','GT · V5'],rows,154)
const raw='real37/raw/',ycb='arch brick chain clamp drill hammer handle lock mug peg plane pot rotor shears spatula spray wing wrench'.split(' ')
const cn='弧形积木 积木 链条 夹钳 电钻 锤子 瓶子 挂锁 杯子 木板 玩具机身 水壶 螺旋桨 剪刀 锅铲 喷瓶 机翼 扳手'.split(' ')
for (const s of [42,123])for(let j=0;j<18;j+=3){
const group=ycb.slice(j,j+3)
const body=group.flatMap((c,index)=>['A','B'].map(m=>[cn[j+index]+' · '+m,c,[[raw+c+'/input',-1],...[0,1,2,3,4,5].map(i=>[raw+c+'/'+m+s,i])]]))
draw('ycb-'+s+'-'+(1+j/3),'YCB 实拍输入   /   '+group.map((c,i)=>cn[j+i]).join('、')+'    ·    种子 '+s,'每个物体上下两行依次为原版 Zero123++ 和固定深度引导。先横向检查可见结构，再纵向对照同一机位。无配准真值。',['输入','V1','V2','V3','V4','V5','V6'],body,175)
}
for (const [c,s,label,note,v,w,b1,b2] of real){
const rows=['raw','A'+s,'B'+s].map((k,j)=>[['单图预测深度','A 无引导','B 固定深度'][j],'种子 '+s,[[c+'/input',-1],...[1,2,3,4,5,6].map(i=>[c+'/'+k,i-1,j===0?undefined:i===v?b1:i===w?b2:undefined])]])
if(c.includes('g09'))rows.push(['GT 参考','扫描模型',[[c+'/input',-1],...[0,1,2,3,4,5].map(i=>[c+'/GT',i])]])
draw('detail-'+c.split('/').pop(),label+'    /    '+note+'    ·    检查 V'+v+' 和 V'+w,'A 和 B 使用同一参考图与随机种子。兼看其余四个角度，避免两张局部图掩盖新的问题。',['输入','V1','V2','V3','V4','V5','V6'],rows,188)
}
const t=['W98','T11']
for (let j=0;j<2;j++){
const c='tgs36/raw/'+t[j],rows=['A42','B42','GT'].map((k,i)=>[['A 无引导','B 固定深度','GT 真值'][i],'种子 42',[[c+'/input',-1],...[0,1,2,3,4,5].map(v=>[c+'/'+k,v])]])
draw('archive-'+t[j],j?'圆凳    /    遮挡会让支腿数量难以判断':'球头立柱    /    检查 V1 和 V5 的球头数','来自前期 TGS 对照。按机位横向比较，遮挡严重的角度不计入明确修复。',['输入','V1','V2','V3','V4','V5','V6'],rows,178)
}
