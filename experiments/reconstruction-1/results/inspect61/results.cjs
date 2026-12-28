// Draw directly from the recomputed aggregated records.
const fs=require('fs'),cp=require('child_process')
function read(key){
 let rows=fs.readFileSync('tables/'+key+'.csv','utf8').trim().split('\n'),header=rows.shift().split(',')
 return rows.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[header[i],v])))
}
const P=read('paired'),S=read('summary'),O=read('objects'),names=require('./labels.json')
const ink='#12314b',grey='#536d7e',teal='#007566',orange='#ba4828',border='#d6e2ec'
let svg=''
function start(w,h){svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'" font-family="Hiragino Sans GB, sans-serif"><rect width="100%" height="100%" fill="white"/>'}
function b(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function t(x,y,s,n=20,c=ink,wt=0,a='start'){svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+c+'" font-weight="'+(wt?700:400)+'" text-anchor="'+a+'">'+s+'</text>'}
function line(x,y,u,v,c=border,a=1){svg+='<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+a+'"/>'}
function dot(x,y,r,c){svg+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
function save(k){
 let f='paper/'+k+'.svg';fs.writeFileSync(f,svg+'</svg>\n')
 cp.execFileSync('rsvg-convert',['-o','figures/'+k+'.png',f])
 cp.execFileSync('rsvg-convert',['-z','2','-o','paper/'+k+'@2x.png',f])
}
const fmt=n=>(n>0?'+':'')+Number(n).toFixed(5)
const sets=[['real','实物合计','11 件'],['YCB','实拍照片','4 件'],['GSO','实物扫描','7 件'],['synthetic','合成诊断','3 件'],['development42','历史开发','42 件']]
const dims=[['met3r','MEt3R　·　视图间一致性'],['lpips','LPIPS　·　同机位保真度']]
start(1540,947)
t(30,51,'跨视图复核相对固定深度引导的变化',32,ink,1)
t(30,92,'点为平均差 K − F，横线为按物体配对重采样的 95% 区间。左侧为距离下降。胜、平、负按物体与种子的配对次数统计。',21,grey)
for(let [j,[metric,name]] of dims.entries()){
 let top=128+j*365
 t(30,top+24,name,24,ink,1)
 let pairs=P.filter(x=>x.method==='K'&&x.baseline==='F'&&x.metric===metric)
 let max=Math.ceil(Math.max(...pairs.flatMap(x=>[Math.abs(x.low),Math.abs(x.high)]))*1000)/1000||.001
 const pos=n=>996+Number(n)*276/max
 ;['分组','固定 F','复核 K','平均差','胜 / 平 / 负'].forEach((s,l)=>t([30,337,501,663,1500][l],top+67,s,18,grey,0,l?'end':'start'))
 for(let n of [-max,0,max]){t(pos(n),top+67,n.toFixed(3),16,grey,0,'middle');line(pos(n),top+76,pos(n),top+327,n===0?'#7092aa':border,n===0?2:1)}
 for(let [z,[group,label,num]] of sets.entries()){
    const y=top+110+z*50
    line(30,y+15,1500,y+15,'#e8eff3')
    const r=pairs.find(x=>x.group===group),color=r&&+r.delta<=0?teal:orange
    t(30,y,label,21,ink,z===0)
    if(!r){t(276,y,'无同机位真值',18,grey);continue}
    t(170,y,r.objects+' 件',17,grey)
    for(let a of ['F','K']){
      let v=S.find(q=>q.group===group&&q.arm===a&&q.metric===metric).value
      t(a==='F'?337:501,y,(+v).toFixed(5),21,ink,0,'end')
    }
    t(663,y,fmt(+r.delta),21,color,1,'end')
    line(pos(r.low),y-7,pos(r.high),y-7,color,3);for(let k of ['low','high'])line(pos(r[k]),y-14,pos(r[k]),y,color,2)
    dot(pos(r.delta),y-7,6,color)
    t(1500,y,[r.wins,r.ties,r.losses].join(' / '),21,ink,0,'end')
 }
}
t(30,890,'实物合计包括实拍照片和实物扫描。LPIPS 仅覆盖有真值的 7 件扫描。合成诊断与历史开发各自单列。',19,grey)
t(30,922,'每件复测物体先在 3 个种子上取平均，开发组每件仅取原始一组。不同分组有重叠，不可相加。',19,grey)
save('effect')
start(1530,1050)
t(30,54,'哪些物体在三个种子下都更一致？',32,ink,1)
t(30,96,'每个点表示一个种子的差值 K − F。实心菱形为该物体三次平均。颜色按差值方向标记。',21,grey)
const trials=read('pairs')
for(let [j,[m,label]] of dims.entries()){
 let origin=533+j*620
 let max=Math.ceil(Math.max(...trials.filter(x=>x[m+'_K']).map(x=>Math.abs(x[m+'_K']-x[m+'_F'])))*100)/100||.01
 const pos=n=>origin+Number(n)*206/max
 t(origin,147,label,23,ink,1,'middle')
 for(let n of [-max,0,max]){t(pos(n),185,n.toFixed(2),17,grey,0,'middle');line(pos(n),194,pos(n),949,n===0?'#7596ab':border,n===0?2:1)}
 t(origin+273,185,'胜次',17,grey,0,'middle')
 O.forEach((r,k)=>{
   const y=220+k*54
   if(j===0){
     t(30,y+5,names[r.id+'-42'][0].split('　')[0],20,ink)
     t(279,y+5,{GSO:'扫描',YCB:'实拍',synthetic:'合成'}[r.group],17,grey,0,'end')
     line(30,y+26,1495,y+26,'#e8edf1')
   }
   if(!r[m+'_K']){t(origin,y+6,'无 GT',16,grey,0,'middle');return}
   let a=trials.filter(x=>x.id===r.id).map(x=>x[m+'_K']-x[m+'_F'])
   let mean=a.reduce((x,y)=>x+y)/3
   const color=n=>n<-1e-7?teal:n>1e-7?orange:grey
   a.forEach((n,z)=>dot(pos(n),y-12+z*12,4.25,color(n)))
   const x=pos(mean)
   svg+='<path d="M '+x+' '+(y-8)+' l 8 8 -8 8 -8 -8 z" fill="'+color(mean)+'" stroke="white" stroke-width="1.3"/>'
   t(origin+273,y+7,a.filter(n=>n< -1e-7).length+'/3',19,ink,0,'middle')
 })
}
t(30,994,'绿色为跨视图复核更好，橙色为固定引导更好。胜次仅计严格改善。两项各自统计，不能用单个点判断部件是否正确。',19,grey)
t(30,1024,'三点从上到下按表中种子顺序排列。实物扫描来自 GSO，实拍来自 YCB。',18,grey)
save('objects')
