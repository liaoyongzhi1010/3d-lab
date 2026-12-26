const fs=require('fs'),cp=require('child_process')
function csv(name){
 let [h,...data]=fs.readFileSync('tables/'+name+'.csv','utf8').trim().split(/\r?\n/).map(x=>x.split(','))
 return data.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])))
}
const cases=csv('cases'),a=csv('delta').filter(r=>r.group==='primary')
const file=fs.existsSync('../final42/review.json')?'../final42/review.json':'../02-共享三维引导-六视图对照/review.json'
const rev=JSON.parse(fs.readFileSync(file,'utf8'))
let ids=a.filter(x=>x.change==='F->Q').sort((u,v)=>u.met3r-v.met3r).map(x=>x.id)
if(ids.length!==14)throw Error('incomplete pairs')
const navy='#16344d',dim='#52697d',up='#bb511e',down='#00756a'
let b=['<svg xmlns="http://www.w3.org/2000/svg" font-family="Hiragino Sans GB, PingFang SC, sans-serif" width="1440" height="926"><rect width="1440" height="926" fill="white"/>']
function text(x,y,msg,n=20,c=navy,bold=0,anchor='start'){b.push('<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="'+anchor+'" font-size="'+n+'" font-weight="'+(bold?700:400)+'">'+msg+'</text>')}
function rect(x,y,w,h,c){b.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="2" fill="'+c+'"/>')}
text(44,54,'轮廓保护与固定引导的逐例差值',36,navy,1)
text(44,95,'每格为轮廓保护减去同强度固定引导。绿色向左为改善，橙色向右为退步。各列的横轴范围不同。',21,dim)
const cols=[['B->D','met3r','MEt3R  ·  0.50'],['F->Q','met3r','MEt3R  ·  0.75'],['B->D','lpips','LPIPS  ·  0.50'],['F->Q','lpips','LPIPS  ·  0.75']]
rect(37,123,1367,51,'#edf3f7')
text(54,156,'物体与编号',21,navy,1)
ids.forEach((id,i)=>{const y=209+42*i;if(i%2)rect(37,y-29,1367,41,'#f5f8fa');text(56,y,id,18,dim);text(133,y,rev[id][0],19,navy,1)})
rect(37,772,1367,51,'#eaf1f5')
text(56,805,'14 组平均',20,navy,1)
cols.forEach(([cmp,key,label],i)=>{
 const origin=355+281*i
 const v=ids.map(id=>+a.find(r=>r.id===id&&r.change===cmp)[key])
 const scale=Math.max(...v.map(n=>Math.abs(n)))
 text(origin+50,156,label,20,navy,1,'middle')
 rect(origin,175,1,595,'#9bb2be')
 v.concat(v.reduce((u,z)=>u+z,0)/v.length).forEach((d,j)=>{
  const w=Math.max(.6,78*Math.abs(d)/scale),y=j===14?805:209+j*42,c=d<0?down:up
  rect(d<0?origin-w:origin,y-15,w,12,c)
  text(origin+187,y,(d>0?'+':'−')+Math.abs(d).toFixed(6),17,c,j===14,'end')
 })
 text(origin+43,865,v.filter(x=>x<0).length+' / 14 组改善',20,dim,1,'middle')
})
text(45,910,'按 0.75 下的 MEt3R 差值排序。均值按物体等权计算，未计入补充种子和三脚凳。',18,dim)
fs.writeFileSync('figures/effects.svg',b.join('')+'</svg>')
for(const fmt of ['png','pdf'])cp.execFileSync('rsvg-convert',['-f',fmt,'-o','figures/effects.'+fmt,'figures/effects.svg'])
