// Scientific figure compositor. Every tile references a fixed crop in an unaltered camera sheet.
const fs = require('node:fs'), path = require('node:path'), cp = require('node:child_process')
const root = process.argv[2] || '.'
const out = process.argv[3] || root
const ink='#182c40', jade='#006959', grey='#466078', red='#db1426'
const labels = ['30° / +30°','90° / −20°','150° / +30°','210° / −20°','270° / +30°','330° / −20°']
const pos = v => [((v-1)%2)*320,Math.floor((v-1)/2)*320]
function make(c){
const el=[], defs=[], add=x=>el.push(x), w=1640,h=1158
function box(x,y,a,b,fill='white',stroke='none',sw=0){
 add('<rect x="'+x+'" y="'+y+'" width="'+a+'" height="'+b+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>')
}
function text(x,y,s,n,color=ink,bold=false,center=false){
 add('<text x="'+x+'" y="'+y+'" text-anchor="'+(center?'middle':'start')+'" font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, sans-serif" font-size="'+n+'" fill="'+color+'" font-weight="'+(bold?700:400)+'">'+s+'</text>')
}
function resource(key, file, a=640,b=960) {
 const ext=file.endsWith('png')?'png':'jpeg'
 const src=fs.readFileSync(path.join(root,c.group,c.id+'-'+file))
 defs.push('<image id="'+key+'" width="'+a+'" height="'+b+'" xlink:href="data:image/'+ext+';base64,'+src.toString('base64')+'"/>')
}
function tile(id,x,y,a,b,frame){
 add('<svg x="'+x+'" y="'+y+'" width="'+a+'" height="'+b+'" viewBox="'+frame.join(' ')+'" overflow="hidden"><use xlink:href="#'+id+'"/></svg>')
}
function camera(v,roi=[0,0,320,320]) {
 const [x,y]=pos(v); return [x+roi[0],y+roi[1],roi[2],roi[3]]
}
box(0,0,w,h,'#f4f6f8')
text(28,45,c.title,35,ink,true)
text(1125,43,'Zero123++ v1.1     /     GSO     /     seed 42',22,grey,false,false)
text(29,87,c.line,25,grey)
box(25,105,1590,2,'#c8d2db')
const xs=[252,527,802,1077,1352], a=265
const titles=c.v.map(v=>'V'+v+'   '+labels[v-1]).concat(['V'+c.v[1]+' 局部放大','网格 · '+(c.top?'俯视':'斜视')])
titles.forEach((t,j)=>text(xs[j]+a/2,144,t,22,j===3?red:ink,true,true))
resource('input','input.jpg',320,320)
resource('guide','consensus-depth.png')
text(125,144,'单张输入',23,ink,true,true)
tile('input',26,162,200,200,[0,0,320,320])
text(125,481,'V'+c.v[1]+' 预测深度',21,ink,true,true)
tile('guide',43,488,165,165,camera(c.v[1]))

const rows=['A','consensus','GT']
const names=['无引导','深度引导','真值']
const subtitles=['Zero123++','二次生成','扫描模型']
rows.forEach((arm,r)=>{
 const y=162+298*r
 resource(arm,arm+'.jpg'); resource(arm+'m',arm+'-mesh.jpg',360,720)
 const t=y+(r===2?100:226), col=[ink,jade,grey][r]
 box(25,t-23,5,65,col)
 text(42,t+4,names[r],29,col,true)
 text(42,t+36,subtitles[r],20,grey)
 if(r===2){text(42,t+85,'仅用于评估',18,grey)}
 c.v.forEach((v,j)=>{
   const x=xs[j]
   tile(arm,x,y,a,a,camera(v))
   for (const rect of c.rois[j]) {
     const [u,z,p,q]=rect.map(n=>n*a/320)
     box(x+u,y+z,p,q,'none','#fff',5)
     box(x+u,y+z,p,q,'none',red,3.2)
   }
 })
 tile(arm,xs[3],y,a,a,camera(c.v[1],c.zoom)); box(xs[3]+1,y+1,a-2,a-2,'none',red,3)
 tile(arm+'m',xs[4],y,a,a,[0,c.top?0:360,360,360])
 if(r<2)box(24,y+281,1590,1,'#c8d2db')
})
box(24,1041,1591,2,'#c8d2db')
text(27,1083,c.note,25,ink,true)
text(27,1125,'同一输入、相机与种子   ·   6 视图联合估深   ·   FreeSplatter 统一重建   ·   红框位置跨行固定   ·   Google Scanned Objects  /  CC BY 4.0',20,grey)
const svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'"><defs>'+defs.join('')+'</defs>'+el.join('')+'</svg>'
cp.execFileSync('rsvg-convert',['-o',path.join(out,c.file+'.png')],{input:svg,env:{...process.env,XDG_CACHE_HOME:process.env.TMPDIR||'/tmp'}})
}
for(const c of JSON.parse(fs.readFileSync(path.join(__dirname,'repro_panels.json')))){
 if(!process.argv[4]||process.argv[4]===c.file) make(c)
}
