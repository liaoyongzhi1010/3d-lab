const cp=require('child_process'),fs=require('fs')
const keys=process.argv.slice(2),n=+(process.env.N||112),arms=(process.env.ARMS||'A,F,K,GT').split(','),w=n*arms.length*2+82
let svg='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+(28+n*keys.length)+'"><rect width="100%" height="100%" fill="white"/>'
function txt(x,y,s){svg+='<text x="'+x+'" y="'+y+'" font-size="13">'+s+'</text>'}
for(let [r,key] of keys.entries()){
 let [k,v1,v2]=key.split(':');let y=26+r*n;txt(1,y+n/2,k+' '+(v1||'2')+'/'+(v2||'5'))
 for(let [j,a] of arms.entries()){
  if(!r)txt(74+n*(2*j+1)-8,18,a)
  let id='u'+r+'_'+j,p=(process.env.ROOT||'cases')+'/'+k+'/'+a+'.png'
  if(!fs.existsSync(p))continue
  svg+='<defs><image id="'+id+'" width="640" height="960" xlink:href="data:image/png;base64,'+fs.readFileSync(p).toString('base64')+'"/></defs>'
  for(let [l,v] of [+v1||2,+v2||5].entries())svg+='<svg x="'+(80+(j*2+l)*n)+'" y="'+y+'" width="'+(n-2)+'" height="'+(n-2)+'" viewBox="'+[(v-1)%2*320,Math.floor((v-1)/2)*320,320,320].join(' ')+'"><use xlink:href="#'+id+'"/></svg>'
 }
}
cp.execFileSync('rsvg-convert',['--unlimited','-o','checks/items.png'],{input:svg+'</svg>'})
