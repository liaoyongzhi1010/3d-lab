// Screen all six cameras; each image is a viewBox into the original grid.
const fs=require('fs'),cp=require('child_process'),index={}
const txt=(x,y,str)=>'<text x="'+x+'" y="'+y+'" font-size="12" font-family="sans-serif" fill="#19324a">'+str+'</text>'
function sheet(keys,name,arms,n,views){
 const w=113+views.length*n,h=25+arms.length*keys.length*n
 let b='<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="'+w+'" height="'+h+'"><rect width="100%" height="100%" fill="white"/>'
 let y=25,m=0
 views.forEach((v,j)=>b+=txt(110+j*n+n*.42,17,'V'+v))
 for(const key of keys)for(const a of arms){
    const pic=fs.readFileSync('cases/'+key+'/'+a+'.png').toString('base64')
    b+='<defs><image id="i'+m+'" width="640" height="960" xlink:href="data:image/png;base64,'+pic+'"/></defs>'
    b+=txt(6,y+n*.5,key+'  '+a)
    views.forEach((v,j)=>b+='<svg x="'+(110+j*n)+'" y="'+y+'" width="'+(n-2)+'" height="'+(n-2)+'" viewBox="'+[320*((v-1)%2),320*Math.floor((v-1)/2),320,320].join(' ')+'"><use xlink:href="#i'+m+'"/></svg>')
    m++;y+=n
 }
 cp.execFileSync('rsvg-convert',['--unlimited','-o','checks/'+name+'.png'],{input:b+'</svg>'})
}
fs.mkdirSync('checks',{recursive:true});const list=Object.keys(index)
if(process.argv.length>2)sheet(process.argv.slice(4),process.argv[3],process.argv[2].split(','),Number(process.env.CELL||146),[1,2,3,4,5,6])
else for(let j=0;j<list.length;j+=12)sheet(list.slice(j,j+12),'pool'+j,['A'],119,[1,2,3,4,5,6])
