// Validate every gallery selection and link offline, with a minimal DOM for just the controls used.
const fs=require('fs'),vm=require('vm'),assert=require('assert')
const page=fs.readFileSync('index.html','utf8')
for(const m of page.matchAll(/href="([^"]+)"/g))assert(fs.existsSync(m[1]),m[1])
const el=()=>({children:[],opts:[],selectedIndex:0,add(o){this.opts.push(o)},appendChild(x){this.children.push(x)},classList:{toggle(){}},set value(t){this.selectedIndex=this.opts.findIndex(o=>o.value===t)},get value(){return this.opts[this.selectedIndex].value}})
const nodes=Object.fromEntries(Array.from(page.matchAll(/id="(\w+)"/g),m=>[m[1],el()]))
const doc={getElementById(t){return nodes[t]},createElement:el}
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],{document:doc,location:{hash:''},Option:function(t,v){this.value=v}})
assert(nodes.pick.opts.length===34 && nodes.pick.value==='spatula')
const seen=new Set()
for(let j=0;j<34;j++){
 const id=nodes.pick.value
 assert(nodes.photo.src==='figures/'+id+'.png')
 for(const f of [nodes.photo.src,nodes.raw.href,nodes.orig.href])assert(fs.existsSync(f),f)
 assert(!/undefined|NaN/.test(nodes.data.innerHTML))
 assert(nodes.data.innerHTML.includes('无 GT')===['plane','spatula','peg','rotor'].includes(id))
 assert(nodes.data.innerHTML.includes('纯分歧'))
 seen.add(id);nodes.next.onclick()
}
assert(seen.size===34 && nodes.pick.value==='spatula')
console.log('Verified 34 image sheets, raw outputs, score cards and links.')
