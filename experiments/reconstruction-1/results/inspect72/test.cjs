const {chromium}=require('playwright'),{pathToFileURL}=require('node:url'),path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",headless:true,args:['--disable-background-networking','--disable-extensions']});
 try{
 const p=await browser.newPage({viewport:{width:1380,height:996},offline:true}),errors=[];
 p.on('pageerror',e=>errors.push(e.message));p.on('requestfailed',r=>errors.push(r.url()));
 await p.goto(pathToFileURL(path.join(__dirname,'index.html')).href);
 const n=await p.evaluate(async()=>{
 let n=0;
 if(data.length!==26 || document.querySelectorAll('#items button').length!==26)throw Error('object rows');
 for(let i=0;i<26;i++){
 document.querySelectorAll('#items button')[i].click();
 for(let opt of $('mode').options){
 $('mode').value=opt.value;show();await $('pic').decode();if(!$('pic').naturalWidth||!$('info').textContent.includes(data[i].id)||document.body.innerText.includes('NaN'))throw Error('image or metric'); n++}}
 $('next').click();$('prev').click();$('zoom').click();$('zoom').click();return n
 });console.log(n,errors);if(n<26||errors.length)process.exitCode=1
 await p.goto(pathToFileURL(path.join(__dirname,'review.html')).href);
 const check=await p.evaluate(async()=>{
   for (const img of document.images) {img.loading='eager';await img.decode()}
   return {count:document.querySelectorAll('article').length,imgs:document.images.length,
           complete:document.body.innerText.includes('24/24') && !document.querySelector('table').innerText.includes('待评'),
           links:[...document.querySelectorAll('a')].map(a=>a.getAttribute('href')).filter(a=>!a.startsWith('#'))}
 });
 const missing=check.links.filter(a=>!require('node:fs').existsSync(path.join(__dirname,a)));
 console.log('RGB',check.count,check.imgs,check.complete,missing,errors);
 if(check.count!==6||check.imgs!==7||!check.complete||missing.length||errors.length)process.exitCode=1
 }finally{await browser.close()}
})()
