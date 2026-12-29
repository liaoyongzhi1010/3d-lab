// Validate all local media and the browser navigation while offline.
const fs=require("node:fs"), path=require("node:path"),{chromium}=require("playwright");
const {pathToFileURL}=require("node:url");
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
   headless:true,args:['--disable-background-networking','--disable-extensions']});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1050},offline:true});
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));page.on('requestfailed',r=>errors.push(r.url()));
  await page.goto(pathToFileURL(path.join(__dirname,'index.html')).href);
  const report=await page.evaluate(async()=>{
    let visited=new Set(),links=new Set(),imgs=new Set();
    for(let img of document.images)await img.decode();
    for(let x=0;x<rows.length;x++){
       await $('plot').decode();visited.add($('plot').src);
       if(!$('plot').src.endsWith($('object').value+'-'+$('seed').selectedOptions[0].text.split(' ')[1]+'.jpg'))throw Error('seed');
       if(document.body.innerText.includes('NaN'))throw Error('metric');
       for(let l of document.links)links.add(l.getAttribute('href'));
       if(!$('parts').hidden)imgs.add($('parts').href);
       $('next').click();
    }
    for(let url of imgs){let img=new Image();img.src=url;await img.decode()}
    $('prev').click();$('zoom').click();$('zoom').click();
    const tag=rows[0].id;$('object').value=tag;$('object').dispatchEvent(new Event('change'));await $('plot').decode();
    return {boards:visited.size,local:imgs.size,objects:ids.length,links:[...links].filter(x=>!x.startsWith('#'))}
  });
  const missing=report.links.filter(f=>!fs.existsSync(path.join(__dirname,f)));
  console.log(report.boards,report.objects,report.local,missing,errors);
  if(report.boards!==38||report.objects!==26||report.local!==6||missing.length||errors.length)process.exitCode=1;
 }finally{await browser.close()}
})()
