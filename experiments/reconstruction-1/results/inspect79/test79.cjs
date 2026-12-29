const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
(async()=>{
  const root=process.argv[2]||__dirname;
  const browser=await chromium.launch({executablePath:process.env.CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
  try {
    const page=await browser.newPage({offline:true,viewport:{width:1280,height:950}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('requestfailed',r=>errors.push(r.url()));
    await page.goto(pathToFileURL(path.join(root,'index.html')).href);
    for(const id of ['boat','s0','s1','s2','s3','s4','s5','all']){
      await page.locator('nav a[href="#'+id+'"]').click();
      await page.waitForFunction(id=>document.querySelector('nav .active').hash==='#'+id,id);
      const parts=page.locator('article:visible');
      assert.equal(await parts.count(),id==='all'?7:1);
      if(id!=='all'){
        const img=parts.locator('img');
        await img.scrollIntoViewIfNeeded();await img.evaluate(n=>n.decode());
      }
    }
    assert.equal(await page.locator('tr.sel').count(),6);
    assert.equal(await page.locator('tbody tr').count(),16);
    for(const link of await page.locator('a:not(nav a)').evaluateAll(nodes=>nodes.map(n=>n.getAttribute('href'))))
      assert(fs.statSync(path.resolve(root,link)).isFile());
    for(const width of [375,820,1390]){
      await page.setViewportSize({width,height:900});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1));
    }
    assert.deepEqual(errors,[]);
    console.log('7 panels, 16 trials, 6 highlights, 3 screen widths OK');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
