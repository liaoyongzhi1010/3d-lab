// node test77.cjs after gallery77.py. Uses local Chromium and no HTTP requests.
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const full = name => path.join(__dirname, name);
const exists = name => fs.existsSync(full(name)) && fs.statSync(full(name)).isFile();
const names = fs.existsSync(full("plates")) ? fs.readdirSync(full("plates")).filter(x=>x.endsWith(".jpg")) : [];
const inputs = names.map(file=>{
  const tag=file.slice(0,-4), [id,seed]=tag.split("-");
  const bands={};
  for(const key of ["field","masks","alpha"]){
    const paths=["A","F"].map(arm=>"fields/"+tag+"/"+arm+"-"+key+".png");
    if(!paths.every(exists))continue;
    const gt="gt/"+id+"/"+(key==="field"?"novel.png":"mask.png");
    if(key!=="masks" && exists(gt))paths.push(gt);
    bands[key]=paths;
  }
  return {tag,id,seed,bands};
});
(async()=>{
  const browser=await chromium.launch({
    executablePath:process.env.CHROME||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless:true,args:["--disable-background-networking","--disable-extensions"]
  });
  try {
    const page=await browser.newPage({offline:true,viewport:{width:1440,height:1000}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("request",r=>{if(!r.url().startsWith("file:"))errors.push(r.url())});
    page.on("requestfailed",r=>errors.push(r.url()));
    await page.goto(pathToFileURL(full("index.html")).href);
    const result=await page.evaluate(async inputs=>{
      const $=id=>document.getElementById(id);
      const check=(value,why)=>{if(!value)throw new Error(why)};
      const links=[...document.querySelectorAll("footer a")].map(l=>l.getAttribute("href"));
      const tab=mode=>document.querySelector('[data-tab="'+mode+'"]');
      const selectValue=(id,value)=>{
        $(id).value=value;$(id).dispatchEvent(new Event("change"));
      };
      const viewed=new Set(), objects=new Set(), strips=new Set(),drills=new Set();
      const n=inputs.length;
      if(!n){
        check(!$("notice").hidden&&$("review").hidden,"No-pairs notice");
        return {links,plates:0};
      }
      check($("object").length===new Set(inputs.map(x=>x.id)).size,"Object count");
      const tags=new Map(inputs.map(row=>[row.tag,row]));
      for(let i=0;i<n;i++){
        const id=$("object").value, seed=$("seed").value,tag=id+"-"+seed;
        const row=tags.get(tag);
        check(row,"Wrong pair "+tag);
        check($("counter").textContent===(i+1)+" / "+n,"Index "+tag);
        check($("seed").length===inputs.filter(r=>r.id===id).length,"Seed count "+tag);
        check(tab("plate").getAttribute("aria-pressed")==="true","Plate tab "+tag);
        const img=$("plate");await img.decode();
        check(img.getAttribute("src")==="plates/"+tag+".jpg"&&$("open").href===img.src,"Plate path "+tag);
        check(img.naturalWidth>1920&&img.naturalHeight>1920,"Plate size "+tag);
        viewed.add(tag);objects.add(id);
        check($("scores").querySelectorAll("tbody tr").length>=2,"Missing generation scores "+tag);
        check(!/NaN|undefined|Infinity/.test($("scores").innerText),"Malformed scores "+tag);
        for(const key of ["field","masks","alpha"]){
          const paths=row.bands[key];
          check(tab(key).disabled===!paths,"Tab state "+tag+" "+key);
          if(!paths)continue;
          tab(key).click();
          check($("plate").hidden&&!$("strips").hidden&&!$("cameraLabel").hidden,"Strip visibility");
          check(tab(key).getAttribute("aria-pressed")==="true","Active tab "+key);
          check($("camera").length===7,"Camera choices");
          const images=[...$("strips").querySelectorAll("img")];
          check(images.length===paths.length,"Strip count "+key);
          await Promise.all(images.map(img=>img.decode()));
          images.forEach((img,index)=>{
            check(img.getAttribute("src")===paths[index],"Strip path "+tag+" "+key);
            check(img.naturalWidth===1920 && img.naturalHeight===320,"Strip size "+paths[index]);
            check(img.closest(".band").querySelector("a").href===img.src,"Original link "+tag);
            strips.add(paths[index]);
          });
          if(!drills.has(key)){
            for(const cam of [0,2,5]){
              selectValue("camera",String(cam));
              const strip=$("strips").querySelector("img");await strip.decode();
              const box=strip.getBoundingClientRect(), clip=strip.parentElement.getBoundingClientRect();
              check(Math.abs(box.width-6*clip.width)<1&&Math.abs(clip.left-box.left-clip.width*cam)<1,"Camera crop "+cam);
            }
            selectValue("camera","-1");drills.add(key);
          }
        }
        tab("plate").click();$("next").click();
      }
      check(viewed.size===n,"Duplicated or missing pair");
      if(n>1){
        const initial=$("plate").src;
        $("prev").click();check($("plate").src!==initial,"Previous");
        document.body.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight",bubbles:true}));
        check($("plate").src===initial,"Arrow navigation");
      }
      const last=inputs.at(-1);
      selectValue("object",last.id);selectValue("seed",last.seed);await $("plate").decode();
      check($("plate").getAttribute("src")==="plates/"+last.tag+".jpg","Choose by object and seed");
      $("zoom").click();
      check($("frame").classList.contains("full"),"Zoom");
      $("zoom").click();
      check(!$("frame").classList.contains("full"),"Fit width");
      return {plates:viewed.size,objects:objects.size,strips:strips.size,links};
    },inputs);
    for(const p of result.links)assert(exists(p),"Missing link "+p);
    for(const p of fs.readdirSync(__dirname).filter(f=>f.endsWith(".csv")))assert(result.links.includes(p),"Missing CSV "+p);
    for(const width of [740,360]){
      await page.setViewportSize({width,height:900});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),"Overflow at "+width);
    }
    for (const dir of ['transfer','side']){
      await page.goto(pathToFileURL(full(dir+'/index.html')).href);
      const members=await page.evaluate(async()=>{
        await Promise.all([...document.images].map(el=>el.decode()));
        return [document.querySelectorAll('section').length,document.images.length,[...document.querySelectorAll('a')].map(a=>a.getAttribute('href')).filter(s=>s && !s.startsWith('#'))]
      });
      assert.equal(members[0],6);assert.equal(members[1],6);
      for(const member of members[2])assert(exists(dir+'/'+member),member);
      await page.setViewportSize({width:360,height:840});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),dir+' overflow');
    }
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({...result,links:result.links.length,errors}));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
