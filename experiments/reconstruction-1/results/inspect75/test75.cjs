// After gallery75.py, run "node test75.cjs" with Playwright on NODE_PATH.
// Checks the files that have actually been returned, including partial results.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

const full = name => path.join(__dirname,name);
const exists = name => fs.existsSync(full(name)) && fs.statSync(full(name)).isFile();
const pictures = dir => fs.existsSync(full(dir))
  ? fs.readdirSync(full(dir)).filter(f => f.endsWith(".jpg")).map(f => dir+"/"+f) : [];
const expected = {
  rgb:pictures("comparisons"), map:pictures("boards"),
  parts:["toys.jpg","parts.jpg","chair.png"].filter(exists), time:["trajectory.png"].filter(exists),
  coverage:["coverage.png"].filter(exists), effect:["effect.png"].filter(exists)
};
const resources = fs.readdirSync(__dirname).filter(f =>
  f.endsWith(".csv") || ["README.md","labels.md","protocol.md"].includes(f));

(async()=>{
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    headless:true, args:["--disable-background-networking","--disable-extensions"]
  });
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1050},offline:true});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("requestfailed",r=>errors.push(r.url()));
    page.on("request",r=>{if(!r.url().startsWith("file:")) errors.push("External request "+r.url())});
    await page.goto(pathToFileURL(full("index.html")).href);
    const report=await page.evaluate(async catalog=>{
      const check=(ok,msg)=>{if(!ok)throw Error(msg)};
      const el=id=>document.getElementById(id);
      const pages=[...document.querySelectorAll("[data-set]")];
      const groups=[...document.querySelectorAll("[data-group]")];
      const plot=el("plot"), choice=el("choice"), counts={}, visited=new Set();
      const localLinks=new Set();
      for (const link of document.links) {
        const href=link.getAttribute("href");
        if (href.startsWith("#")) check(el(href.slice(1)),"Missing anchor "+href);
        else if (link.id!=="open") localLinks.add(href);
      }
      if(plot.hasAttribute("src")) await plot.decode();
      for (const [key,files] of Object.entries(catalog)) {
        const tab=pages.find(b=>b.dataset.set===key);
        if (!files.length) {
          check(!tab || tab.disabled,"Unexpected enabled tab "+key);
          continue;
        }
        check(tab && !tab.disabled,"Missing tab "+key);
        tab.click();
        check(tab.getAttribute("aria-pressed")==="true" &&
          pages.filter(b=>b.getAttribute("aria-pressed")==="true").length===1,"Active tab "+key);
        check(choice.length===files.length,"Regenerate gallery for "+key+" before testing");
        check(el("caption").textContent.trim().length>0,"Missing caption "+key);
        const n=files.length;
        for (const ctrl of [choice,el("next"),el("prev")])
          check(ctrl.disabled===(n===1),"Wrong disabled state "+ctrl.id);
        const inspect=async index=>{
          await plot.decode();
          const src=plot.getAttribute("src");
          check(plot.naturalWidth>0 && plot.naturalHeight>0,"Empty image "+src);
          check(files.includes(src) && el("open").href===plot.src,"Wrong original "+src);
          check(choice.selectedIndex===index && choice.selectedOptions[0].text===plot.alt,"Choice "+src);
          check(el("count").textContent===(index+1)+" / "+n,"Picture counter "+src);
          check(!/NaN|undefined|Infinity/.test(el("scores").innerText),"Malformed score "+src);
          visited.add(src);
        };
        await inspect(0);
        for(let i=1;i<n;i++){el("next").click();await inspect(i)}
        if(n>1){
          el("next").click();await inspect(0);
          el("prev").click();await inspect(n-1);
          choice.selectedIndex=0;choice.dispatchEvent(new Event("change"));await inspect(0);
          document.body.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight",bubbles:true}));
          await inspect(1);
          document.body.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowLeft",bubbles:true}));
          await inspect(0);
        }
        el("zoom").click();
        check(el("frame").classList.contains("full") && el("zoom").getAttribute("aria-pressed")==="true","Zoom "+key);
        el("zoom").click();
        check(!el("frame").classList.contains("full"),"Fit width "+key);
        counts[key]=n;
      }
      for(const button of groups){
        button.click();
        const key=button.dataset.group, panel=el("stat-"+key);
        check(!panel.hidden && button.getAttribute("aria-pressed")==="true","Group "+key);
        check(groups.filter(g=>!el("stat-"+g.dataset.group).hidden).length===1,"Multiple open score groups");
        check(panel.querySelectorAll("tbody tr").length>0,"No rows for "+key);
        check(!/NaN|undefined|Infinity/.test(panel.innerText),"Malformed summary "+key);
      }
      return {counts,files:[...visited],links:[...localLinks],groups:groups.map(b=>b.dataset.group)};
    },expected);
    assert.deepEqual(report.files.sort(),Object.values(expected).flat().sort(),"Missing or duplicated image");
    for(const href of report.links) assert(exists(href),"Broken link "+href);
    for(const name of resources) assert(report.links.includes(name),"Missing data link "+name);
    if(exists("four-means.csv") || exists("four-deltas.csv"))
      assert(report.groups.includes("all"),"Missing aggregate scores");
    for (const width of [736,360]) {
      await page.setViewportSize({width,height:920});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),"Horizontal overflow at "+width);
    }
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({images:report.files.length,sets:report.counts,
      dataLinks:report.links.length,scoreGroups:report.groups,errors}));
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
