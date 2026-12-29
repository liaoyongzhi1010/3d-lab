// Offline-only test after plate78.py and gallery78.py, requires Playwright.
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const strict = process.argv.includes('--strict');
const root = path.resolve(process.argv.slice(2).find(f=>f!=='--strict') || __dirname);
const names = fs.readdirSync(path.join(root,'plates')).filter(n=>n.endsWith('.jpg'));
const paths = names.map(n=>'plates/'+n);
if(strict)assert.equal(paths.length,180);
(async()=>{
  const browser = await chromium.launch({
    executablePath:process.env.CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    headless:true,args:['--disable-background-networking','--disable-extensions','--no-first-run']
  });
  try{
    const page=await browser.newPage({offline:true,viewport:{width:1456,height:1120}});
    const errors=[];
    page.on('pageerror',error=>errors.push(error.message));
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
    page.on('requestfailed',r=>errors.push(r.url()));
    await page.goto(pathToFileURL(path.join(root,'index.html')).href);
    const quick = await page.locator('#keyLinks a').evaluateAll(ns=>ns.map(n=>n.getAttribute('href')));
    assert.deepEqual(quick,['selected.png','comparison.png','limits.png','overview.png','README.md'].filter(p=>fs.existsSync(path.join(root,p))));
    assert.equal(await page.evaluate(()=>data.models.length),3);
    if (strict)assert(await page.evaluate(()=>data.records.every(r=>r.scores.length===3&&r.scores.every(q=>q&&q.length===6))));
    const result=await page.evaluate(async paths=>{
      const el=id=>document.getElementById(id),all=s=>Array.from(document.querySelectorAll(s));
      const fire=(id,value)=>{el(id).value=value;el(id).dispatchEvent(new Event('change'))};
      const check=(p,s)=>{if(!p)throw new Error(s)};
      const links=all('footer a').map(a=>a.getAttribute('href'));
      const go=mode=>document.querySelector('[data-tab="'+mode+'"]').click();
      const pathsSeen=new Set(), groups=new Set(), drilled=new Set();
      const layout=data.layout;
      if(!paths.length){
        check(!el('empty').hidden&&el('viewer').hidden,'Empty page');
        return {plates:0,links};
      }
      for(const option of [...el('group').options]){
        const group=option.value;
        groups.add(group);fire('group',group);
        for(const obj of [...el('object').options]){
          fire('object',obj.value);
          for(const seed of [...el('seed').options]){
            fire('seed',seed.value);
            for(const button of all('[data-arm]')){
              const arm=button.dataset.arm,src='plates/'+group+'-'+obj.value+'-'+seed.value+'-'+arm+'.jpg';
              check(button.disabled===!paths.includes(src),'Availability '+src);
              if(button.disabled)continue;
              button.click();
              const img=el('plate');await img.decode();
              check(img.getAttribute('src')===src&&el('open').href===img.src,'Wrong figure '+src);
              check(img.naturalHeight===layout.height&&img.naturalWidth===layout.width,'Figure size '+src);
              check(!/NaN|Infinity|undefined/.test(el('score').textContent),'Invalid score '+src);
              const rec=data.records.find(r=>r.path===src);
              check(rec.scores.length===3,'Missing method '+src);
              const checkScores=cam=>{
                if(!rec.scores.every(Boolean)){
                  check(el('score').innerText.includes('待回传'),'Missing pending note');return;
                }
                const rows=all('#score tbody tr');
                check(rows.length===3,'Score rows');
                check(all('#score thead th').length===7,'Missing metric columns');
                rows.forEach((tr,k)=>rec.scores.forEach((s,j)=>{
                  const val=cam<0?s.reduce((t,r)=>t+r[k],0)/s.length:s[cam][k];
                  check(tr.cells[j+1].innerText===val.toFixed(k===2?2:5),'Wrong metric '+src);
                }));
                rows.forEach((tr,k)=>{
                  const [a,b,c]=rec.scores.map(s=>cam<0?s.reduce((t,r)=>t+r[k],0)/s.length:s[cam][k]);
                  [b-a,c-a,c-b].forEach((v,j)=>check(Number(tr.cells[4+j].innerText)===Number(v.toFixed(k===2?2:5)),'Wrong change '+src));
                });
              };
              checkScores(-1);
              pathsSeen.add(src);
              if(drilled.has(group+arm))continue;
              drilled.add(group+arm);
              for(const tab of ['v','n']){
                const isV=tab==='v';
                go(tab);
                check(el('plate').hidden&&!el('detail').hidden,'Detail tab');
                for(const i of [0,1,2,3,4,5]){
                  fire('camera',String(i));
                  const views=all('#grid img');
                  check(views.length===(isV?2:4),'Wrong row count');
                  check(el('viewTitle').textContent.includes((isV?'V':'N')+(i+1)),'Wrong camera');
                  await Promise.all([...views,el('ref').querySelector('img')].map(im=>im.decode()));
                  for(const [j,im] of views.entries()){
                    const box=im.getBoundingClientRect(),clip=im.parentElement.getBoundingClientRect();
                    const scale=clip.width/layout.tile;
                    check(im.getAttribute('src')===src,'Wrong crop source');
                    check(Math.abs(clip.width-clip.height)<.3,'Crop shape');
                    check(Math.abs(clip.left-box.left-layout.x[i]*scale)<.5,'Crop column');
                    check(Math.abs(clip.top-box.top-layout.y[(isV?0:2)+j]*scale)<.5,'Crop row');
                  }
                  if(!isV)checkScores(i);
                  else check(!el('score').querySelector('table'),'New-pose scores attached to generated cameras');
                }
              }
              go('all');
            }
          }
        }
      }
      check(pathsSeen.size===paths.length,'Unvisited figure');
      for(const group of groups){
        fire('group',group);
        const counter=el('position').textContent;
        el('next').click();
        if(!el('next').disabled)check(el('position').textContent!==counter,'Next');
        document.body.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowLeft',bubbles:true}));
        check(el('position').textContent===counter,'Left arrow');
      }
      el('zoom').click();check(el('frame').classList.contains('full'),'Zoom');
      el('zoom').click();check(!el('frame').classList.contains('full'),'Fit frame');
      return {plates:pathsSeen.size,groups:[...groups],drills:drilled.size,links};
    },paths);
    for(const p of result.links)assert(fs.statSync(path.join(root,p)).isFile(),p);
    if(paths.length)for(const width of [720,360]){
      await page.setViewportSize({width,height:900});
      for(const tab of ['v','n','all']){
        await page.locator('[data-tab="'+tab+'"]').click();
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Overflow '+width+' '+tab);
      }
    }
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({...result,links:result.links.length,errors}));
  }finally{
    await browser.close();
  }
})().catch(error=>{console.error(error);process.exitCode=1});
