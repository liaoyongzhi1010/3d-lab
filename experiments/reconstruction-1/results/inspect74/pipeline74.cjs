/**
 * Build the standalone vector schematic and print-resolution raster.
 * Run `node pipeline74.cjs F`, `node pipeline74.cjs G` or `node pipeline74.cjs U`.
 * Requires Node, rsvg-convert, a Chinese font, inspect69 and inspect72.
 * No model inference. The SVG embeds the original PNG files verbatim.
 */
'use strict';
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const {createHash}=require('node:crypto'),{execFileSync}=require('node:child_process');
const arm=process.argv[2];
assert(['F','G','U'].includes(arm),'Usage: node pipeline74.cjs F|G|U');
const cfg={F:'固定深度引导', G:'基础高斯校正', U:'视角自适应高斯校正'}[arm];
const root=process.env.CH3_PROJECT || path.dirname(__dirname);
const read=f=>fs.readFileSync(path.join(root,f)), json=f=>JSON.parse(read(f));
const digest=b=>createHash('sha256').update(b).digest('hex');
const base='inspect69/archive/inspect65/bases/H05/',runF='inspect69/archive/inspect65/runs/H05-42/';
const controls='inspect72/conditions/H05/',run=arm==='F'?runF:'inspect72/runs/H05-42/';
const f=json(runF+'F.json'),m=json(run+arm+'.json'),raw=read(base+'input.png');
const depth=read(arm==='F'?base+'raw.png':controls+arm+'.png'),output=read(run+arm+'.png');
assert.equal(f.input,digest(raw));
assert.equal(f.reference,digest(read(base+'reference.png')));
assert.equal(f.depth,digest(read(base+'raw.png')));
assert.equal(f.rgb,digest(read(runF+'F.png')));
assert.equal(f.delta,0);
assert.equal(m.arm,arm);assert.equal(m.reference,f.reference);assert.equal(m.rgb,digest(output));
assert.equal(m.depth,digest(depth));assert.equal(m.steps,36);assert.equal(m.seed,42);
assert.equal(m.scale??m.base,.75);
if(arm!=='F'){
  const c=json(controls+'meta.json');
  assert.equal(m.F_sha,f.rgb);assert.equal(m.depth,c[arm]);assert.equal(c.depth,f.depth);
}
const width=2500,height=1300, ink='#102f45',slate='#375369',mid='#607c8c',rule='#c4d6dd';
const white='#fff',teal='#006e66',greenbg='#edf8f5',greenline='#99c9be';
const blue='#22559c',bluebg='#eef5ff',blueline='#a9c7ea',copper='#a14516',copperbg='#fff6eb';
let body='',defs='';
function txt(x,y,s,size=30,c=ink,b=false,anchor='middle'){
  body+=`<text x="${x}" y="${y}" font-size="${size}" fill="${c}" text-anchor="${anchor}" font-weight="${b?700:400}">${s}</text>\n`;
}
function left(x,y,s,size,c,b){txt(x,y,s,size,c,b,'start')}
function box(x,y,w,h,fill=white,stroke='none',r=16,sw=2,dash='none'){
  body+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" stroke-dasharray="${dash}"/>\n`
}
function line(d,c=rule,w=2,dash='none',fill='none'){
  body+=`<path d="${d}" fill="${fill}" stroke="${c}" stroke-linecap="round" stroke-linejoin="round" stroke-width="${w}" stroke-dasharray="${dash}"/>\n`
}
function ell(cx,cy,rx,ry,rot,fill,stroke,opacity=1,sw=2) {
  body+=`<ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" transform="rotate(${rot} ${cx} ${cy})" fill="${fill}" fill-opacity="${opacity}" stroke="${stroke}" stroke-width="${sw}"/>\n`
}
function dot(x,y,r,c){ell(x,y,r,r,0,c,'none')}
function tip(x,y,angle,c){
  body+=`<path d="M0 0L-18 -9V9Z" transform="translate(${x} ${y}) rotate(${angle})" fill="${c}"/>\n`
}
function across(x,y,r,c=teal){line(`M${x} ${y}H${r-12}`,c,4);tip(r,y,0,c)}
function down(x,y,b,c){line(`M${x} ${y}V${b-12}`,c,4);tip(x,b,90,c)}
function asset(id,png,w,h){
  assert.equal(png.readUInt32BE(16),w);assert.equal(png.readUInt32BE(20),h);
  defs+=`<image id="${id}" width="${w}" height="${h}" xlink:href="data:image/png;base64,${png.toString('base64')}"/>\n`;
}
asset('source',raw,640,640);asset('depth',depth,640,960);asset('result',output,640,960);
function image(id,x,y,w){body+=`<use xlink:href="#${id}" transform="translate(${x} ${y}) scale(${w/640})"/>\n`}
function grid(id,x,back){
  const y=233,s=164;
  box(x,y,s*2,s*3,back,'none',0);image(id,x,y,s*2);
  line(`M${x+s} ${y}v${3*s} M${x} ${y+s}h${s*2} M${x} ${y+2*s}h${s*2}`,white,4);
  for(let i=0;i<6;i++)left(x+(i%2)*s+11,y+Math.floor(i/2)*s+29,'V'+(i+1),21,white,true)
}
function camera(x,y,rot,scale,c){
  body+=`<g transform="translate(${x} ${y}) rotate(${rot}) scale(${scale})">`;
  box(-34,-16,34,32,c,'none',4);
  line('M5 -7L20 -15V15L5 7Z',c,2,'none',c);
  body+='</g>';
}
function calibrate(){
  box(803,223,482,512,copperbg,'#dfbd9b',16,2.5);
  txt(1044,276,'沿输入视线校正高斯',35,copper,true);
  txt(1044,328,'对齐单目深度与 TGS 源视角深度',27,slate);
  // A projective construction, with the two splats on the same input ray.
  // The ellipse radii scale with the distance to the camera centre.
  line('M890 436L1237 381 M890 436L1237 491', '#c6a07f',2,'7 7');
  line('M890 436H1237','#a17958',2);
  camera(866,436,0,1,slate);
  for(const [x,ratio,c,fill] of [[1028,1,slate,'#afc4d2'],[1166,2,copper,'#e8945e']]){
    ell(x,436,16*ratio,24*ratio,28,fill,c,.63,2.8);
    dot(x,436,4.5,c);
  }
  across(1059,436,1118,copper);
  txt(1028,393,'原位置',22,slate);
  txt(1166,370,'校正后',22,copper);
  txt(1044,537,'移动高斯中心，按深度比缩放尺寸',27,ink);
  line('M828 568H1260','#e6cfb8',2);
  txt(1044,619,arm==='G'?'所有高斯共用固定位移上限':'按可见视角的投影灵敏度限制位移',arm==='G'?29:27,copper,true);
  txt(1044,666,'复核源轮廓与深度误差',27,slate);
  txt(1044,706,'未通过时减半位移或回退',27,slate);
}
function unchanged(){
  box(803,223,482,512,greenbg,greenline);
  txt(1044,283,'共享三维高斯场',35,teal,true);
  txt(1044,333,'六台相机观测同一个物体',28,slate);
  // Schematic camera placement. Only the preview and grids are actual image data.
  const ox=1044,oy=485;
  ell(ox,oy,157,106,0,'none','#a1c8c3');
  for(let n=0;n<6;n++){
    const a=(30+n*60)*Math.PI/180;
    const x=ox+157*Math.cos(a),y=oy+106*Math.sin(a);
    line(`M${x} ${y}L${ox} ${oy}`,'#749e98',2,'5 6');
    camera(x,y,180+Math.atan2(y-oy,x-ox)*180/Math.PI,.85,teal)
  }
  for(const [dx,dy,rx,ry,r] of [[-37,-2,34,16,-52],[16,16,49,16,-22],[5,-24,41,17,34],[-18,21,16,32,-52],[28,-2,14,24,54]]){
    ell(ox+dx,oy+dy,rx,ry,r,'#66b8a7',teal,.6,1.7);
  }
  line('M828 632H1260',greenline,2);
  txt(1044,693,'保持 TGS 预测的几何参数',30,teal,true);
}
box(0,0,width,height,white,'none',0);
left(50,87,'共享三维几何引导的单图多视图生成',53,ink,true);
txt(2450,81,arm+'　/　'+cfg,37,arm==='F'?teal:copper,true,'end');
line('M50 131H2450',rule,2.5);
// Input branch. The photograph keeps its alpha and original layout.
box(50,349,253,253,'#e5edf1','none',8);image('source',50,349,253);
txt(176,661,'输入原图',34,ink,true);
txt(176,712,'单个前景物体',27,slate);
line('M305 476H347',slate,4);
line('M347 476V874H1915V747',blue,4);tip(1915,734,-90,blue);
if(arm!=='F'){
  line('M347 609V335',teal,4);
  across(347,335,394);across(347,609,394);dot(347,609,6,teal);
  box(397,223,338,224,greenbg,greenline);
  txt(566,282,'TGS',38,teal,true);
  txt(566,337,'输入亮度与前景掩码',28,slate);
  txt(566,395,'预测初始 3DGS',32,ink,true);
  box(397,491,338,244,greenbg,greenline);
  txt(566,551,'MoGe',38,teal,true);
  txt(566,605,'原图与水平翻转图',28,slate);
  txt(566,652,'分别估计单目深度',28,slate);
  txt(566,698,'将翻转结果映回原图',27,slate);
  across(736,335,801);across(736,609,801);calibrate();
}else{
  box(397,295,338,362,greenbg,greenline);
  txt(566,370,'TGS',41,teal,true);
  txt(566,438,'输入亮度与前景掩码',28,slate);
  txt(566,507,'预测初始 3DGS',32,ink,true);
  txt(566,586,'16,384 个三维高斯',28,slate);
  across(347,476,394);across(736,476,801);unchanged();
}
dot(347,476,7,ink);
across(1286,479,1348);
txt(1514,198,'六视角深度渲染',34,teal,true);
grid('depth',1350,'#243747');
txt(1514,776,'按机位排成 3 行 × 2 列',27,slate);
// One RGB reference and six target depths enter the same diffusion pass.
across(1681,335,1743);
box(1745,223,340,224,greenbg,greenline);
txt(1915,283,'Depth ControlNet',33,teal,true);
txt(1915,340,'生成多层控制残差',28,slate);
txt(1915,396,'固定权重 0.75',31,teal,true);
down(1915,448,511,teal);
box(1745,513,340,222,bluebg,blueline);
txt(1915,577,'Zero123++ v1.1',36,blue,true);
txt(1915,632,'逐层注入控制残差',28,slate);
txt(1915,690,'联合去噪 36 步',32,ink,true);
across(2087,624,2147,blue);
txt(2314,198,'六张 RGB 视图',34,blue,true);
grid('result',2150,'#808080');
txt(2314,776,'本次评估终点',28,blue,true);
box(648,829,963,90,bluebg,blueline,12);
txt(1129,886,'彩色参考图经图像编码器与 VAE 提供外观条件',34,blue,true);
// Distinguish the downstream reconstruction from the six-view experiment.
box(50,968,2400,204,'#f8fafc','#93a8b6',14,2.5,'12 9');
left(94,1056,'可选三维重建',36,ink,true);
left(96,1119,'本轮未复验',29,slate);
line('M430 1000V1141',rule,2);
txt(643,1083,'六张 RGB 视图',33,blue,true);
across(828,1071,942,mid);
txt(1155,1053,'U²-Net',36,ink,true);
txt(1155,1116,'分割前景并合成白底',29,slate);
across(1366,1071,1480,mid);
txt(1712,1053,'FreeSplatter-O',36,ink,true);
txt(1712,1116,'从六张图重新估计三维高斯',29,slate);
across(1952,1071,2066,mid);
txt(2254,1083,'最终 3DGS',37,ink,true);
left(51,1253,'所有网络参数冻结。推理仅使用单张输入图及其前景掩码。',28,slate);
txt(2449,1253,'实测样例　H05 举手玩偶　/　随机种子 42　/　单视图 320 × 320',28,slate,false,'end');
const svg=`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" lang="zh-CN">
<title>共享三维几何引导的单图多视图生成（${arm}，${cfg}）</title>
<desc>举手玩偶 H05，种子 42。同一输入图提供目标六机位的共享几何条件和扩散网络的外观条件。可选的后端重建未在本轮复验。</desc>
<defs>${defs}</defs><g font-family="Hiragino Sans GB, PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif">${body}</g></svg>\n`;
const filename=path.join(__dirname,'pipeline-'+arm);
fs.writeFileSync(filename+'.svg',svg);
execFileSync('rsvg-convert',['-w','3750','-o',filename+'.png',filename+'.svg']);
console.log('Verified and rendered',filename);
