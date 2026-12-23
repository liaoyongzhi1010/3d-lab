// Manual landmarks in 320 px cells. Use a fixed pinhole camera for every row.
// Fit a single point on the other views with iteratively depth-weighted DLT.
// RMS below is for one landmark across views, never across objects.
const fs=require('fs'),path=require('path')
const triangulate=(pts,fov=47.1)=>{const f=160/Math.tan(fov*Math.PI/360)
 const P=pts.map(([v,x,y])=>{let a=(v*60-30)*Math.PI/180,e=(v%2?30:-20)*Math.PI/180,A=Math.cos(a),B=Math.sin(a),C=Math.cos(e),S=Math.sin(e)
 return [[-B,A,0,0],[S*A,S*B,-C,0],[-C*A,-C*B,-S,2]]})
 const dot=(a,b)=>a.reduce((s,x,k)=>s+x*b[k],0)
 function solve(rows){let m=[0,1,2].map(i=>[0,1,2,3].map(j=>dot(rows.map(r=>r[i]),rows.map(r=>r[j]))))
 for(let i=0;i<3;i++){let a=m[i][i];m[i]=m[i].map(v=>v/a);for(let j=0;j<3;j++)if(i!==j){let b=m[j][i];m[j]=m[j].map((v,k)=>v-b*m[i][k])}}
 return [...m.map(row=>-row[3]),1]}
 const proj=(p,X)=>[0,1].map(i=>160+f*dot(p[i],X)/dot(p[2],X))
 const fit=idx=>{let X=[0,0,0,1];for(let k=0;k<10;k++){
 const rows=idx.flatMap(j=>[0,1].map(i=>P[j][i].map((v,z)=>(f*v-(pts[j][1+i]-160)*P[j][2][z])/dot(P[j][2],X))))
 X=solve(rows)}return P.map(p=>proj(p,X))}
 const idx=P.map((_,i)=>i)
 const test=pred=>{let errors=pred.map((p,j)=>Math.hypot(p[0]-pts[j][1],p[1]-pts[j][2]));return {pred,errors,rms:Math.sqrt(dot(errors,errors)/idx.length)}}
 return {joint:test(fit(idx)),held:test(idx.map(i=>fit(idx.filter(j=>j!==i))[i]))}
}
const entries={
 "10": [
  [
   [
    2,
    272,
    125
   ],
   [
    3,
    261,
    176
   ],
   [
    4,
    85,
    64
   ],
   [
    5,
    32,
    125
   ]
  ],
  [
   [
    2,
    241,
    144
   ],
   [
    3,
    230,
    175
   ],
   [
    4,
    123,
    96
   ],
   [
    5,
    67,
    148
   ]
  ]
 ],
 "39": [
  [
   [
    2,
    165,
    66
   ],
   [
    3,
    140,
    61
   ],
   [
    5,
    156,
    52
   ],
   [
    6,
    177,
    84
   ]
  ],
  [
   [
    2,
    66,
    121
   ],
   [
    3,
    111,
    94
   ],
   [
    5,
    259,
    121
   ],
   [
    6,
    225,
    82
   ]
  ]
 ],
 "71": [
  [
   [
    1,
    179,
    120
   ],
   [
    3,
    160,
    145
   ],
   [
    5,
    130,
    123
   ]
  ],
  [
   [
    1,
    158,
    150
   ],
   [
    3,
    153,
    140
   ],
   [
    5,
    169,
    147
   ]
  ]
 ],
 "74": [
  [
   [
    1,
    87,
    170
   ],
   [
    3,
    201,
    146
   ],
   [
    4,
    241,
    174
   ],
   [
    5,
    193,
    218
   ],
   [
    6,
    101,
    154
   ]
  ],
  [
   [
    1,
    74,
    181
   ],
   [
    3,
    195,
    144
   ],
   [
    4,
    251,
    183
   ],
   [
    5,
    214,
    228
   ],
   [
    6,
    105,
    154
   ]
  ]
 ]
}
const labels={10:'muzzle',39:'tail_tip',71:'red_peg_top',74:'wooden_head'}
for(const [s,p] of Object.entries({"123":[[2,290,125],[3,250,195],[4,61,67],[5,28,126]],"2026":[[2,264,136],[3,235,195],[4,86,94],[5,49,139]]}))entries['10-'+s]=[p,entries[10][1]]
const records=[],result={}
const output=process.argv[2]
// Check known intersections with a synthetic, on-axis point at the origin.
if(triangulate([[1,160,160],[3,160,160],[5,160,160]]).held.rms>1e-6)throw Error('origin check')
for(const [id,points] of Object.entries(entries)){
 result[id]=[]
 for(const [row,pts] of points.entries()){
    const {joint,held}=triangulate(pts)
    const sens=[40,47.1,55].map(fov=>triangulate(pts,fov).held.rms)
    result[id].push({pts,joint:joint.rms,rms:held.rms,pred:held.pred,sensitivity:sens})
    for(const [k,[v,x,y]] of pts.entries()){
      const [object,seed='42']=id.split('-')
      records.push([object,seed,labels[object],row?'scan':'A',v,x,y,...held.pred[k],held.errors[k],held.rms,...sens].map(n=>typeof n==='number'?Math.round(n*100)/100:n).join(','))
    }
    console.log(id,row,held.rms.toFixed(2),sens.map(t=>t.toFixed(1)).join('/'))
 }
}
const head="id,seed,landmark,row,view,x,y,projected_x,projected_y,error_px,loo_rms_px,loo_f40,loo_f47_1,loo_f55"
fs.writeFileSync(path.join(output,'landmarks.csv'),[head,...records,''].join('\n'))
fs.writeFileSync(path.join(output,'measure.json'),JSON.stringify(result,null,2))
