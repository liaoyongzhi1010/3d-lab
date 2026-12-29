"""Refresh the six RGB comparisons and the paired data, even for an incomplete run."""
import csv
import json
import subprocess
import sys
from hashlib import sha256
from html import escape
from pathlib import Path

import numpy as np
from compare_rgb import BASE, PILOT, ROOT


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def save(name, data):
    assert data
    p = ROOT/name
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    tmp.replace(p)


def observations():
    plan = {x['id']: x for x in read(ROOT/'plan.json')}
    for i in PILOT:
        s = plan[i]['seeds'][0]
        tag = f'{i}-{s}'
        b, c = BASE/'bases'/i, ROOT/'conditions'/i
        meta = read(c/'meta.json')
        assert meta['reference'] == sha(b/'reference.png') and meta['depth'] == sha(b/'raw.png')
        for arm in 'AFPGUB':
            d = (BASE if arm in 'AF' else ROOT)/'runs'/tag
            score = d/f'score_{arm}.json'
            if not score.is_file():
                assert arm not in 'AF'
                continue
            m, q = read(d/f'{arm}.json'), read(score)
            assert m['seed'] == q['seed'] == s and q['id']==i and q['arm']==m['arm']==arm
            assert m['reference']==meta['reference'] and m['steps']==36
            assert q['sha']==m['rgb']==sha(d/f'{arm}.png') and q['gt']==sha(b/'GT.png')
            if arm=='F':
                assert m['depth']==meta['depth']
            if arm not in 'AF':
                assert m['depth']==meta[arm]==sha(c/f'{arm}.png') and m['scale']==.75
                assert 'A6000' in m['device'] and m['F_sha']==sha(BASE/'runs'/tag/'F.png')
            assert [v['v'] for v in q['views']]==list(range(1,7))
            for k in ('met3r','lpips','overlap','iou'):
                assert abs(q['avg'][k]-np.mean([v[k] for v in q['views']]))<1e-6
            for v in q['views']:
                j = v['v']
                yield dict(id=i,label=plan[i]['label'],seed=s,arm=arm,view=j,next=j%6+1,
                           met3r=v['met3r'],lpips=v['lpips'],overlap=v['overlap'],iou=v['iou'])


def main():
    subprocess.run([sys.executable,'-B',str(ROOT/'compare_rgb.py')],check=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'compare_rgb.py'),'--focus'],check=True)
    subprocess.run([sys.executable,'-B',str(ROOT/'compare_rgb.py'),'--arm','U','--focus'],check=True)
    rows = list(observations())
    save('views.csv',rows)
    plan = {x['id']: x for x in read(ROOT/'plan.json')}
    def avg(i,a):
        matches = [r for r in rows if r['id']==i and r['arm']==a]
        if not matches: return None
        assert len(matches)==6
        return np.array([[r[k] for k in ('met3r','lpips','overlap','iou')] for r in matches]).mean(0)
    stats,leave_out = [],[]
    for a,b in ('AF','AP','FP','FG','GB','GU','BP','UP','FU','FB'):
        ids = [i for i in PILOT if avg(i,a) is not None and avg(i,b) is not None]
        if not ids: continue
        x,y = [np.array([avg(i,j) for i in ids]) for j in (a,b)]
        d=y-x
        if len(ids)==len(PILOT):
            for j,i in enumerate(ids):
                remain = np.delete(d,j,axis=0)
                leave_out.append(dict(ref=a,variant=b,excluded=i,n=len(remain),
                                      met3r_delta=remain[:,0].mean(),lpips_delta=remain[:,1].mean()))
        lo,hi=np.quantile(d[np.random.default_rng(7201).integers(len(d),size=(10000,len(d)))].mean(1),(.025,.975),axis=0)
        row = dict(ref=a,variant=b,n=len(d),ids=' '.join(ids),both_better=int(np.all(d[:,:2]<0,axis=1).sum()))
        for k,j in enumerate(('met3r','lpips','overlap','iou')):
            for field,z in [('base',x[:,k].mean()),('new',y[:,k].mean()),('delta',d[:,k].mean()),
                            ('low',lo[k]),('high',hi[k]),('negative',int((d[:,k]<0).sum())),
                            ('equal',int((d[:,k]==0).sum())),('positive',int((d[:,k]>0).sum()))]:
                row[j+'_'+field]=z
        stats.append(row)
        print(a,b,len(d),'both',row['both_better'],'delta',np.round(d.mean(0),6))
    save('paired.csv',stats)
    save('leave-one-out.csv',leave_out)
    count=len(rows)//6-12
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>六视图对照 · 第三章</title><style>
body{max-width:1560px;margin:32px auto;padding:0 2%;font:16px/1.6 system-ui,sans-serif;color:#17354a}
header{font-size:14px;color:#486378}h1{font-size:clamp(24px,3vw,40px);margin:5px 0}h2{font-size:23px;margin-bottom:5px}
nav{display:flex;flex-wrap:wrap;gap:14px}a{color:#075d8e;text-underline-offset:4px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px 16px;border-bottom:1px solid #dde7ed;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{background:#edf4f8}
section{overflow-x:auto}article{padding:12px 0;border-bottom:1px solid #b5c9d9}img{max-width:100%}small{color:#445f73}
</style><header>第三章　/　固定六件开发物体　/　每件一个种子</header>
<h1>高斯校正能改善六视图吗？</h1>''']
    page.append(f'<p>A 为无引导，F 为固定引导，P 为完整高斯校正。A、F 来自同条件历史记录。本次四组校正已评分 {count}/24。缺失的评分显示为「待评」。</p>')
    page.append('<nav><a href="views.csv">逐视角数据</a><a href="paired.csv">配对统计</a><a href="index.html">深度对照</a></nav>')
    page.append('<p>MEt3R ↓ 衡量相邻视角的特征差异，包括 V6 与 V1。LPIPS ↓ 比较每张生成图与同机位 GT。每件先平均六个机位，再按物体等权。红框提示差异，判断结构需排除正常遮挡。点图看原尺寸。</p>')
    page.append('<section><table><tr><th>物体</th>'+''.join(f'<th>{a} · {k} ↓</th>' for k in ('MEt3R','LPIPS') for a in 'AFP')+'</tr>')
    for i in (*PILOT,None):
        title=f'<a href="#{i}">{escape(plan[i]["label"])}</a>' if i else '六件均值'
        page.append('<tr><td>'+title+'</td>')
        for k in range(2):
            for a in 'AFP':
                values=[avg(t,a) for t in ([i] if i else PILOT)]
                v='待评' if any(t is None for t in values) else f'{np.mean(values,axis=0)[k]:.5f}'
                page.append(f'<td>{v}</td>')
        page.append('</tr>')
    page.append('</table></section>')
    if (ROOT/'comparison/paired-effects.png').is_file():
        page.append('<a href="comparison/paired-effects.png"><img alt="相对固定深度引导的逐物体变化" src="comparison/paired-effects.png"></a>')
    if count==24:
        page.append('<p><b>主流程保留 F。</b> 完整校正只有恐龙两项同时改善，断腿仍在。取消局部筛选后，U 的两项均值均好于 F，但仅三件同时改善。G 的 LPIPS 最低。每件仅一次采样，还无法断言稳定提升。</p>')
        page.append('<section><table><tr><th>方法</th><th>MEt3R ↓</th><th>LPIPS ↓</th><th>相对 F 两项同时降低</th></tr>')
        for a,name in zip('AFGBUP',('无引导','固定引导','基础高斯校正','加入局部筛选','加入视角自适应','同时开启两项')):
            scores = np.mean([avg(i,a) for i in PILOT],0)
            wins = sum(np.all(avg(i,a)[:2]<avg(i,'F')[:2]) for i in PILOT)
            status = '参照' if a=='F' else f'{wins} / 6'
            page.append(f'<tr><td>{a}　{name}</td><td>{scores[0]:.5f}</td><td>{scores[1]:.5f}</td><td>{status}</td></tr>')
        page.append('</table></section>')
        page.append('<h2>工作点二的组件</h2><p>G 为基础射线校正。B 另开局部筛选，U 另开视角自适应，P 两者都开。每行计算后者减前者。负数表示指标下降。95% 区间按物体配对重抽样 10,000 次，仅用于探索。</p>')
        page.append('<section><table><tr><th>比较</th><th>MEt3R 变化</th><th>95% 区间</th><th>LPIPS 变化</th><th>95% 区间</th><th>两项均下降</th></tr>')
        for r in stats:
            if r['ref']=='A': continue
            page.append('<tr><td>'+r['ref']+' → '+r['variant']+'</td>')
            for k in ('met3r','lpips'):
                page.append(f"<td>{r[k+'_delta']:+.5f}</td><td>[{r[k+'_low']:+.5f}, {r[k+'_high']:+.5f}]</td>")
            page.append(f"<td>{r['both_better']} / {r['n']}</td></tr>")
        page.append('</table></section><nav><a href="rgb.csv">全部六组</a><a href="leave-one-out.csv">逐一剔除复核</a><a href="comparison/chair-check.jpg">椅背局部放大</a><a href="chair_check.csv">柱段计数明细</a></nav>')
    for i in PILOT:
        tag=f"{i}-{plan[i]['seeds'][0]}"
        arms='AFP' if (ROOT/'runs'/tag/'P.json').exists() else 'AF'
        jpg=f'comparison/{tag}-{arms}.jpg'
        assert (ROOT/jpg).is_file()
        title=escape(plan[i]['label'])
        extra = f'　<a href="comparison/{tag}-AFPGT.jpg">看预先选定的部位与 GT</a>' if arms=='AFP' else ''
        if (ROOT/f'comparison/{tag}-AFUGT.jpg').exists():
            extra += f'　<a href="comparison/{tag}-AFUGT.jpg">去掉筛选 U 与 GT</a>'
        if count==24:
            extra += f'　<a href="figures/{tag}.jpg">六组方法及 GT</a>'
        page.append(f'<article id="{i}"><h2>{title}　<small>{tag} · {arms}{extra}</small></h2><a href="{jpg}"><img loading="lazy" alt="{title}的六视图" src="{jpg}"></a></article>')
    page.append('</html>')
    (ROOT/'review.html').write_text(''.join(page))


if __name__=='__main__':
    main()
