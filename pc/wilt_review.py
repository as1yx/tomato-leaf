from pathlib import Path
import base64, csv,html, json, zipfile,hashlib
root=Path(__file__).resolve().parents[1]
out=root/'results/wilt'
def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
names={'Wilt':'青枯病','GrayMold':'灰霉病'}
doc=['''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>番茄叶片 · 第二级审核</title>
<style>body{margin:0 auto;max-width:1200px;padding:24px;background:#f2f6f5;color:#18362e;font:16px/1.6 "Microsoft YaHei",sans-serif}h1{font-size:28px;margin:6px 0}h3{font-size:16px;margin:8px 0}header{background:#113f36;color:white;padding:20px 24px;border-radius:12px}a{color:#33735f}small{font-size:13px}button{font:inherit;margin:4px;border:1px solid #d1e0d9;border-radius:8px;background:white;color:#124636;padding:5px 13px;cursor:pointer}button.on{background:#124636;color:white}nav{position:sticky;top:0;background:#f2f6f5;padding:10px 0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(295px,1fr));gap:15px}article{background:white;border-radius:10px;padding:15px;border-top:4px solid #438169}article.fail{border-color:#bd4e32}.fail b{color:#9b331b}img{width:100%;display:block;border-radius:5px}figure{margin:0;width:49%}figcaption{color:#556b63;font-size:13px}.pair{display:flex;gap:2%}footer{margin:24px 0}span{color:#45675d}p{margin:8px 0}</style>
<header><small>PC · ONNX　/　第二级试验 B　/　外部测试批次</small><h1>青枯病叶片与灰霉病叶片</h1>共 67 张。第一级跳过 6 张，第二级另错 3 张，两级最终正确 58 张。左图是送入模型的图，右图来自同一照片的标注框外，可能仍有叶片。<p>真值依据原始病类。青枯病标签不能直接代表可见萎蔫。分数为模型输出，不能作为诊断概率。</p></header>
<nav><button class="on" onclick="show('all',this)">全部 67</button><button onclick="show('skip',this)">被判健康 6</button><button onclick="show('error',this)">二级误判 3</button><button onclick="show('gray',this)">灰霉病 6</button><button onclick="show('ok',this)">串联正确 58</button></nav><main>''']
def uri(p):
    return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
items=[]
for r in read('predictions.csv'):
    if r['experiment']!='mixed_1' or r['source']=='PlantVillage':continue
    tag='skip' if r['passed_first']=='0' else 'error' if r['expected']!=r['predicted'] else 'ok'
    status=dict(skip='一级判健康，跳过二级',error='二级误判',ok='串联正确')[tag]
    p=root/r['image']
    q=root/r['image'].replace('/crops/','/context/')
    score='未调用' if tag=='skip' else ('青枯代理' if r['predicted']=='0' else '其他病变')+' · 其他病变分数 %.3f'%float(r['p_lesion'])
    card=f'''<article class="{'fail' if tag!='ok' else ''}" data-k="{tag} {'gray' if r['source']=='GrayMold' else 'wilt'}"><div class="pair"><figure><img loading="lazy" alt="标注叶片" src="{uri(p)}"><figcaption>叶片中心裁图</figcaption></figure><figure><img loading="lazy" alt="框外区域" src="{uri(q)}"><figcaption>同张照片框外</figcaption></figure></div><h3>{names[r['source']]} ｜ <b>{status}</b></h3><small>非健康分数 {float(r['p_unhealthy']):.3f}　门槛 0.38<br>二级　{score}<br><span>{html.escape(r['original'])}</span></small></article>'''
    items.append((['skip','error','ok'].index(tag),r['original'],card))
assert len(items)==67
doc.extend(i[2] for i in sorted(items))
doc.append('''</main><footer>图片来源　Liu, Yongbo (2025) · <a href="https://data.mendeley.com/datasets/c2x8rynybg/1">Tomato Disease Dataset V1</a> · <a href="https://huggingface.co/datasets/Project-AgML/tomato_disease_detection">Project-AgML</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。本页使用裁剪、调整方向及缩放后的样本。</footer>
<script>function show(k,b){for(const a of document.querySelectorAll('article'))a.hidden=k!='all'&&!a.dataset.k.split(' ').includes(k);for(const x of document.querySelectorAll('button'))x.classList.toggle('on',x===b)}</script></html>''')
(out/'review.html').write_text(''.join(doc),encoding='utf-8')
paths=[p for p in out.rglob('*') if p.is_file()]+[root/'pc'/f for f in ('wilt_prepare.py','wilt_trial.py','wilt_check.py','wilt_review.py','lamp_cascade.py')]+[root/'data/wilt/hf.json',root/'results/lamp/symptom_labels.csv']
with zipfile.ZipFile(root/'artifacts/Tomato-Wilt-PC-Trial.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in paths:z.write(p,p.relative_to(root).as_posix())
with zipfile.ZipFile(root/'artifacts/Tomato-Wilt-PC-Trial.zip') as z:
    assert z.testzip() is None
    assert hashlib.sha256(z.read('results/wilt/prototype/symptoms.onnx')).hexdigest()==json.loads(z.read('results/wilt/prototype/model.json'))['onnx_sha256']
    print('ZIP items',len(z.namelist()),'size',Path(z.filename).stat().st_size,'images',len(items)*2)
