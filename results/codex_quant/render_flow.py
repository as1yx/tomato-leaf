from pathlib import Path
import ast,csv,hashlib,html
from html import escape as e

base=Path('results/codex_quant')
out=Path('artifacts')
sections=[]
for row in (base/'flow.txt').read_text(encoding='utf-8-sig').splitlines():
    if not row.strip():continue
    if row.startswith('#'):
        tag,title,subtitle=row[1:].split('|')
        sections.append((tag,title,subtitle,[]))
    else:
        key,title,body,*notes=row.split('|')
        assert len(notes)<=1
        mod,_,func=key.partition('.')
        p=next(p for p in [Path('deploy/tomato')/(mod+'.py'),Path('pc')/(mod+'.py'),out/(mod+'.py')] if p.exists())
        s=p.read_text(encoding='utf8')
        if func:
            node=next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name==func)
            first,last=node.lineno,node.end_lineno
        else:first,last=1,len(s.splitlines())
        code='\n'.join(f'{i:3d}   {v}' for i,v in enumerate(s.splitlines(),1) if first<=i<=last)
        sections[-1][-1].append((title,body,''.join(notes),p.as_posix(),first,last,code))
with (base/'files.csv').open(encoding='utf-8-sig') as f:
    files=[(Path(p).relative_to(Path.cwd()).as_posix(),r,n,h) for p,r,n,h in list(csv.reader(f))[1:]]
for p,r,n,h in files:assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
name='K230D-Codex-R2-全流程'
heading='番茄叶片识别系统 · 函数流程图'
warn='审核快照 · R2 实机曾在第 10 秒心跳后冻结，USB 断连。原厂菜单已恢复，卡死原因仍未确定。本次没有连接板子。流程图复盘历史安装，不建议直接运行写入脚本。'
intro='K230D BOX   /   CanMV 0295137e6   /   MobileNetV2 0336213e5cee   /   nncase 2.10.0'
css="""
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f4f6f6;color:#152f39;font:16px/1.7 'Microsoft YaHei',sans-serif}main{max-width:1080px;margin:auto;padding:25px}header{background:#103038;color:white;padding:30px 34px;border-radius:16px}h1,h2,h3,p{margin:0}h1{font-size:clamp(24px,4vw,38px);margin:6px 0}header small{color:#a0ded2}small,code,pre,summary{font:13px/1.6 Consolas,'Microsoft YaHei',monospace;overflow-wrap:anywhere}a{color:#096456;text-decoration:none}a:hover{text-decoration:underline}aside{padding:13px 18px;margin:16px 0;border-left:4px solid #d0772a;background:#fff1db;color:#7c3c0e}nav{display:grid;gap:6px 14px;grid-template-columns:repeat(2,1fr);margin:16px 0}nav a{background:white;padding:9px 14px;border-radius:6px}section{--ink:#155c9b;--tint:#e9f2ff;border-top:4px solid var(--ink);margin-top:35px;padding:16px 0}section.board{--ink:#006851;--tint:#dcf4eb}section.usb{--ink:#704398;--tint:#f2eafa}h2{font-size:23px;color:var(--ink)}h3{font-size:16px;line-height:1.5;overflow-wrap:anywhere}p{font-size:15px;margin-top:6px}article{position:relative;display:grid;align-items:center;grid-template-columns:minmax(0,1fr) 29%;gap:22px;margin:28px 0 0}article:not(:last-child):after{content:'↓';position:absolute;bottom:-29px;left:33%;font-size:23px;line-height:29px;color:var(--ink)}article>div{background:white;border-radius:9px;padding:14px 18px;border:1px solid #d3dfe1;border-left:4px solid var(--ink);min-width:0}article strong{background:var(--tint);color:var(--ink);font:bold 13px Consolas;display:inline-block;padding:3px 7px;border-radius:4px;margin-right:8px}article aside{position:relative;font-size:14px;border-radius:5px;margin:0;padding:13px}article aside:before{content:'→';position:absolute;left:-24px;top:calc(50% - 14px);font-size:16px}summary{color:var(--ink);cursor:pointer;margin-top:7px}pre{background:#0c2734;color:#e1edf0;max-height:420px;overflow:auto;padding:12px;border-radius:6px;tab-size:4}article:has(details[open]){grid-template-columns:1fr}article:has(details[open]) aside:before{content:''}table{border-collapse:collapse;background:white;width:100%;font-size:14px;table-layout:fixed}td,th{text-align:left;padding:10px;border-bottom:1px solid #d3dfe1;overflow-wrap:anywhere}th{background:#e4edee}td:last-child{font-size:12px;font-family:Consolas,monospace}button{background:#d5f6e9;color:#10443a;border:0;border-radius:5px;padding:8px 14px;cursor:pointer;margin-top:12px}svg{width:100%;height:auto;background:#fff;border-radius:12px}text{font-family:'Microsoft YaHei',sans-serif;font-size:15px;fill:#112f37}text.label{font:13px Consolas;fill:#425d67}.overview{overflow:auto}.overview svg{min-width:760px}footer{font-size:13px;margin:20px 0}.back{float:right;font-size:13px}.oval{border:2px solid #128874;border-radius:14px}.tiny{color:#496571;font-size:14px}#index{overflow-x:auto}
@media(max-width:730px){main{padding:12px}header{padding:18px}article,nav{grid-template-columns:1fr}article{gap:5px}article aside:before{content:''}table{min-width:730px}}
@media print{@page{size:A4;margin:13mm}body{background:white}main{padding:0}section{break-before:page;margin:0}article,tr{break-inside:avoid}article{margin-top:20px;gap:15px}article>div{padding:8px 12px}article aside{font-size:11px;padding:6px}article aside:before{left:-18px}article:not(:last-child):after{bottom:-22px;font-size:17px;line-height:21px}p,h3,summary,small{font-size:11px}h2{font-size:18px}nav{font-size:12px}pre:not(.cmd),button,.back{display:none}.cmd{white-space:pre-wrap;color:black;background:white;font-size:10px;max-height:none}table{font-size:10px}td,th{padding:5px}td:last-child{font-size:9px}.overview svg{min-width:0}*{print-color-adjust:exact}article:has(details[open]){grid-template-columns:minmax(0,1fr) 29%}}
"""
parts=[f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{heading}</title><style>{css}</style><body><main id="top"><header><small>{intro}</small><h1>{heading}</h1><p>从数据集到 KPU 推理、屏显和日志 · 点击节点下的源码行号展开代码</p><button onclick="window.print()">打印流程图 / 另存为 PDF</button></header><aside>{warn}</aside>']
md=['# '+heading,intro,'> '+warn]
def diagram(rows,lines,h):
    a=[f'<div class="overview"><svg viewBox="0 0 990 {h}" xmlns="http://www.w3.org/2000/svg"><defs><marker id="end{h}" markerWidth="8" markerHeight="7" refX="7" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="#5b777b"/></marker></defs>']
    for d in lines:a.append(f'<path d="{d}" stroke="#5b777b" stroke-width="1.6" marker-end="url(#end{h})" fill="none"/>')
    for x,y,w,t,s,col,link in rows:
        a.append(f'<a href="#s{link}"><rect x="{x}" y="{y}" width="{w}" height="62" rx="9" fill="{col}"/><text x="{x+w/2}" y="{y+25}" text-anchor="middle" font-weight="bold">{e(t)}</text><text class="label" x="{x+w/2}" y="{y+45}" text-anchor="middle">{e(s)}</text></a>')
    parts.append(''.join(a)+'</svg></div>')
b,g,v,o='#e2effd','#d6f3e9','#eee6fc','#ffedd8'
diagram([(20,20,190,'01  数据分组','manifest.csv',b,1),(255,20,195,'02  训练与导出','tomato.onnx',b,2),(495,20,205,'03  UINT8 量化','tomato.kmodel',b,3),(750,20,215,'04  文件核验','16 files incl. model',b,4),(750,125,215,'05  串口分块上传','/sdcard/tm4cff_*',v,5),(495,125,205,'06  KEY0 与文件移入','/sdcard/tomato/',g,6),(255,125,195,'07  加载 KModel','kpu.load_kmodel()',g,7),(20,125,190,'08  取帧和测量','GreenMeter.measure()',g,8),(20,233,190,'合格且模型可用？','status == ok',o,9),(255,233,195,'是 · 09 运行 KPU','predict_tensor()',g,9),(495,233,205,'09  绘制并显示','Display.show_image()',g,9),(750,233,215,'10  记录与限频','Logger.sample()',g,10),(255,336,195,'否 · 跳过分类','reframe / unavailable',o,9),(750,336,215,'退出 · 释放资源','finally',o,10)],['M210 51H255','M450 51H495','M700 51H750','M857 82V125','M750 156H700','M495 156H450','M255 156H210','M115 187V233','M210 264H255','M450 264H495','M700 264H750','M115 295V367H255','M450 367H595V295','M857 295V336','M965 264H978V211H225V157H210'],416)
parts.append('<p class="tiny">点流程框跳到对应章节。蓝色为电脑计算，紫色为传输，绿色为板端，橙色为判断与旁路。每章左侧自上而下，右侧标注异常或检查点。</p><nav>')
for i,(_,t,_,_) in enumerate(sections,1):parts.append(f'<a href="#s{i}">{i:02}　{t}</a>')
parts.append('<a href="#index">11　路径与完整 SHA-256 清单</a><a href="#audit">12　审核结论及优化顺序</a></nav>')
md.extend(['## 总览','```mermaid\nflowchart TD\n A[数据划分] --> B[MobileNetV2 训练] --> C[浮点 ONNX] --> D[64 张校准图与 uint8 PTQ] --> E[KModel 和配置] --> F[USB 分块上传临时文件] --> G[独立按键入口]\n G --> H{KEY0 两次低电平}\n H -->|否| I[原厂 main.py]\n H -->|是| J[移入 tomato 目录并自检]\n J -->|失败| X[打印异常并结束番茄入口]\n J -->|通过| K[app.run]\n L[文件已就位时 IDE 普通运行] --> K\n K --> M[加载模型并取帧] --> N{取景合格且模型可用}\n N -->|是| O[AI2D 与 KPU] --> P[屏显]\n N -->|否| P\n P --> Q[日志与限频] --> R[下一帧] --> N\n Q -->|退出| S[资源清理]\n```'])
for i,(tag,title,subtitle,items) in enumerate(sections,1):
    kind='board' if i>=6 else ('usb' if i==5 else 'pc')
    parts.append(f'<section class="{kind}" id="s{i}"><a class="back" href="#top">↑ 总览</a><small>{tag}　/　{subtitle}</small><h2>{title}</h2>')
    md.append(f'## {i:02}　{title}')
    if i==6:
        diagram([(15,18,170,'boot.py','_tomato_key()',g,6),(241,18,217,'按住 · 核验及移入','_tomato_launch()',g,6),(517,18,203,'自检通过','static_check.run()',g,6),(786,18,187,'实时程序','app.run()',g,7),(15,126,170,'未按 · 原厂菜单','main.py',o,6),(241,126,217,'失败 · 打印异常','sys.print_exception()',o,6),(517,126,203,'另一入口 · IDE','tomato_manual.py',b,6)],['M185 49H241','M458 49H517','M720 49H786','M100 80V126','M349 80V126','M619 80V102H399V126','M720 157H878V80'],208)
    for j,(t,d,n,p,f,l,c) in enumerate(items,1):
        label=f'{i:02}.{j:02}'
        side=f'<aside>{e(n)}</aside>' if n else ''
        parts.append(f'<article><div><h3><strong>{label}</strong>{e(t)}</h3><p>{e(d)}</p><details><summary>{p}　L{f}–{l}</summary><pre>{e(c)}</pre></details></div>{side}</article>')
        md.append(f'### {label}　{t}\n\n{d}\n\n[源码 {p} 第 {f}–{l} 行](../{p}#L{f})'+ ('\n\n> '+n if n else ''))
    parts.append('</section>')
parts.append('<section id="index"><a class="back" href="#top">↑ 总览</a><h2>11　人工核对文件清单</h2><p>本地基准目录 D:/K230D-codex/。板端路径依据上次部署记录。原厂备份仅供比对。根目录入口与 R2 压缩包分开保存。</p><table><tr><th style="width:32%">本地相对路径</th><th style="width:24%">板端路径</th><th style="width:12%">字节</th><th>本地 SHA-256</th></tr>')
md.extend(['## 11　人工核对文件清单','本地基准目录 D:/K230D-codex/。板端位置来自上次记录。','|电脑路径|板端对应|字节|SHA-256|\n|---|---|---:|---|\n'+'\n'.join(f'|{p}|{r}|{n}|{h}|' for p,r,n,h in files)])
for p,r,n,h in files:parts.append(f'<tr><td>{p}</td><td>{r}</td><td>{int(n):,}</td><td>{h}</td></tr>')
parts.append('</table></section><section id="audit"><h2>12　审核结论及优化顺序</h2>')
md.append('## 12　审核结论及优化顺序')
for msg in [
'启动可靠性优先。上次冻结后发现原厂脚本文件名变成 bad_main.py，核对原厂哈希后才恢复原名。第二次运行的触发原因仍未知。不能把 KEY0 分支当作已通过冷启动验收。',
'区分精度与稳定性。验证集先分别比较 RGB565、缩放以及 PTQ 对分数的影响。计划用同一批 64 张做 RGB565 对照，再试 128 或 256 张有代表性的训练样本。只用验证集重新选阈值，锁定方案后再看独立测试集。当前仍用 0.30。',
'优先减少临时复制和重复推理。对比仅预览、加测量、固定输入 KPU、完整程序四组，增加分段日志和原生内存记录。验证 368² 转换缓冲的生命周期，避免复用旧张量。再测试稳定取景后每秒最多一次推理，换叶立即清除旧结果。',
'如需缩小输入，另建 160² 候选，重新训练、导出、校准和生成向量。输入从 150,528 降为 76,800 字节。不可只改 settings.py，也不能把输入缩小比例当成整机内存降幅。',
'证据位置　results/KEY0实测.md、results/key0_soak.txt、results/codex_quant/validation.csv、results/codex_quant/boundary.csv。人工检查代码即可，页面不会向板端发送指令。']:
    parts.append(f'<p>{e(msg)}</p>');md.append(msg)
commands = r"""# PowerShell · D:\K230D-codex · 仅电脑，输出到新目录
$py = ".\.venv\Scripts\python.exe"
$env:DOTNET_ROOT = "$PWD\data\compiler\dotnet7"
$env:NNCASE_PLUGIN_PATH = "$PWD\.venv\Lib\site-packages\nncase\modules\kpu"
$env:Path = "$env:DOTNET_ROOT;$PWD\.venv\Lib\site-packages;$env:Path"
$run = "results/review-" + (Get-Date -Format "yyyyMMdd-HHmmss")
# 使用原有数据清单。三条命令依次执行，任一步报错就停止。
& $py -m pc.train --output "$run/model"
if ($LASTEXITCODE -ne 0) { throw "Training failed" }
& $py -m pc.compile_kmodel --nncase-version 2.10.0 --model "$run/model/tomato.onnx" --samples 64 --output "$run/tomato"
if ($LASTEXITCODE -ne 0) { throw "Compilation failed" }
& $py -m pc.evaluate public data/tomato/manifest.csv --model "$run/model/tomato.onnx" --output "$run/eval"
"""
note='以下命令展示如何在项目根目录另建实验结果。依赖已有数据、预训练权重缓存、Python 环境及 nncase 2.10.0。仅审核无需运行。重新训练后须重新校验模型、配置、验证向量及入口的大小清单，不能直接替换现有包。最后一条仅评估 ONNX。'
parts.append('<h3>附件 · 可选的电脑端重建示例</h3><p>'+note+'</p><pre class="cmd">'+e(commands)+'</pre>')
md.extend(['## 附件 · 可选的电脑端重建示例',note,chr(96)*3+'powershell\n'+commands+chr(96)*3])
parts.append('</section><footer>Codex R2　/　源码快照按本地行号展示。打印视图只保留图文及行号，原始源码可在网页中展开。</footer></main></body></html>')
(out/(name+'.html')).write_text('\n'.join(parts),encoding='utf8')
(out/(name+'.md')).write_text('\n\n'.join(md),encoding='utf8')
print(len(sections),sum(len(i[3]) for i in sections),len(files))

