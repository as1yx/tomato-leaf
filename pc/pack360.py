"""Make isolated flat manual files for the CanMV 'save to camera' transport."""
from pathlib import Path
import hashlib, json, zipfile, re, ast

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/pair360'
DIST=ROOT/'deploy/pair360'
def digest(x):return hashlib.sha256(x).hexdigest()

def make():
    board=ROOT/'board'
    src=[]
    for name in ('settings','decision','meter','pair_guard','pair_runtime'):
        folder=board if name in ('decision','pair_guard') else board/'pair360'
        code=(folder/(name+'.py')).read_text(encoding='utf-8-sig')
        lines=[l for l in code.splitlines() if not l.startswith((
            'from settings import ', 'from decision import ', 'from meter import ', 'from pair_guard import ',
            'import settings','LOG_INTERVAL_MS =','MIN_FRAME_INTERVAL_MS =','ROOT ='))]
        src.append('\n'.join(lines).replace('settings.',''))
    raw='\n\n'.join(src)+'\n'
    a=(ROOT/'results/lamp/quantized/tomato.kmodel').read_bytes()
    b=(ROOT/'results/wilt/uint8/symptoms.kmodel').read_bytes()
    assert digest(a)=='473c7483c5462511a63af4ffd953c61098a6cc0c0ea2f27ab38b81e05a522300'
    assert digest(b)=='21f29e2461922d38520913a3164d75044da360def4ef0f492cf76cbb1db99a7d'
    prefix='t36'+digest(raw.encode()+a+b)[:10]
    model1,model2=prefix+'_health.kmodel',prefix+'_wilt.kmodel'
    code=raw.replace('stage1/tomato.kmodel',model1).replace('stage2/symptoms.kmodel',model2)
    code=code.replace('The caller must pass an independent folder containing stage1/ and stage2/.','Run using the two uniquely named models in the specified folder.')
    start=f"import sys\nif '/sdcard' not in sys.path:\n    sys.path.insert(0, '/sdcard')\nfrom {prefix} import run\nrun('/sdcard')\n"
    files={model1:a,model2:b,prefix+'.py':code.encode(),prefix+'_manual.py':start.encode()}
    for n,data in files.items():
        if n.endswith('.py'):
            compile(data,n,'exec')
            assert not re.search(r'LOG_INTERVAL|Logger|\.log\(|\bopen\(|\b10000\b|\.write\(|\.mkdir\(|\.remove\(|\.rename\(|\.csv|session_sequence|/logs',data.decode())
    return files

def main():
    files=make()
    DIST.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    for n,data in files.items():
        (DIST/n).write_bytes(data)
    receipt={n:dict(size=len(data),sha256=digest(data)) for n,data in files.items()}
    (OUT/'manifest.json').write_text(json.dumps(receipt,indent=2))
    z=ROOT/'artifacts/K230D-Pair360-Manual.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as pack:
        for n,data in files.items():pack.writestr(n,data)
    with zipfile.ZipFile(z) as pack:
        assert pack.testzip() is None and all(pack.read(n)==d for n,d in files.items())
    print('verified',list(files),sum(map(len,files.values())))

if __name__=='__main__':main()

