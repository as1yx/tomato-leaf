"""Build a separate, manual-only package. No device access or source execution."""
from pathlib import Path
import ast
import hashlib
import json
import re
import zipfile

BASE = Path(__file__).resolve().parents[1]
SRC = Path(r'D:\k230D-deepseek\dist\k230d_box_tomato_deploy.zip')
DEST = BASE / 'artifacts/K230D-DeepSeek-isolated-manual.zip'
ROOT = '/sdcard/tomato_deepseek'
PREFIX = 'tomato_deepseek/'
START = '''import sys
if "/sdcard/tomato_deepseek" not in sys.path:
    sys.path.insert(0, "/sdcard/tomato_deepseek")
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return (json.dumps(data, indent=2, ensure_ascii=False) + '\n').encode()


def replace_block(s, start, end, new):
    a = s.index(start)
    return s[:a] + new + s[s.index(end, a):]


def build():
    if sha(SRC.read_bytes()) != '1189d740be5f6688d8eaaebdb076a1a673b9ad3d2561e21a01e78de66d6acce1':
        raise ValueError('Unexpected source package, review before building')
    with zipfile.ZipFile(SRC) as z:
        raw = {n: z.read(n) for n in z.namelist()}
    for name, info in json.loads(raw['tomato/deploy_manifest.json']).items():
        assert sha(raw[name]) == info['sha256'] and len(raw[name]) == info['bytes']

    def source(name):
        return (raw[name].decode('utf-8-sig').replace('\r\n', '\n')
                .replace('/sdcard/tomato/', ROOT + '/')
                .replace('from libs.', 'from ds_libs.'))

    files = {}
    for name in ['AIBase.py', 'AI2D.py', 'Utils.py', '__init__.py']:
        files['ds_libs/' + name] = source('libs/' + name).encode()
    files['ds_libs/NOTICE.md'] = raw['libs/NOTICE.md'] + (
        b'\nLocal changes: private ds_libs imports. PipeLine.py is a separate '
        b'ATK adapter. DisplayConfig.py is not included.\n')
    files['ds_libs/PipeLine.py'] = (BASE / 'pc/deepseek_box_pipeline.py').read_bytes()
    cfg = json.loads(raw['tomato/config.json'])
    cfg.update(model_path=ROOT + '/tomato.kmodel', log_dir=ROOT + '/logs')
    files['config.json'] = encoded(cfg)
    files['tomato.kmodel'] = raw['tomato/tomato.kmodel']
    meta = json.loads(raw['tomato/tomato.kmodel.meta.json'])
    meta.update(onnx='tomato.onnx', kmodel=cfg['model_path'])
    assert sha(files['tomato.kmodel']) == meta['kmodel_sha256']
    files['tomato.kmodel.meta.json'] = encoded(meta)
    logic = replace_block(source('detector_logic.py'), 'def load_config(', 'def empty_features', '''
def load_config():
    with open("/sdcard/tomato_deepseek/config.json", "r") as f:
        raw = json.load(f)
    if "threshold" not in raw:
        raise ValueError("Missing model threshold")
    cfg = normalize_config(raw)
    for key in ("model_path", "log_dir"):
        if cfg[key] != DEFAULT_CONFIG[key]:
            raise ValueError("Unexpected private path: " + key)
    if (cfg["camera_width"], cfg["camera_height"]) != (640, 480):
        raise ValueError("Expected 640x480")
    return cfg


''')
    files['ds_detector_logic.py'] = logic.encode()
    app = source('main.py')
    app = '"""Private DeepSeek app for ATK-DNK230D."""\n' + app[app.index('import gc\n'):]
    app = replace_block(app, 'try:\n    from detector_logic', 'from ds_libs.PipeLine',
                        'from ds_detector_logic import HealthDetector, load_config, measure_leaf\n')
    app = replace_block(app, '        pipeline = PipeLine(', '        pipeline.create()',
                        '        pipeline = PipeLine()\n')
    app = replace_block(app, '            _frame_np = pipeline.get_frame()', '            feat = measure_leaf',
                        '            frame_img = pipeline.get_frame()\n')
    app = app.replace('            frame_count += 1', '''            frame_img = None
            frame_count += 1''')
    app = app.replace('                gc.collect()\n    except KeyboardInterrupt', '''                gc.collect()
            remaining = 250 - time.ticks_diff(time.ticks_ms(), frame_start)
            if remaining > 0:
                time.sleep_ms(remaining)
    except KeyboardInterrupt''')
    assert 'remaining = 250' in app
    files['ds_app.py'] = app.encode()
    files['run_deepseek.py'] = (START + 'from ds_app import main\nmain()\n').encode()
    static = source('test_kmodel_static.py')
    static = START + static[static.index('import gc\n'):]
    static = static.replace('from main import', 'from ds_app import').replace(
        'from detector_logic import', 'from ds_detector_logic import').replace('test.jpg', 'test.png')
    files['test_deepseek.py'] = static.encode()
    files['test.png'] = (BASE / 'artifacts/tomato-test-healthy.png').read_bytes()
    files['使用说明.md'] = (BASE / 'pc/deepseek_manual.md').read_bytes()
    files['manifest.json'] = encoded({k: dict(bytes=len(v), sha256=sha(v)) for k,v in files.items()})
    with zipfile.ZipFile(DEST, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(PREFIX + name, data)
    with zipfile.ZipFile(DEST) as z:
        assert z.testzip() is None
        for path in z.namelist():
            name = path[len(PREFIX):]
            assert path.startswith(PREFIX) and name in files and z.read(path) == files[name]
            assert Path(name).name.lower() not in ('boot.py', 'main.py')
            assert '..' not in Path(name).parts and not Path(name).is_absolute()
            if name.endswith(('.py', '.json')):
                s = z.read(path).decode('utf8')
                assert not re.search(r'/sdcard/(?!tomato_deepseek\b)', s), path
                if name.endswith('.py'):
                    tree = ast.parse(s)
                    compile(tree, name, 'exec')
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ImportFrom):
                            mod = node.module.split('.')[0]
                            assert mod not in ('libs', 'main', 'detector_logic', 'app')
                            if mod.startswith('ds_'):
                                assert node.module.replace('.', '/') + '.py' in files
    print(DEST, len(files), sha(DEST.read_bytes()))


if __name__ == '__main__':
    build()
