"""Exercise the unmodified R2 and the optional idle guard with virtual time. No device I/O."""
from pathlib import Path
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import patch
from contextlib import redirect_stdout
import sys, io, json, importlib, hashlib

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT / 'board'
# Small power of two forces repeated wraps within a simulated hour.
PERIOD = 65536


def trial(module, duration=3600000, valid=lambda i: False, extra_at=None, write_ms=80,
          fail=None, preview_only=False):
    class Clock:
        now = 0

        def ticks_ms(self):
            return (PERIOD - 125 + self.now) % PERIOD

        def ticks_diff(self, a, b):
            return (a - b + PERIOD // 2) % PERIOD - PERIOD // 2

        def sleep_ms(self, ms):
            assert 0 <= ms <= 1000
            self.now += ms

    c = Clock()
    d = dict(frames=0, measurements=0, loads=0, classifications=0, releases=0,
             cleanup=[], writes=[], exit='done', timeouts=0)

    def stop(*args):
        if not args and c.now >= duration:
            raise KeyboardInterrupt

    class Camera:
        VGA = RGB565 = 1

        def __init__(self, **kw): pass
        def reset(self): pass
        def set_framesize(self, x): pass
        def set_pixformat(self, x): pass
        def _set_chn_fps(self, fps): pass
        def run(self): pass
        def stop(self): d['cleanup'].append('camera')

        def snapshot(self, timeout):
            assert timeout == 500
            if fail == 'camera':
                c.now += timeout
                d['timeouts'] += 1
                raise RuntimeError('timeout')
            d['frames'] += 1
            c.now += 2
            return NS(copy_to=lambda x: None)

    class Meter:
        def measure(self, frame):
            d['measurements'] += 1
            c.now += 54
            if d['frames'] == extra_at:
                c.now += 19355 - (150 if valid(d['frames']) else 60)
            return dict(status='ok' if valid(d['frames']) else 'touches_edge')

    class Model:
        version = 'test'

        def __init__(self, root):
            d['loads'] += 1

        def detect_health(self, frame):
            d['classifications'] += 1
            c.now += 90
            if fail == 'classifier':
                raise RuntimeError('inference')
            return dict(status='ok', score_unhealthy=0.1, label=0)

    class Logger:
        session = 'virtual'

        def __init__(self, root): pass
        def timing(self, *args): pass
        def flush_timing(self): pass

        def sample(self, *args):
            d['writes'].append(c.now)
            if fail == 'storage':
                raise OSError('storage')
            c.now += write_ms

    def release():
        d['releases'] += 1

    def media(name):
        return NS(init=lambda *a, **kw: None, ST7701=1, show_image=lambda x: c.sleep_ms(4),
                  deinit=lambda: d['cleanup'].append(name))

    hw = dict(Sensor=Camera, Display=media('display'), MediaManager=media('media'),
              GreenMeter=Meter, Logger=Logger, render=lambda *a: None,
              image=NS(Image=lambda *a: object(), RGB565=1), time=c,
              os=NS(EXITPOINT_ENABLE=1, EXITPOINT_ENABLE_SLEEP=2, exitpoint=stop),
              gc=NS(collect=lambda: None, mem_free=lambda: 0))
    mods = dict(classifier=NS(Classifier=Model), nncase_runtime=NS(shrink_memory_pool=release))
    with patch.dict(sys.modules, mods), patch.multiple(module, **hw), redirect_stdout(io.StringIO()):
        try:
            if preview_only:
                module.run(preview_only=True)
            else:
                module.run()
        except RuntimeError as exc:
            d['exit'] = str(exc)
    assert d['cleanup'] == ['camera', 'display', 'media']
    d['elapsed_ms'] = c.now
    d['wraps'] = (PERIOD - 125 + c.now) // PERIOD
    return d

def main():
    sys.path.insert(0, str(BOARD))
    assert (BOARD/'app.py').read_bytes() == (ROOT/'deploy/tomato/app.py').read_bytes()
    mocked = {'image': ModuleType('image'), 'media': ModuleType('media'),
              'media.sensor': NS(Sensor=None), 'media.display': NS(Display=None),
              'media.media': NS(MediaManager=None)}
    with patch.dict(sys.modules, mocked):
        base = importlib.import_module('app')
        guard = importlib.import_module('idle_guard')
        active = lambda i: True
        group = dict(
            original_idle=trial(base), guard_idle=trial(guard),
            preview=trial(guard, preview_only=True),
            original_stall=trial(base, 42000, extra_at=41),
            guard_stall=trial(guard, 42000, extra_at=21),
            original_active_stall=trial(base, 42000, active, extra_at=42),
            original_slow_write=trial(base, 52000, write_ms=19355),
            guard_slow_write=trial(guard, 52000, active, write_ms=19355),
            active=trial(guard, 65000, active),
            alternating=trial(guard, 60000, lambda i: i % 2 == 0),
            return_idle=trial(guard, 60000, lambda i: 5 <= i <= 17 or 34 <= i <= 37),
            camera_error=trial(guard, fail='camera'),
            sd_error=trial(guard, 60000, active, fail='storage'),
            inference_error=trial(guard, 60000, active, fail='classifier'))
    orig=group['original_idle']
    assert orig['writes'] == list(range(10060,3600000,10000))
    assert orig['loads']==1 and orig['frames']==14400 and orig['classifications']==0
    for k in ('preview','guard_idle','alternating'):
        r=group[k]
        assert r['exit']=='done' and r['loads']==r['classifications']==0 and not r['writes']
    assert group['preview']['measurements']==0
    assert group['guard_idle']['measurements']==7200
    assert group['guard_stall']['exit'].startswith('slow frame')
    assert group['original_stall']['writes'][:3]==[29355,29495,30245],group['original_stall']
    assert group['original_active_stall']['writes'][:3]==[10150,29755,30255]
    assert group['original_slow_write']['writes'][:2]==[10060,29475]
    assert len(group['guard_slow_write']['writes'])==len(group['sd_error']['writes'])==1
    assert group['camera_error']['timeouts']==3
    assert group['inference_error']['classifications']==1 and group['inference_error']['releases']==1
    assert group['return_idle']['loads']==group['return_idle']['releases']==2
    a=group['active']['writes']
    assert len(a)>=5 and all(y-x>=10080 for x,y in zip(a,a[1:]))
    for k,r in group.items():
        print(k,r['frames'],r['exit'],len(r['writes']),r['writes'][:4])
    dest=ROOT/'results/idle_guard'
    dest.mkdir(exist_ok=True)
    (dest/'timing.json').write_text(json.dumps(dict(
        R2_sha256=hashlib.sha256((BOARD/'app.py').read_bytes()).hexdigest(),
        simulated_tick_period=PERIOD,cases=group),indent=2),encoding='utf8')


if __name__=='__main__':
    main()



