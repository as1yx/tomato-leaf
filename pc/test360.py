"""Virtual-clock tests of the same scheduler used in pair_runtime. No device access."""
from collections import Counter
import json
from .guarded_sim import Clock
from .pack360 import OUT
from pair_guard import run_loop, SlowFrame
from .pack360 import make
import ast
from types import SimpleNamespace
module=ast.parse(next(v for k,v in make().items() if k.endswith('.py') and 'manual' not in k))
module.body=[n for n in module.body if (isinstance(n,ast.Assign) or
     isinstance(n, (ast.ClassDef,ast.FunctionDef)) and n.name in {'Guard','SlowFrame','check_duration','run_loop'})]
tmp={}
exec(compile(module,'bundle','exec'),tmp)
run_loop,SlowFrame=tmp['run_loop'],tmp['SlowFrame']


class Rig:
    def __init__(self, fault='', frames=7200, kind='idle'):
        self.clock = Clock()
        self.fault = fault
        self.n = frames
        self.kind = kind
        self.active = 0
        self.frame = 0
        self.data = None
        self.c = Counter()
        self.logs = []
        self.routed = []
        self.labels = []

    def running(self):
        return self.frame < self.n

    def capture(self, timeout):
        self.frame += 1
        self.clock.now += 2
        if self.fault == 'timeout':
            self.clock.now += timeout
            return None
        if self.fault == 'interrupt' and self.frame == 5:
            raise KeyboardInterrupt
        return self.frame

    def measure(self, frame):
        self.c['measure'] += 1
        self.clock.now += 54
        if self.fault == 'stall' and frame == 21:
            self.clock.now += 19355
        ok = self.kind != 'idle'
        if self.kind == 'flicker':
            ok = frame % 2 == 0
        if self.kind == 'switch':
            ok = frame % 20 in (1, 2, 3, 4, 12, 13)
        if self.kind == 'changing':
            return {'status':'ok','leaf_px':30000 if (frame//6)%2 else 40000,'green_pct':40}
        return {'status': 'ok' if ok else 'touches_edge', 'leaf_px':30000, 'green_pct':50}

    def prepare(self, frame):
        self.data = frame
        self.c['prepare'] += 1

    def load(self, stage):
        assert not self.active
        self.active = stage
        self.c['load%d'%stage] += 1
        self.clock.now += 100
        if self.fault == 'slow_load%d'%stage:
            self.clock.now += 3000
        if self.fault == 'load%d'%stage:
            raise OSError('missing model')

    def score(self):
        assert self.data == self.frame and self.active in (1, 2)
        k = 'score%d'%self.active
        self.c[k] += 1
        self.clock.now += 85
        if self.fault == k:
            raise RuntimeError('inference failure')
        if self.fault == 'bad%d'%self.active:
            return float('nan')
        if self.active == 1:
            if self.kind == 'healthy' or (self.kind == 'switch' and self.frame%20 < 5):
                return 0.12
            return 0.38
        self.routed.append(self.clock.now)
        return 0.50 if self.kind == 'lesion' else 0.49

    def unload(self):
        if self.active:
            self.c['unload%d'%self.active] += 1
            self.active = 0

    def release(self):
        self.unload()
        if self.data is not None:
            self.c['free_inputs'] += 1
            self.data = None

    def display(self, frame, metrics, result, fresh):
        self.c['display'] += 1
        self.clock.now += 4
        if result is None:
            return
        if metrics['status'] != 'ok':
            assert result == ('reframe', None, None) and not fresh
        if self.kind == 'switch' and frame%20 in (1,12):
            assert result[0] == 'waiting'
        if fresh:
            self.c['fresh'] += 1
            self.labels.append(result[0])

    def log(self, *args):
        raise AssertionError('unexpected storage call')

    def collect(self):
        pass


def main():
    results = {}
    def test(name, kind, frames=120, fault='', expected='done', preview=False):
        r = Rig(fault, frames, kind)
        status = 'done'
        try:
            run_loop(r, r.clock, preview_only=preview)
        except (RuntimeError, KeyboardInterrupt) as exc:
            status = type(exc).__name__
            if isinstance(exc, RuntimeError) and not isinstance(exc,SlowFrame):
                assert str(exc)=='camera timeout limit'
        assert status == expected, (name,status)
        assert not r.active and r.data is None
        for i in (1,2):
            assert r.c['load%d'%i] == r.c['unload%d'%i]
        results[name] = dict(status=status, frames=r.frame, calls=dict(r.c), samples=len(r.logs),
                             virtual_ms=r.clock.now, wraps=(r.clock.now+65411)//65536,
                             outputs=dict(Counter(r.labels)))
        return r

    for kind in ('idle','flicker','preview'):
        r = test(kind,kind,7200,preview=kind=='preview')
        assert r.clock.now == 3600000 and r.c['display']==7200
        assert r.c['load1']==0 and not r.logs
        assert r.c['measure']==(0 if kind=='preview' else 7200)
    r=test('healthy','healthy',7200)
    assert r.c['load1']==1 and r.c['load2']==0 and r.c['score1']==3600
    assert set(r.labels)=={'healthy'} and not r.logs
    for kind in ('wilt','lesion'):
        r=test(kind,kind,7200)
        assert set(r.labels)=={kind} and r.c['load1']==r.c['load2'] < 340
        assert min(b-a for a,b in zip(r.routed,r.routed[1:]))>=3000
    r=test('changing','changing',7200)
    assert 1150 <= len(r.routed) <= 1200
    assert min(b-a for a,b in zip(r.routed,r.routed[1:]))>=3000
    r=test('switch','switch',7200)
    assert set(r.labels)=={'healthy','wilt'} and r.c['free_inputs']==720
    for frames in (20,21,22,40,41,42):
        r=test('boundary_'+str(frames),'healthy',frames)
        assert not r.logs and r.c['display']==frames
    for stem in ('bad','score','load'):
        for stage in (1,2):
            fault=stem+str(stage)
            r=test(fault,'lesion',fault=fault)
            assert not r.logs and r.c['display']==120 and r.c['load%d'%stage]==1
            assert set(r.labels)==({'unavailable'} if stage==1 else {'unhealthy'})
    for stage in (1,2):
        f='slow_load%d'%stage
        r=test(f,'lesion',fault=f,expected='SlowFrame')
        assert not r.c['score%d'%stage] and not r.logs
    r=test('stall','idle',fault='stall',expected='SlowFrame')
    assert r.frame==21 and not r.logs
    assert test('timeout','idle',fault='timeout',expected='RuntimeError').frame==3
    test('interrupt','healthy',fault='interrupt',expected='KeyboardInterrupt')
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'stress.json').write_text(json.dumps(results,indent=2))
    print('PASS',len(results),'cases')
    for k in ('idle','healthy','lesion','changing','switch'):
        print(k, results[k])


if __name__ == '__main__':
    main()

