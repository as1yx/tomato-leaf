"""PC only: real UINT8 simulation plus regression against saved per-image scores."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from .common import crop_rgb, load_rgb, model_input, manifest
from pair_guard import run_loop, GATE, LESION

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/pair_no_log'
SOURCES = [ROOT/'results/lamp/quantized', ROOT/'results/wilt/uint8']


class Clock:
    now = 0
    period = 65536

    def ticks_ms(self):
        return (self.now - 125) % self.period

    def ticks_diff(self, a, b):
        return (a - b + self.period // 2) % self.period - self.period // 2

    def sleep_ms(self, n):
        assert 0 < n <= 1000
        self.now += n


class Simulation:
    def __init__(self, clock, sequence, real=False):
        self.clock = clock
        self.sequence = sequence
        self.real = real
        self.active = 0
        self.index = 0
        self.data = None
        self.events = []
        self.predictions = []
        self.writes = []
        self.displays = 0

    def running(self):
        return self.index < len(self.sequence)

    def capture(self, timeout):
        assert timeout == 500
        self.clock.now += 2
        row = self.sequence[self.index]
        self.index += 1
        return row

    def measure(self, frame):
        self.clock.now += 54
        return {'status': 'ok' if frame else 'too_small'}

    def prepare(self, frame):
        self.row = frame
        self.data = model_input(crop_rgb(load_rgb(ROOT/frame['image']))).tobytes()
        assert hashlib.sha256(self.data).hexdigest() == frame['input_sha256']
        self.first_data = self.data

    def load(self, stage):
        assert not self.active and stage in (1, 2)
        self.active = stage
        self.events.append('load%d' % stage)
        self.clock.now += 120

    def score(self):
        assert self.active and self.first_data is self.data
        self.events.append('score%d' % self.active)
        self.clock.now += 90
        key = 'uint8_gate' if self.active == 1 else 'uint8_lesion_when_routed'
        expected = float(self.row[key])
        if not self.real:
            return expected
        # Each worker loads the real KModel, runs nncase and exits before the next.
        with tempfile.TemporaryDirectory() as work:
            proc = subprocess.run(
                [sys.executable, str(ROOT/'pc/wilt_pair_demo.py'), '--stage', str(self.active)],
                input=self.data, stdout=subprocess.PIPE, cwd=work, check=True, timeout=120)
        score, threshold = json.loads(proc.stdout.splitlines()[-1])
        assert threshold == (GATE if self.active == 1 else LESION)
        assert abs(expected - score) < 1e-6, (score, expected)
        print('real', self.row['source'], self.active, score, flush=True)
        return score

    def unload(self):
        if self.active:
            self.events.append('unload%d' % self.active)
            self.active = 0

    def release(self):
        self.unload()
        self.data = self.first_data = None

    def display(self, frame, metrics, result, fresh):
        self.displays += 1
        self.clock.now += 4
        if not frame:
            assert result[0] == 'reframe' and not fresh
        if fresh:
            assert result[0] == frame['uint8_output'], result
            self.predictions.append(dict(image=frame['image'], truth=frame['truth'],
                                         output=result[0], gate=result[1], lesion=result[2]))

    def log(self, *args):
        raise AssertionError('unexpected storage call')

    def collect(self):
        pass


def configure():
    packages = Path(sys.prefix) / 'Lib/site-packages'
    os.environ['DOTNET_ROOT'] = str(ROOT/'data/compiler/dotnet7')
    os.environ['NNCASE_PLUGIN_PATH'] = str(packages/'nncase/modules/kpu')
    os.environ['PATH'] = os.pathsep.join([os.environ['DOTNET_ROOT'], str(packages), os.environ['PATH']])
    os.environ['OMP_NUM_THREADS'] = '1'


def run(real):
    configure()
    for index, folder in enumerate(SOURCES):
        name = ('tomato.kmodel','symptoms.kmodel')[index]
        meta = json.loads((folder/'model.json').read_text(encoding='utf8'))
        assert meta['threshold'] == (GATE, LESION)[index]
        assert meta['input_shape'] == [1,3,224,224] and meta['output_type'] == 'logits'
        assert meta['quantization']['weights'] == meta['quantization']['data'] == 'uint8'
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == meta['kmodel_sha256']
        if index:
            assert meta['classes'] == ['wilt','lesion']
        else:
            assert meta['labels'] == {'0':'健康','1':'非健康'}
    rows = manifest(SOURCES[1]/'paired.csv')
    if real:
        rows = [next(r for r in rows if r['truth']==k and r['uint8_ok']=='1')
                for k in ('healthy', 'wilt', 'lesion')]
    seq = [{}] * 6
    for row in rows:
        seq.extend([row, row] + [{}] * 6)
    clk = Clock()
    io = Simulation(clk, seq, real)
    run_loop(io, clk)
    n = len(rows)
    routed = sum(int(r['routed']) for r in rows)
    assert not io.active and io.data is None
    assert io.events.count('score1') == n and io.events.count('score2') == routed
    assert len(io.predictions) == n and not io.writes
    summary = dict(mode='nncase' if real else 'saved_scores', images=n, routed=routed,
                   correct=sum(p['truth']==p['output'] for p in io.predictions),
                   agreement=n, frames=io.displays, writes=len(io.writes))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/(summary['mode']+'.json')).write_text(json.dumps(dict(
        summary=summary, events=io.events, predictions=io.predictions), indent=2), encoding='utf8')
    print(summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--real',action='store_true')
    run(p.parse_args().real)

