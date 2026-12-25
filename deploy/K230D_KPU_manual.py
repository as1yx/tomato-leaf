"""Run in CanMV IDE with the four Pair360 files already in /sdcard."""
import gc
import sys
import time
import image

if '/sdcard' not in sys.path:
    sys.path.insert(0, '/sdcard')
import t3627cfcbc5fb as app


PREVIEW_INTERVAL = 100
MEASURE_INTERVAL = 250
# Accept dimmer and more cyan blue boards. Keep neutral, yellow and green
# pixels in the foreground. Reject an occupied edge band at 4% coverage.
BOARD_BLUE = (4, 96, -60, 110, -128, -6)
EDGE_FRACTION = 0.04
FRAMING_HINTS = {
    'overfull': '蓝底不足，请拉远或补光',
    'touches_edge': '请将叶片居中，四边留蓝',
    'too_small': '请放入叶片或靠近',
    'glare': '反光过强，请调整角度',
    'segmentation_invalid': '请调整背景与光照',
}
OriginalInput = app.Input
OriginalIO = app.PairIO
original_loop = app.run_loop


class PackedInput:
    """AI2D converts packed RGB to NCHW and resizes the same crop in one pass."""
    def __init__(self, nn):
        from ulab import numpy as np
        w, h = app.ROI[2:]
        self.rgb = image.Image(w, h, image.RGB888)
        self.storage = self.rgb.bytearray()
        self.shape = (1, h, w, 3)
        self.out = np.zeros((1, 3, app.INPUT_SIZE, app.INPUT_SIZE), dtype=np.uint8)
        self.tensor = nn.from_numpy(self.out)
        self.ai = nn.ai2d()
        fmt = nn.ai2d_format
        self.ai.set_dtype(fmt.RGB_packed, fmt.NCHW_FMT, np.uint8, np.uint8)
        self.ai.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
        self.resize = self.ai.build(list(self.shape), list(self.out.shape))

    def prepare(self, frame, nn):
        frame.to_rgb888(roi=app.ROI, alloc=image.ALLOC_REF, data=self.storage)
        # Recreate the tensor after each capture. Some buffers are copied by from_numpy.
        pixels = self.rgb.to_numpy_ref().reshape(self.shape)
        self.resize.run(nn.from_numpy(pixels), self.tensor)


class FastIO(OriginalIO):
    def __init__(self, sensor, directory, preview_only=False):
        super().__init__(sensor, directory, preview_only)
        self.packed = True
        self.load_ms = [0, 0, 0]
        self.score_ms = [0, 0, 0]
        self.measures = 0

    def measure(self, frame):
        info = super().measure(frame)
        reason = info['status']
        if reason in FRAMING_HINTS:
            app.NAMES['reframe'] = FRAMING_HINTS[reason]
        self.measures += 1
        if self.measures % 8 == 1 and reason in ('overfull', 'touches_edge', 'too_small'):
            mask = self.meter.leaf
            count = app.white_pixels(mask, self.meter.box)
            edge = count - app.white_pixels(mask, self.meter.inner)
            print('FRAMING', reason, count, edge)
            if hasattr(frame, 'get_statistics'):
                x, y, w, h = app.ROI
                corners = []
                for u in (x, x+w-12):
                    for v in (y, y+h-12):
                        stats = frame.get_statistics(roi=(u,v,12,12))
                        corners.append((stats.l_mean(), stats.a_mean(), stats.b_mean()))
                print('CORNER_LAB', corners)
        return info

    def prepare(self, frame):
        start = time.ticks_ms()
        self.prepare_ms = -1
        self.load_ms[1] = self.load_ms[2] = 0
        self.score_ms[1] = self.score_ms[2] = 0
        if self.inputs is None:
            import nncase_runtime as nn
            self.nn = nn
        if self.packed:
            try:
                if self.inputs is None:
                    self.inputs = PackedInput(self.nn)
                self.inputs.prepare(frame, self.nn)
            except (AttributeError, ValueError, TypeError, RuntimeError, OSError, MemoryError) as error:
                print('AI2D packed fallback', error)
                self.packed = False
                self.inputs = None
        if not self.packed:
            if self.inputs is None:
                gc.collect()
                self.inputs = OriginalInput(self.nn)
            self.inputs.prepare(frame, self.nn)
        self.prepare_ms = time.ticks_diff(time.ticks_ms(), start)

    def load(self, stage):
        start = time.ticks_ms()
        super().load(stage)
        self.load_ms[stage] = time.ticks_diff(time.ticks_ms(), start)

    def score(self):
        start = time.ticks_ms()
        value = super().score()
        self.score_ms[self.active] = time.ticks_diff(time.ticks_ms(), start)
        return value


def fast_loop(io, clock, preview_only=False):
    guard = app.Guard(io, clock)
    failures = 0
    next_measure = next_gc = 0
    metrics = result = None
    try:
        while io.running():
            start = guard.advance()
            try:
                frame = io.capture(app.CAPTURE_TIMEOUT_MS)
                if frame is None:
                    raise RuntimeError('empty capture')
            except RuntimeError:
                guard.invalid()
                next_measure = guard.elapsed
                failures += 1
                if failures >= 3:
                    raise RuntimeError('camera timeout limit')
                clock.sleep_ms(250)
                continue
            failures = 0
            app.check_duration(clock, start)
            fresh = False
            if not preview_only and guard.elapsed >= next_measure:
                metrics = io.measure(frame)
                next_measure = guard.elapsed + MEASURE_INTERVAL
                app.check_duration(clock, start)
                # Only a new measurement can advance the stability gate or trigger KPU.
                result, fresh = guard.process(frame, metrics, start)
            if fresh and hasattr(io, 'prepare_ms'):
                print('PROFILE_MS', io.prepare_ms, io.load_ms[1], io.score_ms[1],
                      io.load_ms[2], io.score_ms[2])
            io.display(frame, metrics, result, fresh)
            frame = None
            if fresh or guard.elapsed >= next_gc:
                io.collect()
                next_gc = guard.elapsed + 500
            app.check_duration(clock, start)
            spent = clock.ticks_diff(clock.ticks_ms(), start)
            clock.sleep_ms(max(1, PREVIEW_INTERVAL - spent))
    finally:
        io.release()


def run():
    old_blue, old_edge = app.BLUE_LAB, app.MIN_EDGE_PX
    old_hint = app.NAMES['reframe']
    w, h = app.ROI[2:]
    margin = 2 * app.EDGE_MARGIN
    band = w*h - (w-margin)*(h-margin)
    app.BLUE_LAB = BOARD_BLUE
    app.MIN_EDGE_PX = int(band * EDGE_FRACTION + 0.999)
    app.PairIO = FastIO
    app.run_loop = fast_loop
    try:
        app.run('/sdcard')
    finally:
        app.BLUE_LAB, app.MIN_EDGE_PX = old_blue, old_edge
        app.NAMES['reframe'] = old_hint
        app.PairIO = OriginalIO
        app.run_loop = original_loop


if __name__ == '__main__':
    run()
