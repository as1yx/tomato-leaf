FRAME_WIDTH = 640
FRAME_HEIGHT = 480
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 360
VIDEO_Y = 64
# Centered 320 px square on the single 640x360 stream. Offset into the LCD canvas.
ROI = (160, VIDEO_Y + 20, 320, 320)
INPUT_SIZE = 224

# Initial CanMV LAB ranges. Check them on the actual mat and leaves.
BLUE_LAB = (8, 88, -35, 100, -128, -15)
GREEN_LAB = (12, 95, -128, -8, 0, 127)
GLARE_LAB = (90, 100, -12, 12, -12, 12)
MIN_LEAF_PX = 756
MAX_LEAF_FRACTION = 0.92
EDGE_MARGIN = 2
MIN_EDGE_PX = 10
MAX_GLARE_FRACTION = 0.10
CAPTURE_FPS = 12
CAPTURE_TIMEOUT_MS = 500
TO_IDE = False

import math



def measure_counts(leaf_px, green_px, glare_px, edge_px, area):
    if leaf_px < MIN_LEAF_PX:
        return "too_small", None
    if leaf_px > MAX_LEAF_FRACTION * area:
        return "overfull", None
    if green_px > leaf_px or glare_px > leaf_px:
        return "segmentation_invalid", None
    if edge_px >= MIN_EDGE_PX:
        return "touches_edge", None
    if glare_px >= MAX_GLARE_FRACTION * leaf_px:
        return "glare", None
    return "ok", 100.0 * green_px / leaf_px


def health_result(outputs, threshold, output_type="logits"):
    if len(outputs) != 2:
        raise ValueError("expected two outputs")
    healthy, unhealthy = float(outputs[0]), float(outputs[1])
    if not math.isfinite(healthy) or not math.isfinite(unhealthy):
        raise ValueError("non-finite model output")
    if output_type == "logits":
        peak = max(healthy, unhealthy)
        healthy, unhealthy = math.exp(healthy - peak), math.exp(unhealthy - peak)
        unhealthy /= healthy + unhealthy
    elif output_type != "probabilities" or not (
        0 <= healthy <= 1 and 0 <= unhealthy <= 1 and abs(healthy + unhealthy - 1) < 0.01
    ):
        raise ValueError("invalid model output type or probability pair")
    return {
        "label": int(unhealthy >= threshold),
        "score_unhealthy": unhealthy,
        "status": "ok",
    }


def detect_wilting(image):
    return None


def detect_pest(image):
    return None

import image



def white_pixels(mask, roi):
    _, _, width, height = roi
    bins = mask.get_histogram(roi=roi, l_bins=2, a_bins=2, b_bins=2).l_bins()
    return int(bins[1] * width * height + 0.5)


class GreenMeter:
    def __init__(self):
        _, _, self.width, self.height = ROI
        self.box = (0, 0, self.width, self.height)
        self.inner = (EDGE_MARGIN, EDGE_MARGIN, self.width - 2 * EDGE_MARGIN,
                      self.height - 2 * EDGE_MARGIN)
        self.area = self.width * self.height
        self.leaf = image.Image(self.width, self.height, image.RGB565)
        self.work = image.Image(self.width, self.height, image.RGB565)

    def measure(self, frame):
        self.leaf.draw_image(frame, 0, 0, roi=ROI)
        self.leaf.binary([BLUE_LAB], invert=True)
        # The foreground is the union of the non-blue connected regions.
        # Counting the mask itself retains interior holes and yellow/brown pixels.
        leaf_px = white_pixels(self.leaf, self.box)
        if leaf_px < MIN_LEAF_PX:
            return dict(status='too_small', green_pct=None, leaf_px=None, green_px=None)
        if leaf_px > MAX_LEAF_FRACTION * self.area:
            return dict(status='overfull', green_pct=None, leaf_px=None, green_px=None)
        edge_px = leaf_px - white_pixels(self.leaf, self.inner)
        if edge_px >= MIN_EDGE_PX:
            return dict(status='touches_edge', green_pct=None, leaf_px=None, green_px=None)

        self.work.draw_image(frame, 0, 0, roi=ROI)
        self.work.binary([GREEN_LAB])
        self.work.b_and(self.leaf)
        green_px = white_pixels(self.work, self.box)

        self.work.draw_image(frame, 0, 0, roi=ROI)
        self.work.binary([GLARE_LAB])
        self.work.b_and(self.leaf)
        glare_px = white_pixels(self.work, self.box)

        status, green_pct = measure_counts(leaf_px, green_px, glare_px, edge_px, self.area)
        return dict(status=status, green_pct=green_pct,
                    leaf_px=leaf_px if status == 'ok' else None,
                    green_px=green_px if status == 'ok' else None)

"""Shared by the CanMV candidate and the PC simulator. No startup side effects."""

FRAME_LIMIT = 2000
PREVIEW_MS = 500
HEALTH_MS = 1000
PAIR_MS = 3000
STABLE_PAIR_MS = 11000
GATE = 0.38
LESION = 0.50


class SlowFrame(RuntimeError):
    pass


def check_duration(clock, start):
    elapsed = clock.ticks_diff(clock.ticks_ms(), start)
    if not 0 <= elapsed <= FRAME_LIMIT:
        raise SlowFrame('slow frame or invalid clock')
    return elapsed


class Guard:
    def __init__(self, io, clock):
        self.io = io
        self.clock = clock
        self.disabled = 0
        self.good = self.rejected = 0
        self.last = self.reference = None
        self.earliest = 0
        self.next_infer = 0
        self.elapsed = 0
        self.tick = clock.ticks_ms()

    def advance(self):
        now = self.clock.ticks_ms()
        dt = self.clock.ticks_diff(now, self.tick)
        if dt < 0:
            raise RuntimeError('invalid clock interval')
        self.tick = now
        self.elapsed += dt
        return now

    def invalid(self):
        self.good = 0
        self.last = self.reference = None
        self.next_infer = self.earliest
        self.rejected = min(6, self.rejected + 1)
        if self.rejected == 6:
            self.io.release()

    def classify(self, frame, start):
        # Store scalar scores only. Never retain an output view owned by a KPU.
        gate = lesion = None
        try:
            self.io.prepare(frame)
            check_duration(self.clock, start)
            if not self.io.active:
                self.io.load(1)
                check_duration(self.clock, start)
            gate = self.io.score()
            if not 0 <= gate <= 1:
                raise ValueError('invalid gate')
        except SlowFrame:
            raise
        except Exception as exc:
            print('health disabled', exc)
            self.disabled = 1
        if self.disabled == 1:
            self.io.release()
            return ('unavailable', None, None)
        check_duration(self.clock, start)
        if gate < GATE:
            return ('healthy', gate, None)
        if self.disabled == 2:
            return ('unhealthy', gate, None)
        # Drop the first KPU but retain the same unmodified model input tensor.
        self.io.unload()
        check_duration(self.clock, start)
        try:
            self.io.load(2)
            check_duration(self.clock, start)
            lesion = self.io.score()
            if not 0 <= lesion <= 1:
                raise ValueError('invalid lesion score')
        except SlowFrame:
            raise
        except Exception as exc:
            print('symptom classifier disabled', exc)
            self.disabled = 2
        self.io.unload()
        if self.disabled == 2:
            return ('unhealthy', gate, None)
        return ('lesion' if lesion >= LESION else 'wilt', gate, lesion)

    def process(self, frame, metrics, start):
        if metrics['status'] != 'ok':
            self.invalid()
            return ('reframe', None, None), False
        self.rejected = 0
        self.good = min(2, self.good + 1)
        if self.disabled == 1:
            return ('unavailable', None, None), False
        # Area and greenness only control cadence. They never supply a new label.
        area = metrics.get('leaf_px')
        green = metrics.get('green_pct')
        comparable = area is not None and green is not None
        if self.reference is not None:
            old_area, old_green = self.reference
            if (not comparable or abs(area - old_area) > old_area * 0.05
                    or abs(green - old_green) > 3.0):
                self.reference = self.last = None
                self.next_infer = self.earliest
        if self.good < 2 or self.elapsed < self.next_infer:
            return self.last or ('waiting', None, None), False
        previous = self.last
        self.last = self.classify(frame, start)
        check_duration(self.clock, start)
        gap = PAIR_MS if self.last[0] in ('wilt', 'lesion') else HEALTH_MS
        self.earliest = self.elapsed + gap
        self.next_infer = self.earliest
        if (gap == PAIR_MS and previous is not None and previous[0] == self.last[0]
                and comparable and self.reference is not None):
            self.next_infer = self.elapsed + STABLE_PAIR_MS
        self.reference = (area, green) if comparable else None
        return self.last, True


def run_loop(io, clock, preview_only=False):
    """Hardware initialization and final camera cleanup belong to the caller."""
    guard = Guard(io, clock)
    failures = 0
    try:
        while io.running():
            start = guard.advance()
            try:
                frame = io.capture(CAPTURE_TIMEOUT_MS)
                if frame is None:
                    raise RuntimeError('empty capture')
            except RuntimeError:
                guard.invalid()
                failures += 1
                if failures >= 3:
                    raise RuntimeError('camera timeout limit')
                clock.sleep_ms(250)
                continue
            failures = 0
            check_duration(clock, start)
            if preview_only:
                io.display(frame, None, None, False)
                check_duration(clock, start)
            else:
                metrics = io.measure(frame)
                check_duration(clock, start)
                result, fresh = guard.process(frame, metrics, start)
                io.display(frame, metrics, result, fresh)
                check_duration(clock, start)
            frame = None
            io.collect()
            spent = clock.ticks_diff(clock.ticks_ms(), start)
            if spent < 0:
                raise RuntimeError('invalid cycle duration')
            clock.sleep_ms(max(50, PREVIEW_MS - spent))
    finally:
        io.release()


"""Manual CanMV candidate. This module has no startup, serial or install code."""
import gc
import os
import time
import image

from media.sensor import Sensor
from media.display import Display
from media.media import MediaManager

NAMES = {'healthy': '健康', 'wilt': '枯萎', 'lesion': '病变', 'reframe': '请重新取景',
         'waiting': '等待稳定', 'unhealthy': '非健康 · 细分失败', 'unavailable': '识别不可用'}
MODELS = ('t3627cfcbc5fb_health.kmodel', 't3627cfcbc5fb_wilt.kmodel')
SIZES = (1775912, 1690440)


class Input:
    """Retain a single AI2D destination until both classifiers have consumed it."""
    def __init__(self, nn):
        from ulab import numpy as np
        self.rgb = image.Image(ROI[2], ROI[3], image.RGB888)
        self.storage = self.rgb.bytearray()
        self.pixels = self.rgb.to_numpy_ref()
        self.chw = np.zeros((1, 3, ROI[3], ROI[2]), dtype=np.uint8)
        self.out = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.uint8)
        self.tensor = nn.from_numpy(self.out)
        self.ai = nn.ai2d()
        fmt = nn.ai2d_format.NCHW_FMT
        self.ai.set_dtype(fmt, fmt, np.uint8, np.uint8)
        self.ai.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
        self.resize = self.ai.build(list(self.chw.shape), list(self.out.shape))

    def prepare(self, frame, nn):
        frame.to_rgb888(roi=ROI, alloc=image.ALLOC_REF, data=self.storage)
        for ch in range(3):
            self.chw[0, ch, :, :] = self.pixels[:, :, ch]
        self.resize.run(nn.from_numpy(self.chw), self.tensor)


class PairIO:
    def __init__(self, sensor, directory, preview_only=False):
        self.sensor = sensor
        self.frame = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB565)
        self.meter = None if preview_only else GreenMeter()
        self.directory = directory
        self.nn = self.inputs = self.kpu = None
        self.active = 0

    def running(self):
        os.exitpoint()
        return True

    def capture(self, timeout):
        captured = self.sensor.snapshot(timeout=timeout)
        if captured is None:
            return None
        if captured.width() != VIDEO_WIDTH or captured.height() != VIDEO_HEIGHT:
            raise ValueError('unexpected camera dimensions')
        # Keep the original aspect ratio and never annotate a camera buffer.
        self.frame.draw_image(captured, 0, VIDEO_Y)
        return self.frame

    def measure(self, frame):
        return self.meter.measure(frame)

    def prepare(self, frame):
        if self.inputs is None:
            import nncase_runtime as nn
            self.nn = nn
            self.inputs = Input(nn)
        self.inputs.prepare(frame, self.nn)

    def load(self, stage):
        if self.active or self.kpu is not None or stage not in (1, 2):
            raise RuntimeError('invalid model switch')
        path = self.directory + '/' + MODELS[stage - 1]
        if os.stat(path)[6] != SIZES[stage - 1]:
            raise ValueError('model size mismatch')
        self.kpu = self.nn.kpu()
        self.kpu.load_kmodel(path)
        if self.kpu.inputs_size() != 1 or self.kpu.outputs_size() != 1:
            raise ValueError('unexpected model signature')
        self.active = stage

    def score(self):
        self.kpu.set_input_tensor(0, self.inputs.tensor)
        self.kpu.run()
        values = self.kpu.get_output_tensor(0).to_numpy().flatten()
        cutoff = GATE if self.active == 1 else LESION
        return health_result(values, cutoff)['score_unhealthy']

    def unload(self):
        if self.kpu is not None:
            self.kpu = None
            self.active = 0
            gc.collect()

    def release(self):
        self.unload()
        if self.nn is not None:
            self.inputs = None
            gc.collect()
            self.nn.shrink_memory_pool()
            self.nn = None

    def collect(self):
        gc.collect()

    def display(self, frame, metrics, result, fresh):
        if result is not None:
            label, gate, lesion = result
            text = NAMES[label]
            if not fresh and gate is not None:
                text = '上次 ' + text
            white = (240, 245, 240)
            dark = (18, 25, 21)
            color = (144, 242, 167) if label == 'healthy' else (255, 200, 114)
            frame.draw_rectangle(ROI, color=color, thickness=2)
            frame.draw_rectangle(0, 0, FRAME_WIDTH, VIDEO_Y, color=dark, fill=True)
            frame.draw_string_advanced(12, 3, 24, text, color=color)
            if gate is not None:
                line = '非健康 %.3f' % gate
                if lesion is not None:
                    line += '    病变 %.3f' % lesion
                frame.draw_string_advanced(12, 32, 20, line, color=white)
            frame.draw_rectangle(0, VIDEO_Y + VIDEO_HEIGHT, FRAME_WIDTH, FRAME_HEIGHT - VIDEO_Y - VIDEO_HEIGHT, color=dark, fill=True)
            line = '绿度 --    投影 --'
            if metrics['green_pct'] is not None:
                line = '绿度 %.1f%%    投影 %d px' % (metrics['green_pct'], metrics['leaf_px'])
            frame.draw_string_advanced(12, 438, 22, line, color=white)
        Display.show_image(frame)


def run(directory, preview_only=False):
    """Run using the two uniquely named models in the specified folder."""
    display_ready = media_ready = running = False
    io = sensor = None
    try:
        os.exitpoint(os.EXITPOINT_ENABLE)
        sensor = Sensor(width=1280, height=960)
        sensor.reset()
        sensor.set_framesize(w=VIDEO_WIDTH, h=VIDEO_HEIGHT)
        sensor.set_pixformat(Sensor.RGB565)
        sensor._set_chn_fps(fps=CAPTURE_FPS)
        Display.init(Display.ST7701, width=FRAME_WIDTH, height=FRAME_HEIGHT, to_ide=TO_IDE)
        display_ready = True
        MediaManager.init()
        media_ready = True
        sensor.run()
        running = True
        io = PairIO(sensor, directory, preview_only)
        run_loop(io, time, preview_only=preview_only)
    except KeyboardInterrupt:
        pass
    finally:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        io = None
        try:
            if running:
                sensor.stop()
        finally:
            try:
                if display_ready:
                    Display.deinit()
            finally:
                if media_ready:
                    time.sleep_ms(100)
                    MediaManager.deinit()

