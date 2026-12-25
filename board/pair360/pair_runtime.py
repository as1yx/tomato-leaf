"""Manual CanMV candidate. This module has no startup, serial or install code."""
import gc
import os
import time
import image

from media.sensor import Sensor
from media.display import Display
from media.media import MediaManager
from meter import GreenMeter
from decision import health_result
from pair_guard import GATE, LESION, run_loop
from settings import FRAME_WIDTH, FRAME_HEIGHT, INPUT_SIZE, ROI, TO_IDE, CAPTURE_FPS, VIDEO_WIDTH, VIDEO_HEIGHT, VIDEO_Y

NAMES = {'healthy': '健康', 'wilt': '枯萎', 'lesion': '病变', 'reframe': '请重新取景',
         'waiting': '等待稳定', 'unhealthy': '非健康 · 细分失败', 'unavailable': '识别不可用'}
MODELS = ('stage1/tomato.kmodel', 'stage2/symptoms.kmodel')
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
    """The caller must pass an independent folder containing stage1/ and stage2/."""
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

