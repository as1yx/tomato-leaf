"""Offline R2 loop candidate. Importing this module never starts the camera."""
import gc
import os
import time
import image
from app import Sensor, Display, MediaManager, GreenMeter, Logger, render
from settings import FRAME_WIDTH, FRAME_HEIGHT, ROOT, TO_IDE, CAPTURE_FPS
from settings import LOG_INTERVAL_MS, CAPTURE_TIMEOUT_MS


def release_pool():
    gc.collect()
    import nncase_runtime as nn
    nn.shrink_memory_pool()


def run(preview_only=False, enable_log=True):
    """Preview bypasses both analysis and storage. Normal mode uses the R2 classifier."""
    sensor = captured = frame = meter = logger = model = None
    display_ready = media_ready = running = pool_used = False
    try:
        os.exitpoint(os.EXITPOINT_ENABLE)
        sensor = Sensor(width=1280, height=960)
        sensor.reset()
        sensor.set_framesize(Sensor.VGA)
        sensor.set_pixformat(Sensor.RGB565)
        sensor._set_chn_fps(fps=CAPTURE_FPS)
        Display.init(Display.ST7701, width=FRAME_WIDTH, height=FRAME_HEIGHT, to_ide=TO_IDE)
        display_ready = True
        MediaManager.init()
        media_ready = True
        sensor.run()
        running = True
        frame = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB565)
        if not preview_only:
            meter = GreenMeter()
            if enable_log:
                logger = Logger(ROOT)
        last_tick = time.ticks_ms()
        elapsed = last_write_end = 0
        good = rejected = timeouts = 0
        log_failed = classifier_failed = False
        while True:
            os.exitpoint()
            start = time.ticks_ms()
            delta = time.ticks_diff(start, last_tick)
            if delta < 0:
                raise RuntimeError('invalid clock interval')
            elapsed += delta
            last_tick = start
            try:
                captured = sensor.snapshot(timeout=CAPTURE_TIMEOUT_MS)
                if captured is None:
                    raise RuntimeError('empty capture')
            except RuntimeError:
                good = 0
                timeouts += 1
                if timeouts >= 3:
                    raise RuntimeError('camera timeout limit')
                time.sleep_ms(250)
                continue
            timeouts = 0
            captured.copy_to(frame)
            captured = None
            interval = 500
            if not preview_only:
                metrics = meter.measure(frame)
                health = dict(label=None, score_unhealthy=None, status='reframe')
                if metrics['status'] != 'ok':
                    good = 0
                    rejected = min(6, rejected + 1)
                    if rejected == 6 and model is not None:
                        model = None
                        release_pool()
                        pool_used = False
                else:
                    rejected = 0
                    good = min(2, good + 1)
                    if good == 2:
                        interval = 1000
                        health['status'] = 'model_unavailable'
                        if not classifier_failed:
                            try:
                                if model is None:
                                    from classifier import Classifier
                                    pool_used = True
                                    model = Classifier(ROOT)
                                health = model.detect_health(frame)
                            except Exception as error:
                                classifier_failed = True
                                model = None
                                print('classifier disabled', error)
                            if classifier_failed and pool_used:
                                release_pool()
                                pool_used = False
                render(frame, metrics, health, log_failed)
            Display.show_image(frame)
            latency = time.ticks_diff(time.ticks_ms(), start)
            if latency < 0 or latency > 2000:
                raise RuntimeError('slow frame returned, stopping before storage')
            if logger is not None and health['status'] == 'ok' and not log_failed:
                logger.timing(elapsed // 1000, latency)
                if elapsed - last_write_end >= LOG_INTERVAL_MS:
                    before = time.ticks_ms()
                    try:
                        logger.sample(elapsed // 1000, metrics, health, model, latency)
                    except OSError:
                        log_failed = True
                    after = time.ticks_ms()
                    last_write_end = elapsed + time.ticks_diff(after, start)
                    if not 0 <= time.ticks_diff(after, before) < 1000:
                        log_failed = True
            gc.collect()
            # Never replay missed frames or use a negative duration for sleep.
            spent = time.ticks_diff(time.ticks_ms(), start)
            if spent < 0:
                raise RuntimeError('invalid frame interval')
            time.sleep_ms(max(50, interval - spent))
    except KeyboardInterrupt:
        pass
    finally:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        captured = frame = meter = model = None
        try:
            if running:
                sensor.stop()
        finally:
            try:
                if display_ready:
                    Display.deinit()
            finally:
                try:
                    if pool_used:
                        release_pool()
                finally:
                    if media_ready:
                        time.sleep_ms(100)
                        MediaManager.deinit()
        # No shutdown write on an error, after a rejected frame or on a failed card.
        if logger is not None and not log_failed and good == 2 and not classifier_failed:
            try:
                logger.flush_timing()
            except OSError:
                pass
