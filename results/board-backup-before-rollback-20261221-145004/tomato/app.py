import gc
import image
import os
import time

from media.sensor import Sensor
from media.display import Display
from media.media import MediaManager

from logger import Logger
from meter import GreenMeter
from settings import FRAME_WIDTH, FRAME_HEIGHT, LOG_INTERVAL_MS, ROI, ROOT, TO_IDE
from settings import CAPTURE_FPS, CAPTURE_TIMEOUT_MS


def render(frame, metrics, health, logging_failed):
    status = health['status']
    if status == 'ok':
        title = '非健康' if health['label'] else '健康'
        color = (255, 180, 90) if health['label'] else (144, 242, 167)
    else:
        title = '请重新取景' if status == 'reframe' else '分类不可用'
        color = (255, 210, 120)
    frame.draw_rectangle(ROI, color=color, thickness=2)
    frame.draw_rectangle(0, 0, FRAME_WIDTH, 63, color=(18, 25, 21), fill=True)
    frame.draw_string_advanced(12, 12, 26, title, color=color)
    if health['score_unhealthy'] is not None:
        frame.draw_string_advanced(160, 15, 20, '非健康分数 %.3f' % health['score_unhealthy'], color=(255, 255, 255))
    if logging_failed:
        frame.draw_string_advanced(490, 15, 20, '记录失败', color=(255, 135, 110))
    frame.draw_rectangle(0, 433, FRAME_WIDTH, 47, color=(18, 25, 21), fill=True)
    if metrics['green_pct'] is None:
        reads = '绿度 --    投影 --'
    else:
        reads = '绿度 %.1f%%    投影 %d px' % (metrics['green_pct'], metrics['leaf_px'])
    frame.draw_string_advanced(12, 444, 22, reads, color=(255, 255, 255))


def run():
    sensor = None
    display_ready = media_ready = sensor_running = False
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
        sensor_running = True
        frame = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB565)
        meter = GreenMeter()
        logger = Logger(ROOT)
        model = None
        try:
            from classifier import Classifier
            model = Classifier(ROOT)
        except Exception as error:
            print('classifier unavailable:', error)
        elapsed_ms = last_sample = 0
        first_frame = True
        last_tick = time.ticks_ms()
        log_failed = False
        capture_failures = 0
        while True:
            os.exitpoint()
            started = time.ticks_ms()
            elapsed_ms += time.ticks_diff(started, last_tick)
            last_tick = started
            seconds = elapsed_ms // 1000
            try:
                captured = sensor.snapshot(timeout=CAPTURE_TIMEOUT_MS)
            except RuntimeError as error:
                capture_failures += 1
                print('camera capture:', error)
                if capture_failures >= 3:
                    raise RuntimeError('camera capture failed three times')
                time.sleep_ms(50)
                continue
            capture_failures = 0
            captured.copy_to(frame)
            del captured
            metrics = meter.measure(frame)
            health = dict(label=None, score_unhealthy=None, status='reframe')
            if metrics['status'] == 'ok':
                health['status'] = 'model_unavailable'
                if model is not None:
                    try:
                        health = model.detect_health(frame)
                    except Exception as error:
                        health['status'] = 'inference_error'
                        print('inference:', error)
            render(frame, metrics, health, log_failed)
            Display.show_image(frame)
            latency = time.ticks_diff(time.ticks_ms(), started)
            if first_frame:
                print('TOMATO_LIVE', model.version if model else 'model_unavailable',
                      metrics['status'], latency)
                first_frame = False
            try:
                if health['status'] == 'ok':
                    logger.timing(seconds, latency)
                if elapsed_ms - last_sample >= LOG_INTERVAL_MS:
                    last_sample = (elapsed_ms // LOG_INTERVAL_MS) * LOG_INTERVAL_MS
                    logger.sample(seconds, metrics, health, model, latency)
                    if elapsed_ms < 2 * LOG_INTERVAL_MS:
                        print('TOMATO_LOG_OK', logger.session, seconds, health['status'])
                    log_failed = False
            except OSError as error:
                log_failed = True
                print('log write:', error)
            gc.collect()
    except KeyboardInterrupt:
        pass
    finally:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        try:
            if sensor_running:
                sensor.stop()
        finally:
            try:
                if display_ready:
                    Display.deinit()
            finally:
                if media_ready:
                    time.sleep_ms(100)
                    MediaManager.deinit()
