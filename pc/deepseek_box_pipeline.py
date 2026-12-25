"""Private display adapter for ATK-DNK230D with the CanMV 1.3 media API."""
import os
import time
import image
from media.sensor import *
from media.display import Display
from media.media import MediaManager
from ds_libs.Utils import ScopedTiming


class PipeLine:
    def __init__(self):
        self.sensor = self.cur_frame = self.osd_img = None
        self.display_ready = self.media_ready = self.sensor_ready = False

    def create(self):
        os.exitpoint(os.EXITPOINT_ENABLE)
        self.sensor = Sensor(fps=30)
        self.sensor.reset()
        self.sensor_ready = True
        Display.init(Display.ST7701, width=640, height=480, osd_num=1, to_ide=False)
        self.display_ready = True
        self.sensor.set_framesize(w=640, h=480, chn=CAM_CHN_ID_0)
        self.sensor.set_pixformat(PIXEL_FORMAT_YUV_SEMIPLANAR_420, chn=CAM_CHN_ID_0)
        self.sensor.set_framesize(w=640, h=480, chn=CAM_CHN_ID_2)
        self.sensor.set_pixformat(PIXEL_FORMAT_RGB_888_PLANAR, chn=CAM_CHN_ID_2)
        self.osd_img = image.Image(640, 480, image.ARGB8888)
        binding = self.sensor.bind_info(x=0, y=0, chn=CAM_CHN_ID_0)
        Display.bind_layer(layer=Display.LAYER_VIDEO1, **binding)
        MediaManager.init()
        self.media_ready = True
        self.sensor.run()

    def get_display_size(self):
        return [640, 480]

    def get_frame(self):
        self.cur_frame = self.sensor.snapshot(chn=CAM_CHN_ID_2, timeout=500)
        return self.cur_frame

    def show_image(self):
        Display.show_image(self.osd_img, 0, 0, Display.LAYER_OSD3)

    def destroy(self):
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        self.cur_frame = None
        try:
            if self.sensor_ready:
                self.sensor.stop()
                self.sensor_ready = False
        finally:
            try:
                if self.display_ready:
                    Display.deinit()
                    self.display_ready = False
            finally:
                self.osd_img = None
                if self.media_ready:
                    time.sleep_ms(100)
                    MediaManager.deinit()
                    self.media_ready = False
