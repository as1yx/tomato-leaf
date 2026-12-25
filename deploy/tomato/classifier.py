import json

import image
import nncase_runtime as nn
from ulab import numpy as np

from decision import health_result
from settings import INPUT_SIZE, ROI


class Classifier:
    def __init__(self, directory):
        with open(directory + '/model.json') as stream:
            metadata = json.load(stream)
        self.threshold = float(metadata['threshold'])
        self.version = metadata['model_version']
        self.output_type = metadata['output_type']
        self.output_shape = (1, 3, INPUT_SIZE, INPUT_SIZE)
        if not 0 <= self.threshold <= 1 or tuple(metadata['input_shape']) != self.output_shape:
            raise ValueError('invalid classifier configuration')
        self.kpu = nn.kpu()
        self.kpu.load_kmodel(directory + '/tomato.kmodel')
        if self.kpu.inputs_size() != 1 or self.kpu.outputs_size() != 1:
            raise ValueError('expected one kmodel input and one output')
        self.ai2d = nn.ai2d()
        self.ai2d.set_dtype(nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8)
        self.ai2d.set_resize_param(True, nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
        self.resize = self.ai2d.build([1, 3, ROI[3], ROI[2]], list(self.output_shape))
        self.rgb = image.Image(ROI[2], ROI[3], image.RGB888)
        self.rgb_bytes = self.rgb.bytearray()
        self.pixels = self.rgb.to_numpy_ref()
        self.source = np.zeros((1, 3, ROI[3], ROI[2]), dtype=np.uint8)
        self.output = np.zeros(self.output_shape, dtype=np.uint8)
        self.output_tensor = nn.from_numpy(self.output)

    def detect_health(self, frame):
        frame.to_rgb888(roi=ROI, alloc=image.ALLOC_REF, data=self.rgb_bytes)
        for channel in range(3):
            self.source[0, channel, :, :] = self.pixels[:, :, channel]
        # This firmware copies ulab buffers without a physical address into the KPU pool.
        self.resize.run(nn.from_numpy(self.source), self.output_tensor)
        return self.predict_tensor(self.output_tensor)

    def predict_tensor(self, tensor):
        self.kpu.set_input_tensor(0, tensor)
        self.kpu.run()
        result = self.kpu.get_output_tensor(0).to_numpy().flatten()
        return health_result(result, self.threshold, self.output_type)
