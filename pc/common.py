import csv
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'board'))
from settings import FRAME_WIDTH, FRAME_HEIGHT, ROI, INPUT_SIZE


def manifest(path, split=None):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    return [row for row in rows if split is None or row['split'] == split]


def load_rgb(path):
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert('RGB')


def crop_rgb(image, camera=False):
    if camera:
        if image.size != (FRAME_WIDTH, FRAME_HEIGHT):
            raise ValueError(f'camera input must be {FRAME_WIDTH}x{FRAME_HEIGHT}')
        x, y, w, h = ROI
        return image.crop((x, y, x + w, y + h))
    side = min(image.size)
    x, y = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((x, y, x + side, y + side))


def model_input(crop):
    rgb = cv2.resize(np.asarray(crop), (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def session_for(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def confusion(truth, predictions):
    truth = np.asarray(truth, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    tn, fp, fn, tp = np.bincount(2 * truth + predictions, minlength=4).tolist()
    f1_positive = 2 * tp / max(1, 2 * tp + fp + fn)
    f1_negative = 2 * tn / max(1, 2 * tn + fp + fn)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, n=len(truth),
                macro_f1=(f1_positive + f1_negative) / 2,
                recall_unhealthy=tp / (tp + fn) if tp + fn else None)
