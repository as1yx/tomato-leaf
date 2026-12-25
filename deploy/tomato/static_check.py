import json

import image
import nncase_runtime as nn
from ulab import numpy as np

from classifier import Classifier
from settings import ROOT, FRAME_WIDTH, FRAME_HEIGHT


def run():
    classifier = Classifier(ROOT)
    with open(ROOT + '/static_expected.json') as stream:
        comparisons = json.load(stream)
    results = []
    for comparison in comparisons:
        array = np.fromfile(ROOT + '/' + comparison['input'], dtype=np.uint8).reshape(classifier.output_shape)
        result = classifier.predict_tensor(nn.from_numpy(array))
        expected = comparison['expected']
        record = dict(input=comparison['input'], kpu=result, onnx=expected,
                      score_delta=abs(result['score_unhealthy'] - expected['score_unhealthy']),
                      labels_match=result['label'] == expected['label'])
        results.append(record)
        print(json.dumps(record))
    frame = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB565)
    frame.draw_rectangle(0, 0, FRAME_WIDTH, FRAME_HEIGHT, color=(40, 140, 56), fill=True)
    print('TOMATO_PREPROCESS_OK', classifier.detect_health(frame))
    return results


if __name__ == '__main__':
    run()
