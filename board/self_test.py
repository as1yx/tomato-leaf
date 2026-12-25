"""Exercise the CanMV image and CSV implementations without camera or model."""

import image

from decision import health_result, detect_pest, detect_wilting
from logger import csv_field
from meter import GreenMeter
from settings import FRAME_WIDTH, FRAME_HEIGHT, ROI


def run():
    frame = image.Image(FRAME_WIDTH, FRAME_HEIGHT, image.RGB565)
    meter = GreenMeter()
    blue = (39, 78, 184)
    green = (40, 140, 56)
    brown = (155, 112, 47)
    x, y, _, _ = ROI
    frame.draw_rectangle(0, 0, FRAME_WIDTH, FRAME_HEIGHT, color=blue, fill=True)
    assert meter.measure(frame)['status'] == 'too_small'
    frame.draw_rectangle(x + 40, y + 40, 100, 200, color=green, fill=True)
    frame.draw_rectangle(x + 140, y + 40, 100, 200, color=brown, fill=True)
    frame.draw_rectangle(x + 50, y + 50, 20, 20, color=blue, fill=True)
    result = meter.measure(frame)
    print('measured', result)
    assert result['status'] == 'ok'
    assert result['leaf_px'] == 39600 and result['green_px'] == 19600
    assert abs(result['green_pct'] - 100 * 19600 / 39600) < 0.001
    frame.draw_rectangle(x + 40, y + 40, 100, 100, color=(255, 255, 255), fill=True)
    assert meter.measure(frame)['status'] == 'glare'
    frame.draw_rectangle(x, y + 70, 70, 40, color=green, fill=True)
    assert meter.measure(frame)['status'] == 'touches_edge'
    frame.draw_rectangle(ROI, color=brown, fill=True)
    assert meter.measure(frame)['status'] == 'overfull'
    assert health_result([0.0, 0.0], 0.5)['label'] == 1
    assert health_result([0.9, 0.1], 0.5, 'probabilities')['score_unhealthy'] == 0.1
    assert detect_wilting(frame) is None and detect_pest(frame) is None
    assert csv_field('leaf,"A"') == '"leaf,""A"""'
    print('CanMV meter, framing, label and CSV self-test passed')
