import cv2
import numpy as np

from omr_engine import bars, preprocess
from conftest import synthetic_staff_page


def test_detects_systems_and_bars():
    rgb = synthetic_staff_page(n_sys=2, bars_per_sys=3)
    pre = preprocess.preprocess(rgb)
    staves, boxes, n_sys, il = bars.detect_bars_auto(pre.gray, pre.binary)
    assert len(staves) == 2 and n_sys == 2
    assert len(boxes) == 6
    assert [b.system for b in boxes] == [0, 0, 0, 1, 1, 1]
    assert abs(il - 12) <= 2
    xs = [b.x for b in boxes[:3]]
    assert xs == sorted(xs) and all(b.w > 100 for b in boxes)


def test_low_resolution_pages_are_upscaled_for_detection():
    rgb = synthetic_staff_page(il=6, w=500)
    pre = preprocess.preprocess(rgb)
    _s, boxes, n_sys, _il = bars.detect_bars_auto(pre.gray, pre.binary)
    assert n_sys == 2 and len(boxes) == 6


def test_assign_exact_and_proportional():
    rgb = synthetic_staff_page(n_sys=2, bars_per_sys=3)
    pre = preprocess.preprocess(rgb)
    _s, boxes, n_sys, _il = bars.detect_bars_auto(pre.gray, pre.binary)
    same, exact = bars.assign_to_measures(boxes, 6, n_sys)
    assert exact and len(same) == 6
    fewer, exact2 = bars.assign_to_measures(boxes, 4, n_sys)
    assert not exact2 and len(fewer) == 4
    more, exact3 = bars.assign_to_measures(boxes, 8, n_sys)
    assert not exact3 and len(more) == 8 and any(not b.detected for b in more)


def test_blank_page_has_no_staves():
    blank = np.full((300, 300, 3), 255, np.uint8)
    pre = preprocess.preprocess(blank)
    staves, boxes, *_ = bars.detect_bars_auto(pre.gray, pre.binary)
    assert staves == [] and boxes == []


def test_deskew_and_boxes_map_back_to_input():
    rgb = synthetic_staff_page(n_sys=2, bars_per_sys=3, w=1000)
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 2.5, 1.0)
    tilted = cv2.warpAffine(rgb, M, (w, h), borderValue=(255, 255, 255))
    pre = preprocess.preprocess(tilted)
    assert abs(pre.skew_deg + 2.5) < 0.8 or abs(pre.skew_deg - 2.5) < 0.8
    _s, boxes, _n, _il = bars.detect_bars_auto(pre.gray, pre.binary)
    assert len(boxes) == 6
    b = preprocess.map_box_to_input((boxes[0].x, boxes[0].y, boxes[0].w, boxes[0].h), pre.H, (w, h))
    assert b[2] > 100 and 0 <= b[0] < w and 0 <= b[1] < h
