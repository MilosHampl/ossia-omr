import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

FIXTURES = Path(__file__).resolve().parent / "fixtures"  # CC0 synthetic page, phone photo and scanned PDF (see SOURCES.md next to them)


def synthetic_staff_page(n_sys: int = 2, bars_per_sys: int = 3, il: int = 12, w: int = 900) -> np.ndarray:
    """White page with n_sys single-line staves (5 lines) split by thin barlines into bars_per_sys bars. RGB uint8."""
    h = 160 * n_sys + 120
    img = np.full((h, w, 3), 255, np.uint8)
    for s in range(n_sys):
        top = 100 + s * 160
        for k in range(5):
            cv2.line(img, (60, top + k * il), (w - 60, top + k * il), (0, 0, 0), 1)
        xs = np.linspace(60, w - 60, bars_per_sys + 1).astype(int)
        for x in xs:
            cv2.line(img, (int(x), top), (int(x), top + 4 * il), (0, 0, 0), 2)
        for a, b in zip(xs, xs[1:]):  # a few note heads so the bars are not empty
            cv2.circle(img, (int((a + b) // 2), top + 2 * il), il // 2 - 1, (0, 0, 0), -1)
    return img


@pytest.fixture
def staff_page() -> np.ndarray:
    return synthetic_staff_page()


def pytest_collection_modifyitems(config, items):
    if os.environ.get("OMR_INTEGRATION") == "1":
        return
    skip = pytest.mark.skip(reason="set OMR_INTEGRATION=1 to run real-engine tests")
    for item in items:
        if "engine" in item.keywords:
            item.add_marker(skip)
