"""quality.looks_like_render: a crisp synthetic page is a render; the same page with blur and noise is not."""
import cv2
import numpy as np

from omr_engine import quality
from conftest import synthetic_staff_page


def _sig(rgb, interline):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return quality.page_signals(g, cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], interline)


def test_crisp_page_is_a_render():
    sig = _sig(synthetic_staff_page(il=18, w=1400), 18.0)
    assert sig["sharp"] > 0.5 and quality.looks_like_render(sig)


def test_blurred_noisy_page_is_not():
    img = synthetic_staff_page(il=18, w=1400)
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(img, (0, 0), 2.0)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    assert not quality.looks_like_render(_sig(img, 18.0))


def test_small_interline_is_not_a_render():
    assert not quality.looks_like_render(_sig(synthetic_staff_page(il=12, w=1400), 12.0))


def test_switch_off(monkeypatch):
    monkeypatch.setenv("OMR_RENDER_PREFERS_AUDIVERIS", "0")
    assert not quality.looks_like_render(_sig(synthetic_staff_page(il=18, w=1400), 18.0))
