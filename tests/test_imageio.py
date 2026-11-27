import numpy as np
import pytest
from PIL import Image

from omr_engine import imageio


def _img(w=64, h=48, color=(200, 30, 30)):
    return Image.new("RGB", (w, h), color)


@pytest.mark.parametrize("ext,kind", [("png", "png"), ("jpg", "jpeg"), ("webp", "webp"), ("bmp", "bmp"), ("tiff", "tiff"), ("gif", "gif")])
def test_decode_formats_by_magic_not_extension(tmp_path, ext, kind):
    p = tmp_path / f"x.{ext}"
    _img().save(p)
    renamed = tmp_path / "no-extension"
    p.rename(renamed)
    assert imageio.sniff_file(renamed) == kind
    pages = imageio.load_pages(renamed)
    assert len(pages) == 1 and pages[0].shape == (48, 64, 3) and pages[0].dtype == np.uint8


def test_tiff_multipage_is_one_page_per_frame(tmp_path):
    p = tmp_path / "m.tif"
    frames = [_img(color=(i * 40, 0, 0)) for i in range(3)]
    frames[0].save(p, save_all=True, append_images=frames[1:])
    assert len(imageio.load_pages(p)) == 3


def test_gif_uses_first_frame_only(tmp_path):
    p = tmp_path / "a.gif"
    frames = [Image.new("P", (10, 10), i) for i in range(3)]
    frames[0].save(p, save_all=True, append_images=frames[1:])
    assert len(imageio.load_pages(p)) == 1


def test_transparent_png_is_composited_on_white(tmp_path):
    p = tmp_path / "t.png"
    Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(p)
    assert imageio.load_pages(p)[0].min() == 255


def test_exif_orientation_is_applied(tmp_path):
    p = tmp_path / "o.jpg"
    im = _img(40, 20)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 cw
    im.save(p, exif=exif)
    assert imageio.load_pages(p)[0].shape[:2] == (40, 20)


def test_errors_are_coded(tmp_path):
    junk = tmp_path / "j.png"
    junk.write_bytes(b"not an image at all")
    with pytest.raises(imageio.ImageError) as e:
        imageio.load_pages(junk)
    assert e.value.code == "unsupported-format"
    trunc = tmp_path / "t.png"
    _img().save(trunc)
    trunc.write_bytes(trunc.read_bytes()[:30])
    with pytest.raises(imageio.ImageError) as e2:
        imageio.load_pages(trunc)
    assert e2.value.code == "decode-failed"
    with pytest.raises(imageio.ImageError) as e3:
        imageio.load_pages(tmp_path / "missing.png")
    assert e3.value.code == "not-found"


def test_heic_roundtrip_if_available(tmp_path):
    pytest.importorskip("pillow_heif")
    import pillow_heif

    pillow_heif.register_heif_opener()
    p = tmp_path / "h.heic"
    try:
        _img().save(p, format="HEIF")
    except Exception as e:  # wheel without an encoder
        pytest.skip(f"no HEIF encoder: {e}")
    assert imageio.sniff_file(p) == "heic"
    assert imageio.load_pages(p)[0].shape == (48, 64, 3)
