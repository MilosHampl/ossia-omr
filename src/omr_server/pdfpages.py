"""Rasterise a PDF into page PNGs with pypdfium2 (Apache-2.0/BSD), under hard page and pixel caps."""
from __future__ import annotations

from pathlib import Path

MAX_SIDE = 4400


class PdfError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def rasterise_pdf(src: Path, out_dir: Path, dpi: int, max_pages: int) -> list[Path]:
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        pdf = pdfium.PdfDocument(str(src))
    except Exception as e:  # noqa: BLE001
        raise PdfError("bad-pdf", "cannot open the PDF (damaged or password protected)") from e
    n = len(pdf)
    if n == 0:
        raise PdfError("bad-pdf", "the PDF has no pages")
    if n > max_pages:
        raise PdfError("too-many-pages", f"{n} pages; the limit is {max_pages}")
    paths: list[Path] = []
    for i in range(n):
        page = pdf[i]
        w, h = page.get_size()
        scale = dpi / 72.0
        scale = min(scale, MAX_SIDE / max(w, h))
        img = page.render(scale=scale).to_pil().convert("RGB")
        p = out_dir / f"p{i + 1:03d}.png"
        img.save(p)
        paths.append(p)
        page.close()
    pdf.close()
    return paths
