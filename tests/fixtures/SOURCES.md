# Test fixtures

Tiny images for the end-to-end tests. Total about 290 KB.

| file | what | how it was made |
|---|---|---|
| `synthetic-page.png` | clean page, 150 dpi, grayscale | MuseScore 4 render of a synthetic lead sheet written for this project, page 1 |
| `phone-photo.jpg` | the same page as a "phone photo" (perspective, rotation, page curl, uneven light, blur, noise, JPEG q55) | `bench/make_photos.py` (`make_photo`, seeded, deterministic) from a 300 dpi render |
| `scanned-2p.pdf` | 2-page PDF holding only the two rasters above, no text or fonts | Pillow `save(format="PDF")` |

Licence: the music is a synthetic lead sheet written for this project, **CC0 1.0**; renders and photo effects are mechanical derivatives.
