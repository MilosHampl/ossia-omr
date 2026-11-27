"""Runs the uploads of the public sheet-music-scanner benchmark (index.json + pages/, https://github.com/nmharmon8/sheet-music-scanner-benchmark)
through this service's pipeline (omr_engine.cli, as the service does) inside the image, one MusicXML per upload for its score.py.

    docker run --rm -v <bench>/pages:/pages:ro -v <bench>/index.json:/index.json:ro -v <bench>/results/<row>:/out \
        -v $PWD/bench/run_public_benchmark.py:/run.py:ro omr-service:agpl python /run.py /pages /index.json /out <engine> [A,B,C2]

Writes <out_dir>/<id>-<slug>.xml (multi-page uploads are concatenated measure-wise) and <id>.bars.json (per-bar confidences, for
flagged_bars.py). PDFs are rasterised at 300 dpi."""
import json, subprocess, sys, tempfile, time
import xml.etree.ElementTree as ET
from pathlib import Path

pages_dir, index, out_dir, engine = sys.argv[1:5]
ids = sys.argv[5].split(",") if len(sys.argv) > 5 else None
out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
uploads = json.load(open(index))["uploads"]


def render_pdf(pdf, dest, dpi=300):
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf)); paths = []
    for i in range(len(doc)):
        p = dest / f"{pdf.stem}-p{i+1}.png"
        doc[i].render(scale=dpi / 72).to_pil().convert("RGB").save(p); paths.append(p)
    return paths


def merge(xmls, dst):
    if len(xmls) == 1:
        Path(dst).write_bytes(Path(xmls[0]).read_bytes()); return
    trees = [ET.parse(x) for x in xmls]
    base = trees[0].getroot()
    bparts = base.findall("part")
    for t in trees[1:]:
        for bp, p in zip(bparts, t.getroot().findall("part")):
            n = len(bp.findall("measure"))
            for k, m in enumerate(p.findall("measure")):
                m.set("number", str(n + k + 1)); bp.append(m)
    ET.ElementTree(base).write(dst, encoding="utf-8", xml_declaration=True)


for u in uploads:
    if u["id"] == "X" or (ids and u["id"] not in ids):
        continue
    slug = Path(u["files"][0]).stem
    tmp = Path(tempfile.mkdtemp())
    inputs = []
    for f in u["files"]:
        p = Path(pages_dir) / f
        inputs += render_pdf(p, tmp) if p.suffix == ".pdf" else [p]
    t0 = time.time()
    run = tmp / "run"
    cmd = [sys.executable, "-m", "omr_engine.cli", "run", "--out", str(run), "--engine", engine, "--personal-engines"]
    for i in inputs:
        cmd += ["--in", str(i)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    res = None
    for line in p.stdout.splitlines():
        try:
            o = json.loads(line)
        except Exception:
            continue
        if o.get("type") in ("result", "error"):
            res = o
    secs = time.time() - t0
    if res and res["type"] == "result":
        xs = [pg["musicxml"] for pg in res["pages"] if pg.get("musicxml")]
        engs = [pg.get("engine") for pg in res["pages"]]
        if xs:
            merge(xs, out_dir / f"{u['id']}-{slug}.xml")
            json.dump([[b["confidence"] for b in pg["bars"]] for pg in res["pages"] if pg.get("musicxml")], open(out_dir / f"{u['id']}.bars.json", "w"))
        print(u["id"], engine, "pages", len(res["pages"]), "read", len(xs), engs, f"{secs:.0f}s",
              "|".join(w for pg in res["pages"] for w in pg.get("warnings", []))[:150], flush=True)
    else:
        print(u["id"], engine, "ERROR", (res or {}).get("message", p.stderr[-200:]), f"{secs:.0f}s", flush=True)
