"""Mengambil teks, grafik, dan tabel dari notebook yang SUDAH dijalankan, lalu menyimpannya untuk app Streamlit.
Hasil: repo/hasil_notebook.json dan repo/hasil/*.png"""
import nbformat, json, re, io, os, base64, glob
import pandas as pd

NB = "hasil.ipynb"
os.makedirs("hasil", exist_ok=True)
for f in glob.glob("hasil/*.png"):
    os.remove(f)                                    # hanya berkas hasil build sebelumnya

nb = nbformat.read(NB, as_version=4)
LEWATI_SEL = ("# Sel 14", "# Sel 15", "# Sel 18c", "# Sel 19")      # panel notebook dan cek internal
LEWATI_BAGIAN = ("7", "9", "10")                                        # panel, aplikasi web, cek akhir

def bersih(t):
    t = re.sub(r", NPM \d+", "", t)
    t = re.sub(r"\s*\((?:lihat |dari )?[Ss]el \d+[a-z]?\)", "", t)
    t = re.sub(r"(?:lihat|di) [Ss]el \d+[a-z]?", "di bagian terkait", t)
    return t

intro = bersih(nb.cells[0].source)
intro = re.sub(r"### Aplikasi web\n.*?\n\n", "", intro, flags=re.S)
intro = re.sub(r"### Cara pakai\n.*$", "", intro, flags=re.S).strip()

bagian, aktif, lewati, n_img = [], None, False, 0
for c in nb.cells[1:]:
    if c.cell_type == "markdown":
        m = re.match(r"## (\d+[a-z]?)\. ", c.source)
        if m:
            lewati = m.group(1) in LEWATI_BAGIAN
            if not lewati:
                aktif = {"id": m.group(1), "blok": []}
                bagian.append(aktif)
        if not lewati and aktif is not None:
            aktif["blok"].append({"t": "md", "v": bersih(c.source)})
        continue
    if lewati or aktif is None or c.source.startswith(LEWATI_SEL) or not c.get("outputs"):
        continue
    for o in c.outputs:
        if o.output_type == "stream":
            if o.name == "stdout" and o.text.strip():
                aktif["blok"].append({"t": "txt", "v": bersih(o.text.rstrip())})
        elif o.output_type in ("display_data", "execute_result"):
            d = o.data
            if "image/png" in d:
                n_img += 1
                nama = f"hasil/gambar_{n_img:02d}.png"
                open(nama, "wb").write(base64.b64decode(d["image/png"]))
                aktif["blok"].append({"t": "img", "v": nama})
            elif "text/html" in d and "<table" in d["text/html"]:
                df = pd.read_html(io.StringIO(d["text/html"]), index_col=0)[0]
                aktif["blok"].append({"t": "tabel", "v": df.to_json(orient="split")})
            elif "text/plain" in d and "widget" not in str(d.keys()) and not d["text/plain"].startswith("<"):
                aktif["blok"].append({"t": "txt", "v": bersih(d["text/plain"])})

json.dump({"intro": intro, "bagian": bagian}, open("hasil_notebook.json", "w"), ensure_ascii=False)
print("bagian:", [(b["id"], len(b["blok"])) for b in bagian], "gambar:", n_img)
