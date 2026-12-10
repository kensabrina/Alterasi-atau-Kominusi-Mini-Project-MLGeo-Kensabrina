"""Alterasi atau Kominusi? Project MLGeo Kensa (Streamlit).

Isi web ini sama dengan notebook Colab:
- Tab "Analisis citra BSE" dihitung langsung. Masukannya foto BSE sendiri (upload) atau salah satu dari lima sampel bawaan.
- Tab lainnya berisi hasil notebook pada data bawaan (grafik, tabel, dan teks): rumus Cu, konsentrat, tailing, uji ke AMICS dan EDS,
  Cu per fraksi, serta pembeda alterasi dan kominusi. Hasilnya diambil dari notebook yang sudah dijalankan (bangun_web.py).
Fungsi analisis citra diambil dari bse_core.py, yang isinya sama dengan sel 3 dan 5 di notebook.
Kecerahan BSE tidak menentukan jenis mineral, jadi kelompok dinamai Phase 1, 2, dst."""
import io, os, json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import bse_core as inti

st.set_page_config(page_title="Alterasi atau Kominusi? Project MLGeo Kensa", layout="wide")
WARNA = ["#202020", "#4c78a8", "#f2cf5b", "#e4572e", "#9c27b0"]
FOLDER = os.path.dirname(os.path.abspath(__file__))
# Lima sampel bawaan: nama di menu -> (file gambar, nama sampel di tabel AMICS)
SAMPEL_MENU = {"Konsentrat (foto 1)": ("demo/konsentrat.jpg", "Konsentrat"), "Tailing +212": ("demo/tailing_212.jpg", "Tailing +212"),
               "Tailing +106": ("demo/tailing_106.jpg", "Tailing +106"), "Tailing +38": ("demo/tailing_38.jpg", "Tailing +38"),
               "Tailing -38": ("demo/tailing_m38.jpg", "Tailing -38")}


HASIL = json.load(open(os.path.join(FOLDER, "hasil_notebook.json"), encoding="utf-8"))
BAGIAN = {b["id"]: b["blok"] for b in HASIL["bagian"]}
TAB_HASIL = [("Data dan rumus Cu", ["1", "2"]), ("Konsentrat", ["4"]), ("Tailing", ["5"]), ("Uji ke AMICS dan EDS", ["5b", "5c"]),
             ("Cu per fraksi", ["6"]), ("Alterasi atau kominusi", ["8"]), ("Batasan", ["11"])]


def tampilkan(blok):
    """Tampilkan teks, grafik, dan tabel hasil notebook (sudah dijalankan di data bawaan)."""
    for b in blok:
        if b["t"] == "md":
            st.markdown(b["v"])
        elif b["t"] == "txt":
            st.code(b["v"], language=None)
        elif b["t"] == "img":
            st.image(os.path.join(FOLDER, b["v"]), width="stretch")
        elif b["t"] == "tabel":
            df = pd.read_json(io.StringIO(b["v"]), orient="split")
            df.columns = df.columns.astype(str)                  # nama kolom campuran angka dan teks bikin Streamlit mengeluh
            st.dataframe(df, width="stretch")


def baca_gambar(sumber):
    """Baca gambar dari path atau bytes. Kembalikan array abu-abu 0-255 dan info gambar asli."""
    im = Image.open(io.BytesIO(sumber)) if isinstance(sumber, (bytes, bytearray)) else Image.open(sumber)
    info = {"ukuran": im.size, "mode": im.mode, "format": im.format}
    if im.mode in ("I;16", "I", "F"):                        # gambar 16-bit atau float: diskalakan ke 0-255 secara linear
        a = np.asarray(im).astype(float)
        im = Image.fromarray(((a - a.min()) / max(a.max() - a.min(), 1e-9) * 255).astype(np.uint8))
    buf = io.BytesIO(); im.convert("L").save(buf, format="PNG")
    return inti.buka_gray(buf.getvalue()), info


@st.cache_data(show_spinner=False)
def jalankan(g_bytes, shape, um, sampel):
    g = np.frombuffer(g_bytes, dtype=np.float64).reshape(shape)
    return inti.analisis_otomatis(g, um_per_px=(um if um > 0 else None), sampel_amics=(sampel or None))



JUDUL = HASIL["intro"].split("\n", 1)[0].lstrip("# ").strip()
st.title(JUDUL)
st.caption("Machine Learning in Geology (SCGL604169) · Kensabrina Rahmadhani")
with st.expander("Deskripsi project"):
    st.markdown(HASIL["intro"].split("\n", 1)[1])


with st.sidebar:
    st.header("Masukan")
    mode = st.radio("Pilih salah satu cara", ["Pakai data yang ada (pilih sampel)", "Upload foto BSE sendiri"])
    berkas, nama_sampel = None, None
    if mode.startswith("Upload"):
        berkas = st.file_uploader("Foto BSE hitam putih (png, jpg, tif)", type=["png", "jpg", "jpeg", "tif", "tiff"])
        st.caption("Kalau fotonya screenshot, potong dulu bagian gambarnya saja, tanpa menu program. Foto sendiri hanya dihitung area terangnya, karena kadar Cu butuh tabel AMICS.")
    else:
        nama_sampel = st.selectbox("Sampel", list(SAMPEL_MENU))

g, info, um, sampel = None, None, 0.0, None
try:
    if nama_sampel:
        file, sampel = SAMPEL_MENU[nama_sampel]
        g, info = baca_gambar(os.path.join(FOLDER, file))
        um = inti.UM_PX_KONS if sampel == "Konsentrat" else inti.um_per_px(sampel, g)
    elif berkas is not None:
        g, info = baca_gambar(berkas.getvalue())
except Exception as e:
    st.error(f"Gambar tidak bisa dibaca: {e}. Coba format png atau jpg hitam putih.")


tab_nama = ["Analisis citra BSE"] + [n for n, _ in TAB_HASIL]
tabs = st.tabs(tab_nama)

with tabs[0]:
    st.subheader("Analisis citra BSE")
    st.caption("Dihitung langsung dari foto yang dipilih di sidebar: upload foto BSE sendiri, atau pakai salah satu dari lima sampel bawaan. Kecerahan BSE tidak menentukan jenis mineral.")
    with st.expander("Cara kerja pengelompokan"):
        tampilkan(BAGIAN["3"])
    if g is None:
        st.info("Upload foto BSE di sidebar, atau pilih \"Pakai data yang ada\" lalu pilih salah satu sampel.")
    else:
        st.write(f"Gambar: {info['ukuran'][0]} x {info['ukuran'][1]} piksel, mode {info['mode']}, format {info['format']}. Gambar asli tidak diubah, analisis memakai salinan abu-abu 8-bit.")
        if info["mode"] in ("I;16", "I", "F"):
            st.warning("Gambar bukan 8-bit. Intensitas diskalakan ke 0-255 secara linear, jadi nilai abu-abu tidak sama dengan aslinya.")

        with st.spinner("Menghitung..."):
            h = jalankan(g.tobytes(), g.shape, um, sampel)
        k = h["k"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Area terang", f"{h['b'] * 100:.2f}%", "dari area non-epoxy", delta_color="off")
        c2.metric("Objek terang", h["n_butir"])
        ukuran = f"{np.median(h['ecd_um']):.1f} mikron" if h["ecd_um"] is not None and len(h["ecd_um"]) else "dalam piksel"
        c3.metric("Diameter tengah objek", ukuran)
        if h["cu"] is not None:
            c4.metric("Perkiraan Cu", f"{h['cu']:.3f}%", f"{h['cu'] * 1e4:.0f} ppm", delta_color="off")
        else:
            c4.metric("Perkiraan Cu", "tidak dihitung", "butuh data AMICS", delta_color="off")

        a, b, c = st.columns(3)
        a.image(np.clip(g, 0, 255).astype(np.uint8), caption="BSE asli (abu-abu)", width="stretch")
        peta = np.array([tuple(int(WARNA[i][j:j + 2], 16) for j in (1, 3, 5)) for i in range(k)], dtype=np.uint8)[h["label"]]
        b.image(peta, caption=f"Phase map ({k} kelompok kecerahan, gelap ke terang)", width="stretch")
        overlay = np.dstack([g, g, g]).astype(np.uint8); overlay[h["terang"]] = [255, 38, 26]
        c.image(overlay, caption="Overlay area terang (merah)", width="stretch")

        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.hist(g.ravel(), bins=128, range=(0, 255), density=True, color="#bbbbbb")
        xs = np.linspace(0, 255, 400)
        for i in range(k):
            ax.plot(xs, h["w"][i] * np.exp(-0.5 * ((xs - h["mu"][i]) / h["sd"][i]) ** 2) / (h["sd"][i] * np.sqrt(2 * np.pi)), color=WARNA[i], lw=2, label=f"Phase {i + 1}")
        ax.set_yscale("log"); ax.set_ylim(1e-6, 1); ax.set_xlabel("tingkat abu-abu"); ax.set_ylabel("kerapatan"); ax.legend(fontsize=8)
        ax.set_title("Histogram abu-abu dan kurva GMM")
        st.pyplot(fig)

        tabel = pd.DataFrame({"Phase": [f"Phase {i + 1}" + (" (paling gelap, dianggap epoxy)" if i == 0 else (" (paling terang)" if i == k - 1 else "")) for i in range(k)],
                              "rata-rata abu-abu": h["mu"], "simpangan baku": h["sd"], "porsi piksel (%)": h["w"] * 100})
        st.subheader("Kelompok kecerahan")
        st.dataframe(tabel.round(2), hide_index=True, width="stretch")
        st.caption("Nama Phase hanya urutan kecerahan, bukan nama mineral. Phase dengan nomor sama di dua gambar belum tentu fase mineral yang sama.")

        st.subheader("Unduh hasil")
        ringkas = pd.DataFrame([{"area_terang_persen": h["b"] * 100, "objek_terang": h["n_butir"],
                                 "diameter_tengah_um": (float(np.median(h["ecd_um"])) if h["ecd_um"] is not None and len(h["ecd_um"]) else None),
                                 "perkiraan_Cu_persen": h["cu"], "k": k, "skala_um_per_px": um, "sampel_AMICS": sampel}])
        d1, d2, d3 = st.columns(3)
        d1.download_button("Ringkasan (CSV)", ringkas.to_csv(index=False).encode(), "ringkasan_hasil.csv", "text/csv")
        d2.download_button("Tabel kelompok (CSV)", tabel.to_csv(index=False).encode(), "kelompok_kecerahan.csv", "text/csv")
        buf = io.BytesIO(); Image.fromarray(peta).save(buf, format="PNG")
        d3.download_button("Phase map (PNG)", buf.getvalue(), "phase_map.png", "image/png")


for (nama, ids), tab in zip(TAB_HASIL, tabs[1:]):
    with tab:
        if nama == "Data dan rumus Cu":
            st.caption("Semua tab di sebelah ini berisi hasil notebook pada data bawaan (konsentrat dan empat fraksi tailing). Isinya sama dengan notebook Colab.")
        for i in ids:
            tampilkan(BAGIAN[i])
