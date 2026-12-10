"""Fungsi inti analisis citra BSE. Isinya sama dengan sel 3 dan sel 5 di notebook Colab
(notebook/bse_tailing_colab.ipynb). Kalau salah satu diubah, ubah yang lain juga."""
import io, base64, json, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.mixture import GaussianMixture

# Tabel AMICS ringkas (nama lapangan, perusahaan, dan sampel sudah disamarkan)
_BASE = os.path.dirname(os.path.abspath(__file__))
TABEL = json.load(open(os.path.join(_BASE, "data", "tabel_amics_ringkas.json")))
ALIAS = {"Quartz_1": "Quartz"}
for s in TABEL:
    gabung = {}
    for nama, wt, norm, area in TABEL[s]["modal"]:
        nama = ALIAS.get(nama, nama)
        a = gabung.setdefault(nama, [0.0, 0.0, 0.0])
        a[0] += wt; a[1] += norm; a[2] += area
    TABEL[s]["modal"] = {n: dict(wt=v[0], norm=v[1], area=v[2]) for n, v in gabung.items()}

SAMPEL = list(TABEL)
UM_PX_KONS = 0.248047          # mikron per piksel foto SEM konsentrat (dari metadata foto)

# Ukuran area ukur (mikron) yang tertulis di panel properti AMICS, untuk menghitung mikron per piksel gambar tailing.
UKUR_AREA_UM = {"Tailing +212": (2329, 1718), "Tailing +106": (2356, 1761), "Tailing +38": (2322, 1741), "Tailing -38": (2321, 1727)}

def um_per_px(sampel, g):
    w_um, h_um = UKUR_AREA_UM[sampel]
    return (w_um / g.shape[1] + h_um / g.shape[0]) / 2

# ---- sel 3 notebook ----
MA = {"Cu": 63.546, "Fe": 55.845, "S": 32.06}          # massa atom (g/mol)

def massa_rumus(**atom):
    return sum(MA[a] * n for a, n in atom.items())

# Kadar Cu (fraksi berat) di mineral Cu, dihitung dari rumus kimia
CU_MINERAL = {
    "Bornite":      5 * MA["Cu"] / massa_rumus(Cu=5, Fe=1, S=4),   # Cu5FeS4
    "Chalcopyrite": 1 * MA["Cu"] / massa_rumus(Cu=1, Fe=1, S=2),   # CuFeS2
    "Covellite":    1 * MA["Cu"] / massa_rumus(Cu=1, S=1),         # CuS
}

# Densitas perkiraan (g/cm3). Mineral yang tidak tercantum dianggap gangue silikat umum.
RHO = {"Bornite": 5.06, "Chalcopyrite": 4.2, "Covellite": 4.7, "Pyrite": 5.0,
       "Magnetite": 5.15, "Titanomagnetite": 4.9, "Ilmenite": 4.7, "Hematite": 5.26,
       "Rutile": 4.2, "Galena": 7.5, "Sphalerite": 4.05}
RHO_GANGUE = 2.8

# Mineral yang tampil terang di BSE (nomor atom rata-rata tinggi)
TERANG = ["Bornite", "Chalcopyrite", "Covellite", "Pyrite", "Magnetite", "Titanomagnetite",
          "Ilmenite", "Hematite", "Rutile", "Galena", "Sphalerite"]


# ---- sel 5 notebook ----
def buka_gray(sumber):
    """Buka gambar dari base64 (teks) atau bytes (upload), jadikan array abu-abu 0-255."""
    if isinstance(sumber, str):
        sumber = base64.b64decode(sumber)
    im = Image.open(io.BytesIO(sumber)).convert("L")
    if im.size == (1280, 960):          # foto mentah SEM: buang bar keterangan di bawah
        im = im.crop((0, 0, 1280, 895))
    return np.asarray(im).astype(float)

def klaster_kecerahan(g, k, seed=0, n_sampel=60000):
    """GMM 1 dimensi pada tingkat abu-abu. Kelas 0 = paling gelap, kelas k-1 = paling terang."""
    g_halus = ndi.median_filter(g, size=3)               # buang noise butiran
    rng = np.random.default_rng(seed)
    datar = g_halus.ravel()
    contoh = rng.choice(datar, min(n_sampel, datar.size), replace=False).reshape(-1, 1)
    gmm = GaussianMixture(k, random_state=seed, n_init=3).fit(contoh)
    urut = np.argsort(gmm.means_.ravel())
    peringkat = np.argsort(urut)
    label = peringkat[gmm.predict(g_halus.reshape(-1, 1))].reshape(g.shape)
    return label, gmm.means_.ravel()[urut], gmm.weights_[urut], np.sqrt(gmm.covariances_.ravel()[urut]), g_halus

def cu_dari_terang(b, area_amics):
    """b = porsi area terang terhadap area non-epoxy (0-1).
    Isi area terang dipinjam dari tabel AMICS (komposisi Area% mineral terang). Hasil Cu% berat."""
    isi = {n: area_amics.get(n, 0.0) for n in TERANG}
    total = sum(isi.values())
    if total <= 0 or b <= 0:
        return 0.0
    p = {n: a / total for n, a in isi.items()}
    rho_terang = sum(p[n] * RHO[n] for n in p)
    cu_terang = sum(p[n] * RHO[n] * CU_MINERAL.get(n, 0.0) for n in p)
    return b * cu_terang / (b * rho_terang + (1 - b) * RHO_GANGUE) * 100

def analisis(g, k=3, n_terang=1, um_per_px=None, sampel_amics="Konsentrat", min_px=4, ambang=None):
    """Satu fungsi buat semua: klaster, luas terang, objek terang, estimasi Cu.
    ambang = None -> kelas terang ditentukan GMM (otomatis).
    ambang = angka 0-255 -> mode manual: piksel dengan abu-abu >= ambang dianggap terang (kandidat Cu)."""
    label, mu, w, sd, g_halus = klaster_kecerahan(g, k)
    epoxy = label == 0
    if ambang is None or ambang <= 0:
        terang = label >= (k - n_terang)
    else:
        terang = (g_halus >= ambang) & (~epoxy)
    non_epoxy = (~epoxy).sum()
    b = terang.sum() / non_epoxy if non_epoxy else 0.0
    cu = None                                   # tanpa tabel AMICS, kadar Cu tidak dihitung
    if sampel_amics:
        area_amics = {n: v["area"] for n, v in TABEL[sampel_amics]["modal"].items()}
        cu = cu_dari_terang(b, area_amics)
    objek, n_obj = ndi.label(terang)
    luas = np.bincount(objek.ravel())[1:]
    luas = luas[luas >= min_px]
    ecd = 2 * np.sqrt(luas / np.pi) * um_per_px if um_per_px else None   # diameter lingkaran setara
    return dict(label=label, terang=terang, mu=mu, w=w, sd=sd, b=b, cu=cu,
                n_butir=len(luas), luas_px=luas, ecd_um=ecd, k=k, sampel=sampel_amics)

def analisis_otomatis(g, um_per_px=None, sampel_amics=None):
    """Untuk pemakaian tanpa mengatur apa-apa: k = 3 dulu. Kalau kelompok paling terang belum benar-benar terang
    (rata-rata abu-abu di bawah 90) atau luasnya di bawah 5% dari area non-epoxy (seperti di tailing),
    dipakai k = 4 supaya ada satu kelompok khusus untuk butir terang. Angka 90 dan 5% saya pilih dari 11 gambar yang ada."""
    h = analisis(g, k=3, um_per_px=um_per_px, sampel_amics=sampel_amics)
    if h["b"] < 0.05 or h["mu"][-1] < 90:
        h = analisis(g, k=4, um_per_px=um_per_px, sampel_amics=sampel_amics)
    return h

def gambar_hasil(g, h, judul=""):
    """Tampilkan: gambar asli, peta kelas, butir terang, dan histogram dengan kurva GMM."""
    warna = ["#202020", "#4c78a8", "#f2cf5b", "#e4572e", "#9c27b0"][:h["k"]]
    from matplotlib.colors import ListedColormap
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    ax[0].imshow(g, cmap="gray", vmin=0, vmax=255); ax[0].set_title("BSE asli")
    ax[1].imshow(h["label"], cmap=ListedColormap(warna), vmin=0, vmax=h["k"] - 1)
    ax[1].set_title(f"Kelas kecerahan (k={h['k']})")
    tampil = np.dstack([g, g, g]) / 255.0
    tampil[h["terang"]] = [1, 0.15, 0.1]
    ax[2].imshow(tampil); ax[2].set_title(f"Area terang = {h['b']*100:.1f}% dari non-epoxy")
    for a in ax[:3]:
        a.axis("off")
    xs = np.linspace(0, 255, 400)
    ax[3].hist(g.ravel(), bins=128, range=(0, 255), density=True, color="#bbbbbb")
    for i in range(h["k"]):
        kurva = h["w"][i] * np.exp(-0.5 * ((xs - h["mu"][i]) / h["sd"][i]) ** 2) / (h["sd"][i] * np.sqrt(2 * np.pi))
        ax[3].plot(xs, kurva, color=warna[i] if i else "#000000", lw=1.6)
    ax[3].set_yscale("log"); ax[3].set_ylim(1e-6, 1)
    ax[3].set_title("Histogram + GMM"); ax[3].set_xlabel("tingkat abu-abu")
    fig.suptitle(judul, y=1.02)
    plt.tight_layout(); plt.show()

