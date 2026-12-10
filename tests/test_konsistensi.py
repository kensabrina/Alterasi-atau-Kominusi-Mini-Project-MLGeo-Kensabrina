"""Tes: fungsi inti harus memberi hasil yang sama dengan notebook (nilai diambil dari hasil notebook yang sudah dijalankan)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bse_core as inti

DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo")

def muat(nama):
    return inti.buka_gray(open(os.path.join(DEMO, nama), "rb").read())

def test_konsentrat_sama_dengan_notebook():
    h = inti.analisis_otomatis(muat("konsentrat.jpg"), um_per_px=inti.UM_PX_KONS, sampel_amics="Konsentrat")
    assert h["k"] == 3 and abs(h["b"] * 100 - 35.96) < 0.05 and abs(h["cu"] - 13.836) < 0.01 and h["n_butir"] == 221

def test_tailing_212_sama_dengan_notebook():
    g = muat("tailing_212.jpg")
    h = inti.analisis_otomatis(g, um_per_px=inti.um_per_px("Tailing +212", g), sampel_amics="Tailing +212")
    assert h["k"] == 4 and abs(h["b"] * 100 - 3.32) < 0.05 and h["n_butir"] == 160

def test_semua_tailing_pakai_k4():
    for nama in ["Tailing +212", "Tailing +106", "Tailing +38", "Tailing -38"]:
        g = muat(nama.lower().replace(" ", "_").replace("+", "").replace("-", "m") + ".jpg")
        assert inti.analisis_otomatis(g, sampel_amics=nama)["k"] == 4

def test_upload_tanpa_cu():
    h = inti.analisis_otomatis(muat("tailing_38.jpg"))
    assert h["cu"] is None and h["n_butir"] > 0
