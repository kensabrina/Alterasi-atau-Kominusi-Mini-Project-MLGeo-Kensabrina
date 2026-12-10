# Alterasi atau Kominusi? Project MLGeo Kensa

Web Streamlit untuk project Machine Learning in Geology (SCGL604169). Isinya sama dengan notebook Colab di folder `notebook/`.

## Isi aplikasi
- **Analisis citra BSE** (dihitung langsung). Dua cara masukan:
  - Pakai data yang ada: pilih salah satu dari lima sampel (konsentrat dan empat fraksi tailing). Hasilnya termasuk perkiraan Cu dari tabel AMICS.
  - Upload foto BSE sendiri: hasilnya area terang, jumlah objek terang, dan peta kelas. Kadar Cu tidak dihitung karena butuh tabel AMICS.
- **Tab lain**: hasil notebook pada data bawaan (grafik, tabel, dan teks): rumus Cu, konsentrat, tailing, uji ke peta AMICS dan EDS, Cu per fraksi, alterasi atau kominusi, dan batasan.

Kecerahan BSE tidak menentukan jenis mineral, jadi kelompok dinamai Phase 1, 2, dst.

## Menjalankan di komputer
```
pip install -r requirements.txt
streamlit run app.py
```

## Menayangkan lewat Streamlit Community Cloud
1. Unggah semua isi folder ini ke repository GitHub (publik).
2. Di share.streamlit.io, pilih repository itu, branch `main`, dan Main file path `app.py`.

## Berkas penting
- `app.py`: halaman web.
- `bse_core.py`: fungsi analisis citra, sama dengan sel 3 dan 5 di notebook.
- `hasil_notebook.json` dan folder `hasil/`: grafik, tabel, dan teks dari notebook yang sudah dijalankan (dibuat oleh `bangun_web.py` dari notebook).
- `data/`, `demo/`: tabel AMICS ringkas dan lima gambar BSE bawaan.
- `tests/`: tes yang memastikan hasil `bse_core.py` sama dengan notebook (`pytest tests`).

Nama lapangan, perusahaan, dan sampel sudah disamarkan.
