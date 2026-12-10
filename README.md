# Analisis citra BSE (Streamlit)

Aplikasi untuk menghitung area terang dan jumlah butir terang dari foto BSE (back-scattered electron). Fungsi analisisnya sama dengan notebook Colab di folder `notebook/`.

Dua cara pakai:
- Belum punya data: upload foto BSE sendiri. Hasilnya area terang, jumlah objek terang, dan peta kelas.
- Sudah punya data: pilih salah satu dari lima sampel. Hasilnya sama, ditambah perkiraan Cu dari tabel AMICS sampel itu.

Kecerahan BSE tidak menentukan jenis mineral, jadi kelompoknya dinamai Phase 1, 2, dst.

## Menjalankan di komputer
```
pip install -r requirements.txt
streamlit run app.py
```

## Menayangkan lewat Streamlit Community Cloud
1. Unggah folder ini ke repository GitHub.
2. Di share.streamlit.io, pilih repository itu dan isi Main file path dengan `app.py`.

## Tes
```
pip install pytest
pytest tests
```

Nama lapangan, perusahaan, dan sampel sudah disamarkan.
